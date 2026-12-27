"""
rest_api.py -- (phase 12, build C1): ANY WEB API (REST, JSON) AS A CONNECTION. Open edition.

A REST CONNECTION is a connection_metadata row with type 'rest' (admin only). Its options: the base address, the
PostgreSQL TARGET + landing schema it lands into, how it signs in, and its RESOURCES -- each a path under the base
address (`/v1/employees`), where the records sit in the reply (`data.items`; empty = the reply is the list), how pages
work, the key, and optionally a "changed since" field and parameter for incremental syncs.

  Sign-in   none | token (a bearer token) | basic (user name + password) | api_key (in a header or in the address)
            | oauth_client (client credentials at a token address). Secrets are encrypted, never logged.
  Pages     none | page (a page number) | offset (offset + limit) | cursor (a cursor read from the reply)
            | next_url (a "next" address read from the reply) | link_header (the standard Link: <...>; rel="next")

THE CATALOG comes from real replies: `sample` reads up to SAMPLE records and PROPOSES each field's type (a nested object
or list is kept as JSON); a person CONFIRMS the columns (`confirm`) before anything lands -- the same confirm step as
for files.

SYNC (admin; one per connection at a time): every page followed, "slow down" replies (429 / 503) honoured with their
Retry-After, values converted to the confirmed types and landed through the files machinery (`files._land`) into
<landing schema>.<resource>, an ordinary PostgreSQL SOURCE (`<connection>_landed`): discovery, profiling, the
consultant, facts and Ask work on it unchanged. Full = the table replaced; incremental = only records changed since
the last run, merged by key. A record with a value that does not fit is SET ASIDE and counted (the field is named,
the value is not); a field the API sends that was never confirmed is NAMED, not silently landed. Each run in
`rest_sync_log`.

SAFETY -- the app calls an address a person typed in: https only (http only for a host the operator allowed with
BYOD_ALLOW_INTERNAL_HOSTS); no internal or cloud-metadata address (ssrf_guard); no redirect or "next" address to
another host; every reply capped at MAX_BYTES and every call at TIMEOUT seconds.
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import text

import connections
import credential_security
import database
import files
import source

logger = logging.getLogger("byod.rest_api")

TIMEOUT = 30
RETRIES = 4
MAX_BYTES = 20 * 1024 * 1024       # one reply
MAX_PAGES = 10_000                 # one resource in one run
SAMPLE = 500                       # records read to propose the types
TYPES = ("text", "integer", "decimal", "boolean", "date", "timestamp", "json")
METHODS = {
    "none": ("No sign-in", [], []),
    "token": ("A bearer token", [], ["token"]),
    "basic": ("User name and password", ["username"], ["password"]),
    "api_key": ("An API key", ["key_name", "key_in"], ["key"]),
    "oauth_client": ("OAuth client credentials", ["token_url", "client_id", "scope"], ["client_secret"]),
}
REQUIRED = {"token": ["token"], "basic": ["username", "password"], "api_key": ["key_name", "key"],
            "oauth_client": ["token_url", "client_id", "client_secret"]}
STYLES = ("none", "page", "offset", "cursor", "next_url", "link_header")
_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$")
PLAIN = {
    401: "The API refused the sign-in -- check the sign-in details of this connection.",
    403: "The API refused the sign-in for this address -- the account may not be allowed to read it.",
    404: "The address could not be found on the API -- check the path of this resource.",
    "throttled": "The API kept asking to slow down -- try again later.",
    "no_answer": "The API did not answer -- check the address, and that it can be reached from this server.",
    "token": "The sign-in could not get a token from the token address -- check the client details.",
}


class RestError(ValueError):
    """A REST connection refused or failed -- in plain words."""


def _snake(s: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(s))
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return ("f_" + s) if s and s[0].isdigit() else (s or "field")


# --------------------------------------------------------------------------------------------- addresses
def _check_url(url: str) -> None:
    """https only (http for an operator-allowed host); never an internal address."""
    import ssrf_guard
    u = urlparse(url or "")
    host = (u.hostname or "").lower()
    if u.scheme not in ("https", "http") or not host:
        raise RestError("The address must start with https:// (e.g. https://api.example.com/v1).")
    if u.scheme == "http" and host not in ssrf_guard._allowlist():
        raise RestError("The address must start with https:// -- plain http is only for a host the operator allowed.")
    try:
        ssrf_guard.check_url(url)
    except ssrf_guard.BlockedAddressError as exc:
        raise RestError(str(exc)) from None


def _same_host(a: str, b: str) -> bool:
    ua, ub = urlparse(a), urlparse(b)
    return (ua.scheme, ua.hostname, ua.port) == (ub.scheme, ub.hostname, ub.port)


def _join(base: str, path: str) -> str:
    return base.rstrip("/") + "/" + (path or "").lstrip("/")


def _dig(body: Any, path: str) -> Any:
    for part in [p for p in (path or "").split(".") if p]:
        if isinstance(body, dict):
            body = body.get(part)
        elif isinstance(body, list) and part.isdigit() and int(part) < len(body):
            body = body[int(part)]
        else:
            return None
    return body


# --------------------------------------------------------------------------------------------- the connection
def _conn(tenant_id: str, connection_id: str) -> Dict[str, Any]:
    row = database.fetch_one("SELECT * FROM connection_metadata WHERE connection_id = :c AND tenant_id = :t",
                             {"c": connection_id, "t": tenant_id})
    if not row or row.get("type") != "rest":
        raise RestError(f"'{connection_id}' is not a web API connection in this workspace.")
    row["opts"] = source.connection_options(row)
    return row


def create_rest_connection(tenant_id: str, actor: str, *, name: str, base_url: str, landing_target_id: str,
                           landing_schema: str, login_method: str, credential: Dict[str, Any]) -> str:
    """A web API connection (admin only). The secret fields of `credential` are stored encrypted."""
    admin = connections.require_admin(actor)
    name = (name or "").strip()
    if not name:
        raise RestError("A connection needs a name.")
    url = (base_url or "").strip().rstrip("/")
    _check_url(url)
    if login_method not in METHODS:
        raise RestError("Sign in with: " + ", ".join(v[0] for v in METHODS.values()) + ".")
    cred = {k: str(v).strip() for k, v in (credential or {}).items() if str(v or "").strip()}
    miss = [f for f in REQUIRED.get(login_method, []) if not cred.get(f)]
    if miss:
        raise RestError(f"Missing for '{METHODS[login_method][0]}': {', '.join(miss)}.")
    if login_method == "api_key":
        cred.setdefault("key_in", "header")
        if cred["key_in"] not in ("header", "query"):
            raise RestError("An API key goes in a header or in the address.")
    if login_method == "oauth_client":
        _check_url(cred["token_url"])
    tgt = database.fetch_one("SELECT * FROM connection_metadata WHERE connection_id = :c AND tenant_id = :t",
                             {"c": landing_target_id, "t": tenant_id})
    if not tgt or (tgt.get("connection_role") or "") != "TARGET" or (tgt.get("type") or "").lower() not in (
            "postgresql", "postgres"):
        raise RestError(f"'{landing_target_id}' is not a PostgreSQL TARGET connection in this workspace.")
    if not _IDENT.match(landing_schema or ""):
        raise RestError("The landing schema must be lower-case letters, digits and _ (starting with a letter).")
    plain_f, secret_f = METHODS[login_method][1], METHODS[login_method][2]
    try:
        secrets = {f: cred[f] for f in secret_f if cred.get(f)}
        secret = credential_security.encrypt_secret_fields(secrets) if secrets else None
    except (RuntimeError, ValueError):
        raise RestError("Credentials cannot be saved: BYOD_CREDENTIAL_KEY is not set on the server, or it is not a "
                        "valid key.") from None
    opts = {"base_url": url, "landing_target": landing_target_id, "landing_schema": landing_schema,
            "login": {f: cred[f] for f in plain_f if cred.get(f)}, "resources": {}}
    cid = connections._new_id(tenant_id, name)
    database.execute(
        "INSERT INTO connection_metadata (connection_id, tenant_id, connection_name, type, connection_role, options, "
        "active_flag, authentication_type, credential_secret) VALUES (:c, :t, :n, 'rest', 'SOURCE', :o, TRUE, :a, :s)",
        {"c": cid, "t": tenant_id, "n": name, "o": json.dumps(opts), "a": login_method, "s": secret})
    connections._record(tenant_id, cid, "connection_created", admin,
                        f"Web API connection '{name}' created by {admin['email']} ({METHODS[login_method][0]}; lands "
                        f"into {landing_target_id}.{landing_schema}).", {"engine": "rest", "base_url": url})
    return cid


def _save_opts(conn: Dict[str, Any], opts: Dict[str, Any]) -> None:
    database.execute("UPDATE connection_metadata SET options = :o, updated_at = now() WHERE connection_id = :c",
                     {"o": json.dumps(opts), "c": conn["connection_id"]})
    conn["opts"] = opts


def _paging(p: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    p = {k: v for k, v in (p or {"style": "none"}).items() if v not in (None, "")}
    style = p.get("style", "none")
    if style not in STYLES:
        raise RestError("Pages work by: none, a page number, offset and limit, a cursor, a 'next' address, or the "
                        "Link header.")
    out: Dict[str, Any] = {"style": style}
    if style == "page":
        out.update(page_param=p.get("page_param", "page"), size_param=p.get("size_param", "per_page"),
                   size=int(p.get("size", 100)), start=int(p.get("start", 1)))
    elif style == "offset":
        out.update(offset_param=p.get("offset_param", "offset"), limit_param=p.get("limit_param", "limit"),
                   size=int(p.get("size", 100)))
    elif style == "cursor":
        if not p.get("cursor_path"):
            raise RestError("Say where the next cursor is in the reply (e.g. meta.next_cursor).")
        out.update(cursor_param=p.get("cursor_param", "cursor"), cursor_path=p["cursor_path"])
    elif style == "next_url":
        if not p.get("next_path"):
            raise RestError("Say where the next address is in the reply (e.g. links.next).")
        out.update(next_path=p["next_path"])
    if out.get("size") is not None and not 1 <= out["size"] <= 10_000:
        raise RestError("A page holds 1 to 10,000 records.")
    return out


def set_resource(tenant_id: str, connection_id: str, actor: str, *, name: str, path: str, records_path: str = "",
                 paging: Optional[Dict[str, Any]] = None, key: Optional[List[str]] = None,
                 incremental: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """ADMIN ONLY. Add or change a resource. A changed path or record place asks for the columns to be confirmed
    again."""
    admin = connections.require_admin(actor)
    conn = _conn(tenant_id, connection_id)
    table = _snake(name)
    path = (path or "").strip()
    if not path or "://" in path or path.startswith("//") or ".." in path:
        raise RestError("The path is the part of the address after the base address (e.g. /v1/employees).")
    key = [k.strip() for k in (key or []) if k and k.strip()]
    inc = None
    if incremental and (incremental.get("field") or "").strip():
        inc = {"field": incremental["field"].strip(), "param": (incremental.get("param") or "").strip()}
        if not inc["param"]:
            raise RestError("An incremental sync needs the address parameter that asks for 'changed since'.")
        if not key:
            raise RestError("An incremental sync needs a key, to merge changed records.")
    opts = dict(conn["opts"])
    res = dict(opts.get("resources") or {})
    old = res.get(table) or {}
    new = {"path": "/" + path.lstrip("/"), "records_path": (records_path or "").strip(), "paging": _paging(paging),
           "key": key, "incremental": inc}
    if old and (old.get("path"), old.get("records_path")) == (new["path"], new["records_path"]):
        new["columns"] = old.get("columns")
    res[table] = new
    opts["resources"] = res
    _save_opts(conn, opts)
    connections._record(tenant_id, connection_id, "rest_resource_set", admin,
                        f"Resource '{table}' of '{conn['connection_name']}' set by {admin['email']}: {new['path']} "
                        f"({new['paging']['style']} pages{', incremental' if inc else ''}).",
                        {"resource": table, "path": new["path"]}, kind="decision")
    return new


def remove_resource(tenant_id: str, connection_id: str, actor: str, name: str) -> None:
    admin = connections.require_admin(actor)
    conn = _conn(tenant_id, connection_id)
    opts = dict(conn["opts"])
    res = dict(opts.get("resources") or {})
    if res.pop(name, None) is None:
        raise RestError(f"There is no resource '{name}'.")
    opts["resources"] = res
    _save_opts(conn, opts)
    connections._record(tenant_id, connection_id, "rest_resource_removed", admin,
                        f"Resource '{name}' of '{conn['connection_name']}' removed by {admin['email']} (its landed "
                        f"table stays).", {"resource": name}, kind="decision")


# --------------------------------------------------------------------------------------------- HTTP
class _Http:
    def __init__(self, conn: Dict[str, Any]):
        import requests
        self.conn, self.http = conn, requests.Session()
        self.method = conn.get("authentication_type") or "none"
        self.login = dict(conn["opts"].get("login") or {})
        if conn.get("credential_secret"):
            self.login.update(credential_security.decrypt_secret_fields(conn["credential_secret"]))
        self.token: Optional[str] = None
        self.http.headers.update({"Accept": "application/json"})

    def _get_token(self) -> str:
        url = self.login["token_url"]
        _check_url(url)
        data = {"grant_type": "client_credentials", "client_id": self.login.get("client_id"),
                "client_secret": self.login.get("client_secret")}
        if self.login.get("scope"):
            data["scope"] = self.login["scope"]
        try:
            r = self.http.post(url, data=data, timeout=TIMEOUT, allow_redirects=False)
        except Exception:  # noqa: BLE001
            raise RestError(PLAIN["token"] + " (the token address did not answer)") from None
        try:
            tok = r.json().get("access_token") if r.status_code == 200 else None
        except ValueError:
            tok = None
        if not tok:
            logger.warning("REST token request failed: %s", r.status_code)
            raise RestError(PLAIN["token"])
        return tok

    def _auth(self, url: str) -> Tuple[str, Dict[str, str], Any]:
        headers: Dict[str, str] = {}
        auth = None
        if self.method == "token":
            headers["Authorization"] = f"Bearer {self.login['token']}"
        elif self.method == "basic":
            auth = (self.login["username"], self.login["password"])
        elif self.method == "oauth_client":
            self.token = self.token or self._get_token()
            headers["Authorization"] = f"Bearer {self.token}"
        elif self.method == "api_key":
            if self.login.get("key_in") == "query":
                u = urlparse(url)
                q = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k != self.login["key_name"]]
                url = urlunparse(u._replace(query=urlencode(q + [(self.login["key_name"], self.login["key"])])))
            else:
                headers[self.login["key_name"]] = self.login["key"]
        return url, headers, auth

    def get(self, url: str) -> Tuple[Any, Dict[str, str]]:
        """GET a JSON reply: (body, headers). Same host only, capped, retried when asked to slow down."""
        import requests
        base = self.conn["opts"]["base_url"]
        for hop in range(4):
            if not _same_host(url, base):
                raise RestError("The API sent the request on to another address -- that is not followed. Give the "
                                "final address as the base address instead.")
            _check_url(url)
            shown = urlparse(url).path                                  # never the query: it may carry the key
            for attempt in range(RETRIES + 1):
                full, headers, auth = self._auth(url)
                try:
                    r = self.http.get(full, headers=headers, auth=auth, timeout=TIMEOUT, allow_redirects=False,
                                      stream=True)
                except requests.RequestException:
                    raise RestError(PLAIN["no_answer"]) from None
                if r.status_code in (429, 503) and attempt < RETRIES:
                    wait = r.headers.get("Retry-After", "")
                    r.close()
                    time.sleep(min(float(wait) if wait.replace(".", "").isdigit() else 2 ** attempt, 30))
                    continue
                break
            if r.status_code in (301, 302, 303, 307, 308):
                nxt = requests.compat.urljoin(url, r.headers.get("Location", ""))
                r.close()
                url = nxt
                continue
            if r.status_code in (429, 503):
                raise RestError(PLAIN["throttled"])
            if r.status_code in PLAIN:
                logger.warning("REST %s %s", r.status_code, shown)
                r.close()
                raise RestError(PLAIN[r.status_code])
            if r.status_code >= 400:
                logger.warning("REST %s %s", r.status_code, shown)
                r.close()
                raise RestError(f"The API answered with an error ({r.status_code}). The details are in the server log.")
            body = bytearray()
            for chunk in r.iter_content(65536):
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    r.close()
                    raise RestError(f"A reply of the API is too large (over {MAX_BYTES // (1024 * 1024) or 1} MB) -- "
                                    f"use smaller pages.")
            try:
                return json.loads(bytes(body).decode(r.encoding or "utf-8")), dict(r.headers)
            except ValueError:
                logger.warning("REST reply not JSON: %s", shown)
                raise RestError("The API did not answer with JSON at this address.") from None
        raise RestError("The API sent the request on too many times -- that is not followed.")


def _with(url: str, **params: Any) -> str:
    u = urlparse(url)
    q = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k not in params]
    return urlunparse(u._replace(query=urlencode(q + [(k, str(v)) for k, v in params.items() if v is not None])))


def _next_link(headers: Dict[str, str]) -> Optional[str]:
    for part in (headers.get("Link") or headers.get("link") or "").split(","):
        m = re.match(r'\s*<([^>]+)>\s*;.*rel="?next"?', part)
        if m:
            return m.group(1)
    return None


def _records(http: _Http, res: Dict[str, Any], since: Optional[str] = None, limit: Optional[int] = None
             ) -> Iterator[Dict[str, Any]]:
    """Every record of a resource, page after page."""
    base = _join(http.conn["opts"]["base_url"], res["path"])
    p = res["paging"]
    if since is not None and res.get("incremental"):
        base = _with(base, **{res["incremental"]["param"]: since})
    style, n, url, seen = p["style"], 0, base, 0
    page, offset = p.get("start", 1), 0
    for _ in range(MAX_PAGES):
        if style == "page":
            url = _with(base, **{p["page_param"]: page, p["size_param"]: p["size"]})
        elif style == "offset":
            url = _with(base, **{p["offset_param"]: offset, p["limit_param"]: p["size"]})
        body, headers = http.get(url)
        recs = _dig(body, res.get("records_path") or "")
        if recs is None:
            recs = []
        if isinstance(recs, dict):
            recs = [recs]
        if not isinstance(recs, list):
            raise RestError("The records are not a list at the place given -- check where the records sit in the reply.")
        for r in recs:
            if isinstance(r, dict):
                yield r
                seen += 1
                if limit and seen >= limit:
                    return
        if style == "none" or not recs:
            return
        if style == "page":
            if len(recs) < p["size"]:
                return
            page += 1
        elif style == "offset":
            if len(recs) < p["size"]:
                return
            offset += len(recs)
        elif style == "cursor":
            cur = _dig(body, p["cursor_path"])
            if cur in (None, "", False):
                return
            url = _with(base, **{p["cursor_param"]: cur})
        elif style == "next_url":
            nxt = _dig(body, p["next_path"])
            if not nxt:
                return
            url = __import__("requests").compat.urljoin(url, str(nxt))
        elif style == "link_header":
            nxt = _next_link(headers)
            if not nxt:
                return
            url = __import__("requests").compat.urljoin(url, nxt)
        n += 1
    raise RestError(f"The resource kept giving pages past {MAX_PAGES:,} -- check how its pages work.")


# --------------------------------------------------------------------------------------------- types
def _kind(v: Any) -> Optional[str]:
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "decimal"
    if isinstance(v, (dict, list)):
        return "json"
    s = str(v).strip()
    if _DATE.match(s):
        return "date"
    if _STAMP.match(s):
        return "timestamp"
    if re.match(r"^-?\d+$", s) and len(s) < 16 and not (len(s) > 1 and s.lstrip("-").startswith("0")):
        return "integer"
    if re.match(r"^-?\d+\.\d+$", s):
        return "decimal"
    return "text"


def propose_type(values: List[Any]) -> str:
    kinds = {k for k in (_kind(v) for v in values) if k}
    if not kinds:
        return "text"
    if len(kinds) == 1:
        return kinds.pop()
    if kinds <= {"integer", "decimal"}:
        return "decimal"
    if kinds <= {"date", "timestamp"}:
        return "timestamp"
    if "json" in kinds:
        return "json"
    return "text"


def _convert(v: Any, t: str) -> Any:
    if v is None:
        return None
    if isinstance(v, str) and not v.strip() and t != "text":
        return None
    if t == "json":
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (dict, list)):
        raise ValueError("an object or list where a single value was confirmed")
    if t == "text":
        return str(v)
    if t == "integer":
        if isinstance(v, bool) or (isinstance(v, float) and v != int(v)):
            raise ValueError("not a whole number")
        return int(str(v).strip()) if not isinstance(v, (int, float)) else int(v)
    if t == "decimal":
        if isinstance(v, bool):
            raise ValueError("not a number")
        try:
            return Decimal(str(v).strip())
        except InvalidOperation:
            raise ValueError("not a number") from None
    if t == "boolean":
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
        raise ValueError("not true or false")
    s = str(v).strip()
    if t == "date":
        return date.fromisoformat(s[:10])
    s = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", s.replace("Z", "+00:00"))
    dt = datetime.fromisoformat(s)
    return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt


def sample(tenant_id: str, connection_id: str, actor: str, name: str) -> Dict[str, Any]:
    """ADMIN ONLY (it calls the API). Read up to SAMPLE records and propose a column per field, with its type."""
    connections.require_admin(actor)
    conn = _conn(tenant_id, connection_id)
    res = (conn["opts"].get("resources") or {}).get(name)
    if not res:
        raise RestError(f"There is no resource '{name}'.")
    recs = list(_records(_Http(conn), res, limit=SAMPLE))
    fields: Dict[str, List[Any]] = {}
    for r in recs:
        for k, v in r.items():
            fields.setdefault(k, []).append(v)
    confirmed = {c["source"]: c["type"] for c in res.get("columns") or []}
    cols = [{"source": k, "name": _snake(k), "type": propose_type(v), "confirmed_type": confirmed.get(k),
             "filled": sum(1 for x in v if x not in (None, ""))} for k, v in fields.items()]
    return {"resource": name, "records": len(recs), "columns": cols, "key": res.get("key") or []}


def confirm(tenant_id: str, connection_id: str, actor: str, name: str, columns: List[Dict[str, Any]]) -> List[Dict]:
    """ADMIN ONLY. The columns that land, and their types -- a person's decision, journalled."""
    admin = connections.require_admin(actor)
    conn = _conn(tenant_id, connection_id)
    opts = dict(conn["opts"])
    res = dict((opts.get("resources") or {}).get(name) or {})
    if not res:
        raise RestError(f"There is no resource '{name}'.")
    out, names = [], set()
    for c in columns or []:
        src, t = str(c.get("source") or "").strip(), (c.get("type") or "").strip()
        if not src:
            continue
        if t not in TYPES:
            raise RestError(f"'{t}' is not a type a column can have here ({', '.join(TYPES)}).")
        n = _snake(src)
        if n in names or n in ("_source_file_id", "_loaded_at"):
            raise RestError(f"Two fields would land as the same column '{n}' -- leave one out.")
        names.add(n)
        out.append({"source": src, "name": n, "type": t})
    if not out:
        raise RestError("Choose at least one field to land.")
    missing = [k for k in res.get("key") or [] if k not in {c["source"] for c in out}]
    if missing:
        raise RestError(f"The key field '{missing[0]}' must be one of the columns that land.")
    inc = res.get("incremental")
    if inc and inc["field"] not in {c["source"] for c in out}:
        raise RestError(f"The 'changed since' field '{inc['field']}' must be one of the columns that land.")
    res["columns"] = out
    opts["resources"] = dict(opts.get("resources") or {}, **{name: res})
    _save_opts(conn, opts)
    connections._record(tenant_id, connection_id, "rest_columns_confirmed", admin,
                        f"Columns of '{name}' ({conn['connection_name']}) confirmed by {admin['email']}: "
                        + ", ".join(f"{c['name']} {c['type']}" for c in out), {"resource": name}, kind="decision")
    return out


# --------------------------------------------------------------------------------------------- sync
def _last_mark(connection_id: str, name: str) -> Optional[str]:
    r = database.fetch_one("SELECT watermark FROM rest_sync_log WHERE connection_id = :c AND resource = :r AND status = "
                           "'landed' AND watermark IS NOT NULL ORDER BY finished_at DESC LIMIT 1",
                           {"c": connection_id, "r": name})
    return r["watermark"] if r else None


def _sync_one(http: _Http, conn: Dict[str, Any], admin: Dict[str, Any], name: str, res: Dict[str, Any],
              run_id: str) -> Dict[str, Any]:
    cols = res.get("columns")
    inc = res.get("incremental")
    out = {"resource": name, "table": name, "mode": "incremental" if inc else "full", "status": "failed", "rows": 0,
           "set_aside": 0, "new_fields": [], "reason": None, "watermark": None}
    if not cols:
        out["reason"] = "Its columns are not confirmed yet -- read a sample and confirm them first."
        return out
    since = _last_mark(conn["connection_id"], name) if inc else None
    known = {c["source"] for c in cols}
    rows, new_fields, bad_fields = [], set(), {}
    best: Tuple[Any, Optional[str]] = (None, None)
    for raw in _records(http, res, since=since):
        new_fields.update(k for k in raw if k not in known)
        row, bad = {}, None
        for c in cols:
            try:
                row[c["name"]] = _convert(raw.get(c["source"]), c["type"])
            except (ValueError, TypeError, OverflowError):
                bad = c["source"]
                break
        if bad:
            bad_fields[bad] = bad_fields.get(bad, 0) + 1
            continue
        rows.append(row)
        if inc:
            v = row.get(_snake(inc["field"]))
            if v is not None and (best[0] is None or v > best[0]):
                best = (v, str(raw.get(inc["field"])))
    if any(r.get(k) is None for r in rows for k in [_snake(x) for x in res.get("key") or []]):
        out["reason"] = "Some records have no value in the key field -- they cannot be merged."
        return out
    lay = {"table": name, "columns": [dict(c, nullable=True) for c in cols],
           "mode": "merge" if inc and since else "replace", "key": [_snake(k) for k in res.get("key") or []]}
    n = 0 if (inc and since and not rows) else files._land(dict(conn, opts=conn["opts"]), admin, lay, rows, run_id, [])
    notes = []
    if bad_fields:
        notes.append(f"{sum(bad_fields.values())} record(s) set aside: a value of "
                     + ", ".join(f"'{f}' ({k})" for f, k in sorted(bad_fields.items()))
                     + " did not fit its confirmed type")
    if new_fields:
        notes.append("new fields in the API, not landed until confirmed: " + ", ".join(sorted(new_fields)))
    out.update(status="landed", rows=n, set_aside=sum(bad_fields.values()), new_fields=sorted(new_fields),
               watermark=best[1] or since, reason=("; ".join(notes) + ".") if notes else None)
    return out


def sync(tenant_id: str, connection_id: str, actor: str) -> Dict[str, Any]:
    """ADMIN ONLY. Every resource with confirmed columns: read every page (since the last run if incremental),
    convert, land. One resource failing does not stop the others. One sync per connection at a time."""
    admin = connections.require_admin(actor)
    conn = _conn(tenant_id, connection_id)
    chosen = conn["opts"].get("resources") or {}
    if not any(r.get("columns") for r in chosen.values()):
        raise RestError("No resource has its columns confirmed yet -- read a sample and confirm them first.")
    lock = database.get_engine().connect()
    run_id = f"rest_{uuid.uuid4().hex[:12]}"
    results = []
    try:
        if not lock.execute(text("SELECT pg_try_advisory_lock(hashtext(:k))"), {"k": f"rest:{connection_id}"}).scalar():
            raise RestError("A sync of this connection is already running -- try again when it has finished.")
        http = _Http(conn)
        for name, res in sorted(chosen.items()):
            started = datetime.now(timezone.utc)
            try:
                r = _sync_one(http, conn, admin, name, res, run_id)
            except (RestError, files.FileError) as exc:
                r = {"resource": name, "table": name, "mode": "incremental" if res.get("incremental") else "full",
                     "status": "failed", "rows": 0, "set_aside": 0, "new_fields": [], "reason": str(exc)}
            except Exception:  # noqa: BLE001
                logger.warning("REST sync %s %s", connection_id, name, exc_info=True)
                r = {"resource": name, "table": name, "mode": "full", "status": "failed", "rows": 0, "set_aside": 0,
                     "new_fields": [], "reason": "The records could not be landed. The details are in the server log."}
            database.execute(
                "INSERT INTO rest_sync_log (run_id, tenant_id, connection_id, resource, table_name, mode, started_at, "
                "finished_at, rows_landed, rows_set_aside, new_fields, status, watermark, reason, run_by) VALUES (:r, "
                ":t, :c, :e, :tb, :m, :s, now(), :n, :sa, :nf, :st, :w, :why, :by)",
                {"r": run_id, "t": tenant_id, "c": connection_id, "e": name, "tb": r["table"], "m": r["mode"],
                 "s": started, "n": r["rows"], "sa": r.get("set_aside") or 0,
                 "nf": ", ".join(r.get("new_fields") or []) or None, "st": r["status"], "w": r.get("watermark"),
                 "why": r.get("reason"), "by": admin["email"]})
            results.append(r)
    finally:
        try:
            lock.execute(text("SELECT pg_advisory_unlock(hashtext(:k))"), {"k": f"rest:{connection_id}"})
        finally:
            lock.close()
    bad = [r for r in results if r["status"] != "landed"]
    connections._record(tenant_id, connection_id, "rest_synced", admin,
                        f"'{conn['connection_name']}' synced by {admin['email']}: " + "; ".join(
                            f"{r['resource']} {r['status']}" + (f" ({r['rows']:,} rows)" if r["status"] == "landed"
                                                                else f" -- {r.get('reason')}") for r in results),
                        {"run_id": run_id, "results": [{k: v for k, v in r.items() if k != "watermark"}
                                                       for r in results]},
                        kind="problem" if bad else "outcome")
    return {"run_id": run_id, "results": results}


def sync_log(tenant_id: str, connection_id: str, limit: int = 100) -> List[Dict[str, Any]]:
    return database.fetch_all("SELECT * FROM rest_sync_log WHERE tenant_id = :t AND connection_id = :c ORDER BY "
                              "started_at DESC, resource LIMIT :n", {"t": tenant_id, "c": connection_id, "n": limit})


def describe(tenant_id: str, connection_id: str) -> Dict[str, Any]:
    """What anyone may see -- never a secret."""
    conn = _conn(tenant_id, connection_id)
    o = conn["opts"]
    return {"connection_id": connection_id, "name": conn["connection_name"], "base_url": o["base_url"],
            "login": METHODS.get(conn.get("authentication_type") or "none", ("?",))[0],
            "landing": f"{o['landing_schema']}", "resources": o.get("resources") or {}}
