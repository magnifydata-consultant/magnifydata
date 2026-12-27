"""
set_storage_format.py -- run as:
    python set_storage_format.py tenant <tenant_id> iceberg
    python set_storage_format.py connection <connection_id> iceberg
    python set_storage_format.py table <table_id> iceberg

    # Clear a level (fall back to whatever's above it in the cascade):
    python set_storage_format.py table <table_id> --clear

Sets storage_format at exactly one level of the table -> connection ->
tenant cascade (-- most-specific-wins; a table-level
value always overrides connection, which always overrides tenant).
Valid formats: parquet, csv, iceberg.

This only affects the LOCAL-LANDING path. If target_connection_id
resolves to something at any level (see set_target_connection.py), that
takes priority over storage_format entirely -- check with
list_tables.py/check_stale_local_files.py first if unsure which is
actually in effect for a given table.
"""
import sys

import database

_LEVELS = {
    "tenant": ("tenant_metadata", "tenant_id", "default_storage_format"),
    "connection": ("connection_metadata", "connection_id", "storage_format"),
    "table": ("table_metadata", "table_id", "storage_format"),
}
_VALID_FORMATS = {"parquet", "csv", "iceberg"}


def main():
    if len(sys.argv) < 3:
        print("Usage: python set_storage_format.py <tenant|connection|table> <id> <parquet|csv|iceberg|--clear>")
        sys.exit(1)

    level, id_value = sys.argv[1], sys.argv[2]
    value = sys.argv[3] if len(sys.argv) > 3 else "--clear"

    if level not in _LEVELS:
        print(f"level must be one of: {sorted(_LEVELS)}")
        sys.exit(1)

    table, id_column, format_column = _LEVELS[level]

    if value == "--clear":
        new_value = None
    else:
        if value.lower() not in _VALID_FORMATS:
            print(f"format must be one of: {sorted(_VALID_FORMATS)}")
            sys.exit(1)
        new_value = value.lower()

    row = database.fetch_one(f"SELECT {id_column} FROM {table} WHERE {id_column} = :id", {"id": id_value})
    if row is None:
        print(f"No {table} row with {id_column} = '{id_value}'.")
        sys.exit(1)

    database.execute(
        f"UPDATE {table} SET {format_column} = :val WHERE {id_column} = :id",
        {"val": new_value, "id": id_value},
    )
    print(f"Set {table}.{format_column} = {new_value!r} for {id_column} = '{id_value}'.")
    print("Run ingestion for the affected connection(s) to see this take effect.")


if __name__ == "__main__":
    main()
