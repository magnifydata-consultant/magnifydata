<div align="center">

# MagnifyData

### Understand your data. Discover its meaning. Get answers backed by evidence.

**Open-source data intelligence for discovering, profiling, documenting, and understanding data in your own systems.**

<br>

[Website](https://www.magnifydata.net/) · [Getting Started](GETTING_STARTED.md) · [Features](FEATURES.md) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) · [LinkedIn](https://www.linkedin.com/company/magnifydata/)

</div>

---

## Understand the data you already have

MagnifyData is a self-hosted data intelligence application that helps you discover, assess, understand, document, and ask questions about data in your own systems.

Connect supported databases, discover their structure, profile data, review relationships, build business context, define metrics and facts, and generate documentation from available metadata and evidence.

MagnifyData brings these capabilities together in one application.

## See it

The data in these pictures is made up: a sample shop with customers, orders and payments. None of these pages needs AI.

**Home: what needs your attention**

<img src="images/home.png" width="900" alt="The Home page: 1 connection, 6 tables catalogued and 6 profiled, and a list of what needs attention, with 2 open data-quality issues and 5 relationships nobody has checked yet.">

**Data quality: checks suggested from the data, then run**

<img src="images/data_quality.png" width="900" alt="The Data quality page: 43 active rules, 41 passing and 2 failing, with bars showing how complete each of the six sample tables is.">

**Relationships: declared keys, plus links the database never declared**

<img src="images/relationships.png" width="900" alt="A list of five relationships: three foreign keys at 100% confidence and two inferred links at 60%, all marked as in use and not yet checked by a person.">

**Profiling: empty values, distinct values and ranges for every column**

<img src="images/profiling.png" width="900" alt="The Profiling page: for each column of the customers and order_items tables, the number of empty and distinct values, the minimum, maximum and mean, and the average length.">

## What you can do with MagnifyData

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🔎 Data discovery &amp; catalog</h3>
      <ul>
        <li>Create and test supported database connections.</li>
        <li>Discover schemas, tables, and columns.</li>
        <li>Capture data types and available key information.</li>
        <li>Search and explore discovered data assets.</li>
        <li>View technical details and available business descriptions.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>📊 Data profiling</h3>
      <ul>
        <li>Run profiling against connected source data.</li>
        <li>Review row counts and completeness statistics.</li>
        <li>Inspect null counts, distinct values, and supported numeric statistics.</li>
        <li>Store profile results in the MagnifyData metadata repository.</li>
        <li>Start profiling runs manually.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🔗 Relationship discovery</h3>
      <ul>
        <li>Identify relationships declared through source database keys and constraints.</li>
        <li>Review suggested relationships inferred from supported names and patterns.</li>
        <li>Confirm or reject inferred suggestions.</li>
      </ul>
      <p><em>Inferred relationships are suggestions, not proof of a business relationship.</em></p>
    </td>
    <td width="50%" valign="top">
      <h3>✅ Data quality</h3>
      <ul>
        <li>Review available data-quality checks.</li>
        <li>Run supported checks manually.</li>
        <li>Inspect recorded results and issues.</li>
        <li>Use profiling and source metadata to investigate potential problems.</li>
      </ul>
      <p><em>Scheduled quality runs and automated alerting are not included.</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🧭 Business understanding</h3>
      <ul>
        <li>Review suggested and maintained descriptions for tables and columns.</li>
        <li>Build business glossary terms and link them to data assets.</li>
        <li>Organize business domains and semantic information.</li>
        <li>Review generated or inferred suggestions before relying on them.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>📈 Metrics &amp; facts</h3>
      <ul>
        <li>Manage metrics and metric values.</li>
        <li>Build facts with supporting evidence.</li>
        <li>Review analytical information before using it.</li>
        <li>Use available facts and metrics as context for supported questions.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>✨ Ask MagnifyData</h3>
      <ul>
        <li>Ask natural-language questions using available business context and evidence.</li>
        <li>Use supported facts, metrics, glossary information, and retrieval capabilities.</li>
        <li>Receive a refusal when the required evidence is not available or the question is outside supported capabilities.</li>
      </ul>
      <p><em>It is not unrestricted natural-language querying over arbitrary business data.</em></p>
    </td>
    <td width="50%" valign="top">
      <h3>📚 Documentation generation</h3>
      <p>Generate documentation from discovered metadata and the business context available in the workspace.</p>
      <p>Document types can include data dictionaries, asset inventories, metadata coverage, profiling and quality assessments, glossary information, data classification, data contracts, and supported-scope lineage and architecture material.</p>
      <p><em>Available document types depend on the release and evidence in the workspace.</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>⌨️ Data Explorer</h3>
      <ul>
        <li>Browse supported connections, schemas, tables, and columns.</li>
        <li>Use a SQL editor with syntax highlighting and schema-aware assistance.</li>
        <li>Run supported read-only queries and inspect results.</li>
        <li>View query messages and history, save queries, and export results to CSV.</li>
        <li>Explore live supported sources or local landed files, depending on configuration.</li>
      </ul>
      <p><em>Explorer queries are limited to one read-only SELECT against one table at a time. Results are not masked.</em></p>
    </td>
    <td width="50%" valign="top">
      <h3>📁 Local data landing</h3>
      <ul>
        <li>Manually initiate local data landing.</li>
        <li>Land data in supported Parquet, CSV, and Iceberg formats.</li>
        <li>Keep landed files in the persistent local <code>byod_data</code> directory.</li>
        <li>Configure Data Explorer to query landed files.</li>
      </ul>
      <p><em>This is not database-to-database ingestion or a transformation pipeline.</em></p>
    </td>
  </tr>
</table>

## Supported technologies

| Area | Technology / scope |
|---|---|
| Application | Python / Flask |
| Metadata database | PostgreSQL |
| Vector search support | pgvector |
| Data processing | Python / DuckDB |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker Compose |
| Database sources | Several, tested to different depths. See the [list of tested databases](CONNECTORS.md#which-databases-have-been-tested) |
| Local data landing formats | Parquet, CSV, and Iceberg |
| AI integrations | Supported local models or hosted providers using your own credentials |

Databases have been tested to different depths. The [list of tested databases](CONNECTORS.md#which-databases-have-been-tested) says what was checked for each one. Do not assume that a database, provider or model is production-ready unless the exact release explicitly marks it as supported.

## Installation

### Prerequisites

- Docker: Docker Desktop on Windows or macOS, or Docker Engine with the Compose plugin on Linux. It must be running.
- Git, or the ZIP file from GitHub (**Code → Download ZIP**).

### Step 1 – Get the code

```bash
git clone https://github.com/magnifydata-consultant/magnifydata.git
cd magnifydata
```

### Step 2 – Run installation

On Windows (PowerShell):

```powershell
.\open_setup.ps1
```

On macOS or Linux:

```bash
chmod +x open_setup.sh
./open_setup.sh
```

The setup script automatically:

- Creates `.env.open` with generated credentials and security keys.
- Downloads the PostgreSQL Docker image (PostgreSQL 16 with pgvector).
- Creates and starts the PostgreSQL container.
- Creates the `magnifydata` database and database user.
- Builds and starts the MagnifyData application.
- Creates persistent database storage.
- Applies the database schema and initializes the application.

### Step 3 – Verify containers

```powershell
docker compose --env-file .env.open ps
```

### Step 4 – Access MagnifyData

Open your browser and go to:

**http://localhost:5001**

### Running the steps yourself

The setup script writes `.env.open` the first time. Once that file exists, these commands do the rest of the setup. Run them from the project directory:

```powershell
docker compose --env-file .env.open up -d --build

docker compose --env-file .env.open exec app python apply_schema.py

docker compose --env-file .env.open ps
```

### Useful commands

```powershell
# View application logs
docker compose --env-file .env.open logs app

# View PostgreSQL logs
docker compose --env-file .env.open logs postgres

# Stop containers
docker compose --env-file .env.open down

# Start containers again
docker compose --env-file .env.open up -d

# Rebuild application
docker compose --env-file .env.open up -d --build
```

**Important:**

- No separate PostgreSQL installation is required.
- Do not manually create the database.
- Keep `.env.open` safe; it contains database credentials and encryption keys.
- Database data persists in the Docker volume `open_pgdata`.
- Never use `docker compose down -v` unless you intend to delete persistent database data.

### AI configuration

AI is optional. You can configure a supported hosted provider using your own credentials or use a supported local model through Ollama when the local AI option is enabled. MagnifyData's non-AI capabilities can be used without configuring an AI provider.

AI availability depends on the provider, model, credentials, release, and local resources. When a hosted provider is used, information included in prompts is sent to that provider. A local model can keep that inference within your environment, but it does not disable all application network traffic.

### Manage your installation

Run these commands from the installation directory.

```bash
# Check running services
docker compose --env-file .env.open ps

# View application logs
docker compose --env-file .env.open logs app --tail 80

# Stop MagnifyData (keeps persisted data)
docker compose --env-file .env.open down

# Start MagnifyData
docker compose --env-file .env.open up -d
```

**Protect your configuration:** Keep your `.env.open` file safe. It contains credentials and encryption keys required by your installation, including access to stored connection passwords. Back it up securely and never commit it to GitHub.

## Open Source release

MagnifyData Open Source is a self-hosted application with one workspace and one local user. Sign-in is disabled by default.

### Included capabilities

- One local workspace and single-user operation
- Database discovery and catalog
- Web APIs (REST, JSON) as a source
- Data profiling
- Relationship discovery and review
- Manual data-quality checks
- Business glossary and semantic information
- Metrics and facts
- Ask MagnifyData, subject to the answer limitations described below
- Documentation generation for available document types
- Data Explorer for configured live sources or local landed files
- Manual local data landing in Parquet, CSV, and Iceberg formats
- Supported hosted AI providers and local AI models

### Capabilities not available in this release:

- Multiple users and role-based administration
- Multiple workspaces and multi-tenancy
- Google or Microsoft single sign-on
- Advanced data masking and access-policy enforcement
- Encryption, deletion, and quarantine workflows
- Database-to-database target ingestion
- Full transformation pipelines and governed data layers
- Scheduling and automated alerts
- Remote file locations such as SFTP, S3, Azure, or GCS
- Cloud data platforms and ready-made SaaS connectors
- Merge and master-data-management workflows
- Reference packs and RAID log
- Document RAG
- Automated answer-quality evaluation

This release is not a shared multi-user service. Do not expose the default local deployment as a public internet-facing application.

## Important capability limitations

To set clear expectations before use:

- **Profiling:** Profiling runs are initiated manually. Profile results are stored in MagnifyData; the metadata repository is not a replacement data warehouse.
- **Relationships:** Inferred relationships are suggestions and should be reviewed before being used as business facts.
- **Data quality:** Supported checks are run manually. Scheduling and alerting are not included.
- **Ask MagnifyData:** Fact-based answers do not provide arbitrary row-level listings or filters. By default, Ask answers from verified facts and does not write SQL against your data. If you allow live SQL for the workspace, Ask can join related tables, and declines a question when a join would count a total more than once. Facts and profile information depend on the relevant profiling or extraction work being run again. Ask remembers your last five questions for follow-ups; document RAG is not included.
- **Data Explorer:** The documented query behavior is read-only, one `SELECT` against one table at a time. Multi-table joins are not supported. Results are not masked, so real values may be displayed. Use appropriate source database permissions and data-handling controls. Explorer may be disabled by default or configured for local landed files.
- **Documentation:** Generated documents are limited by the evidence available in the workspace. Missing information should be identified as missing or requiring confirmation, not presented as fact.
- **Connectors and models:** Availability depends on the exact release and configuration. A connector appearing in code or a selection list does not by itself mean it has been verified.

## Release status

This release is described as a preview in the project feature documentation. Core release checks and feature work have been completed, but each deployment should be validated in its own environment before being treated as production-ready.

Check the `FEATURES.md` included with the exact release you download for current feature scope, availability, and status.

## Documentation

| Guide | Description |
|---|---|
| [Getting Started](GETTING_STARTED.md) | Installation, first-time setup, and troubleshooting |
| [Features](FEATURES.md) | Open Source capabilities, limitations, and release status |
| [Architecture](ARCHITECTURE.md) | Application architecture |
| [Configuration](CONFIGURATION.md) | Application configuration |
| [Connectors](CONNECTORS.md) | Database and integration support |
| [Deployment](DEPLOYMENT.md) | Deployment and maintenance |
| [Security](SECURITY.md) | Security practices and safe operation |
| [Contributing](CONTRIBUTING.md) | Contribution guidelines |

## Contact

For more information about MagnifyData, visit our website or contact the team.

- **Website:** [https://www.magnifydata.net/](https://www.magnifydata.net/)
- **Email:** [founder@magnifydata.net](mailto:founder@magnifydata.net)
- **LinkedIn:** [Follow MagnifyData](https://www.linkedin.com/company/magnifydata/) for new releases and what we learn while building it

## Contributing

Contributions and feedback are welcome. You can help by reporting bugs, suggesting improvements, improving documentation, submitting code changes, or sharing use cases.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

MagnifyData is released under the Apache License 2.0. See [LICENSE](LICENSE) for the license terms.

The license does not grant rights to use the MagnifyData name or trademarks except as permitted by applicable law and the license terms.

---

<div align="center">

**MagnifyData**

*Make your data understandable.*

</div>
