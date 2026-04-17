# DataPilot Sentinel

Trust-first AI data analyst for automated EDA, preprocessing, and auditable business insights.

DataPilot Sentinel combines deterministic data tools with LLM flexibility, then enforces quality gates before allowing automated insight generation.

## Why DataPilot Sentinel

- Automated exploratory data analysis for CSV, Excel, JSON, SQL, and SQLite
- End-to-end preprocessing pipeline with reproducible outputs
- Trust and governance controls before insight generation
- Evidence ledger for auditability and review
- Hybrid architecture: deterministic routing first, LLM fallback second

## Core Capabilities

### 1) EDA Engine

- Shape, schema, and profile generation
- Missing value analysis
- Duplicate detection
- Numeric summary statistics
- Correlation analysis
- Business KPI summaries (for compatible datasets)

### 2) Preprocessing Engine

- Missing-value imputation
  - Numeric: median
  - Categorical: mode (fallback Unknown)
- Duplicate row removal
- Outlier capping (hybrid fences from IQR, Z-score, and robust MAD)
- Downloadable analyzed CSV output

### 3) Trust Layer

- Schema contract validation
- Gate-based certification with deterministic quality score (0-100)
- Auto-blocking when quality is below threshold or critical gates fail
- Distribution stability proxy checks
- Consistency checks for common business rules
- Evidence ledger JSON for key analytical claims

## Project Structure

- `app.py`: Gradio UI, orchestration, status and download outputs
- `agent.py`: hybrid routing + LangGraph ReAct fallback
- `analyst.py`: deterministic analysis and preprocessing engine
- `tools.py`: LangChain tool wrappers
- `trust.py`: certification, gates, significance tests, evidence
- `ui.py`: markdown rendering for UI panels
- `loader.py`: unified multi-format data loader
- `test_agent.py`: regression/accuracy test harness

## Quickstart

### 1) Clone

```bash
git clone https://github.com/NikhilRaman12/DataPilot-Sentinel.git
cd DataPilot-Sentinel
```

### 2) Create environment and install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3) Configure environment

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_key_here
```

### 4) Run the app

```bash
python app.py
```

Open the Gradio URL shown in terminal, upload a dataset, and run analysis.

## Accuracy Check

Run the included regression harness:

```bash
python test_agent.py
```

The suite validates core analytical behaviors such as load, EDA, KPI extraction, and follow-up behavior.

## Trust Output Semantics

For each run, DataPilot Sentinel returns:

- Trust verdict: READY, CONDITIONALLY_READY, or NOT_READY
- Confidence level
- Deterministic quality score
- Gate failures (if any)
- Auto-block status
- Evidence ledger JSON file

When blocked, report generation is intentionally halted to prevent low-trust automated insights.

## Supported File Types

- `.csv`
- `.xlsx`, `.xls`
- `.json`
- `.sql`
- `.db`, `.sqlite`, `.sqlite3`

## Notes

- Runtime-generated folders (`uploads/`, `analyzed/`) are excluded from git.
- Secrets are excluded via `.gitignore`.
- This project is designed to automate repetitive analyst workflows while preserving trust and auditability.

## License

No license file is currently included. Add a license (for example MIT) before broad public distribution.
