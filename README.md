# Autonomous Credit Risk Engine

A multi-agent credit underwriting service that combines deterministic financial analysis, SEC filing retrieval, and compliance checks. The service exposes a FastAPI endpoint and uses LangGraph to coordinate the agent workflow.

## Architecture

```mermaid
flowchart LR
    API[FastAPI API] --> RAG[Corporate RAG Agent]
    RAG --> Risk[Quantitative Risk Agent]
    Risk --> Compliance[Compliance Guard Agent]
    Compliance -->|Violation or high risk| HITL[Human Review Required]
    Compliance -->|Clear| Response[Assessment Response]

    RAG -.-> Qdrant[(Qdrant SEC Filings)]
    Risk -.-> OpenAI[OpenAI GPT-4o]
    Compliance -.-> OpenAI
```

### Agent flow

1. **Corporate RAG Agent** embeds the company name and retrieves up to three company-specific filing chunks from Qdrant.
2. **Quantitative Risk Agent** calculates debt-to-equity and combines the supplied Altman Z-Score with filing context to generate a structured risk summary.
3. **Compliance Guard Agent** applies deterministic policy checks and an LLM audit.
4. The workflow requires human review when a high-risk rating or compliance violation is detected.

The enforcement thresholds are:

- Altman Z-Score must not be below `1.81`.
- Debt-to-equity must not exceed `2.5`.

## Technology

- FastAPI and Uvicorn
- LangGraph and LangChain OpenAI
- OpenAI `gpt-4o` and `text-embedding-3-small`
- Qdrant vector database
- Pydantic
- Pytest and HTTPX
- Promptfoo evaluation configuration

## Prerequisites

- Docker Desktop and Docker Compose
- An OpenAI API key
- Python 3.11 or later for local development

## Run with Docker Compose

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your-api-key
```

Start Qdrant and the API:

```powershell
docker compose up --build
```

The services are available at:

- API: `http://localhost:8000`
- OpenAPI documentation: `http://localhost:8000/docs`
- Qdrant REST API: `http://localhost:6333`

Stop the services:

```powershell
docker compose down
```

## Run locally

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

$env:OPENAI_API_KEY="your-api-key"
$env:QDRANT_URL="http://localhost:6333"

# Start Qdrant separately
docker compose up qdrant

# Start the API
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

## Seed SEC filing data

The ingestion script creates the `sec_filings` Qdrant collection and inserts sample 10-K chunks for `Acme FinTech Ltd` and `Healthy FinTech Inc`.

```powershell
python -m src.tools.ingest_filings
```

Set `QDRANT_URL` when Qdrant is not running at `http://localhost:6333`:

```powershell
$env:QDRANT_URL="http://localhost:6333"
```

The ingestion operation is idempotent because each chunk uses a deterministic UUID.

## API

### Health check

```powershell
curl http://localhost:8000/health
```

Response:

```json
{
  "status": "healthy",
  "service": "autonomous-credit-risk-engine"
}
```

### Assess credit risk

```powershell
Invoke-RestMethod `
  -Uri "http://localhost:8000/api/v1/assess-credit" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{
    "company_name": "Acme FinTech Ltd",
    "raw_financials": {
      "total_debt": 150.0,
      "total_equity": 50.0,
      "z_score": 1.45
    }
  }'
```

Request fields:

| Field | Type | Description |
| --- | --- | --- |
| `company_name` | string | Company used for filing retrieval and the risk assessment. |
| `raw_financials` | object | Total debt, total equity, and Altman Z-Score values. |

The response includes the company details, calculated metrics, risk and compliance verdicts, human-review status, and an audit log. API errors are returned as HTTP 500 responses when agent execution fails.

## Tests

Run the test suite:

```powershell
pytest -q
```

The test fixture mocks OpenAI, embeddings, and Qdrant, so unit tests do not require live external services.

## Prompt evaluation

`config/promptfoo.yaml` contains a Promptfoo evaluation for the compliance auditor prompt.

```powershell
npx promptfoo eval --config config/promptfoo.yaml
```

Set `OPENAI_API_KEY` before running an evaluation.

##  Project layout

```text
src/
  main.py                 FastAPI application and routes
  core/graph.py           LangGraph workflow definition
  agents/
    rag_agent.py          SEC filing retrieval
    risk_agent.py         Financial metrics and risk narrative
    compliance_agent.py   Policy and compliance audit
  schemas/portfolio.py    Pydantic workflow models
  tools/ingest_filings.py Qdrant collection seeding
config/promptfoo.yaml      Prompt evaluation configuration
tests/                    Graph and API tests
```
