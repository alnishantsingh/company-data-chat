# Company Data Chat (lightweight RAG)

Upload company files (PDF, DOCX, XLSX, CSV, TXT, MD, JSON) and ask questions about them.

## How it works
- **Hybrid retrieval**: BM25 keyword search + TF‑IDF character n‑gram similarity + information graph, merged with Reciprocal Rank Fusion, then reranked by query coverage.
- **Information graph**: entities (names, orgs, acronyms, money, dates, emails) extracted per chunk and linked by co‑occurrence; query entities pull in related chunks (1‑hop).
- **Memory**: per‑session conversation history in SQLite; follow‑up questions ("what about his salary?") are resolved using earlier turns; confirmed answers are stored as facts.
- **Grounded answers**: an LLM (NVIDIA API, or Anthropic) answers only from retrieved passages with citations. Without an API key it falls back to an offline extractive mode.
- **Question types**: specific questions, "summarize the doc", and "teach me X" lessons are each handled differently.
- **Confidence + "No"**: confidence = 50% retrieval evidence + 50% answer self‑assessment. Below `RAG_MIN_CONFIDENCE` (default 45) the app replies "No, I don't know that based on the uploaded data."

## Run locally
Create a `.env` file in this folder (it is git-ignored):
```
NVIDIA_API_KEY=nvapi-...
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
APP_PASSWORD=choose-a-password
```
Then:
```powershell
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```
Open http://localhost:8000. Data is stored in `data/rag.db`. Leave `APP_PASSWORD` out to disable the sign-in screen.

## Deploy (Render)
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Environment variables: `NVIDIA_API_KEY`, `NVIDIA_MODEL`, `APP_PASSWORD`

Note: on free hosting the disk is wiped on restart, so uploaded documents must be re-uploaded.

Optional settings: `RAG_MIN_CONFIDENCE` (default 45), `ANTHROPIC_API_KEY` + `RAG_MODEL` to use Claude instead.
