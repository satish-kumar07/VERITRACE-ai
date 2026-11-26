# VERITRACE AI: Autonomous Intelligence for News Verification & Evidence Tracing

VERITRACE AI is an autonomous, academic & hackathon-grade news verification system that investigates news articles, web links, and factual claims. It decomposes text into atomic claims, autonomously conducts multi-source web investigations, retrieves corroborating or refuting evidence using semantic similarity (FAISS), executes Natural Language Inference (NLI) classification using DeBERTa, evaluates multi-dimensional source credibility, and renders explainable verdicts and downloadable reports.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    User([User / Analyst]) -->|Claim / URL / Text| UI[Streamlit Frontend]
    UI -->|REST API Request| API[FastAPI Backend]

    subgraph Investigation Orchestration
        API --> Step1[Claim Extraction Agent]
        Step1 -->|Atomic Claims| Step2[Investigation Query Generator]
        Step2 -->|Search Queries| Step3[Autonomous Web Research]
        Step3 -->|Raw Articles| Step4[Article Parsing & Deduplication]
        Step4 -->|Clean Content| Step5[FAISS Vector Indexing & Retrieval]
        Step5 -->|Relevant Evidence Chunks| Step6[DeBERTa NLI Classifier]
        Step6 -->|Supports / Contradicts / Neutral| Step7[Source Credibility Agent]
        Step7 -->|Credibility Weights| Step8[Verification & Verdict Engine]
        Step8 -->|Structured Evaluation| Step9[Report Generation Agent]
    end

    Step9 -->|JSON / SQLite Persistence| DB[(SQLite Database)]
    Step9 -->|Result Payload| UI
```

---

## ⚡ Key Features

1. **Autonomous Claim Decomposition**: Decomposes complex multi-sentence narratives into individual atomic statements with entity and date tagging.
2. **Autonomous Multi-Source Search**: Dynamically generates diverse search queries targeting supporting, contradicting, and primary source evidence without fabricating results.
3. **Semantic Evidence Retrieval (FAISS)**: Breaks retrieved articles into sentence-bounded overlapping windows and retrieves Top-K relevant evidence via dense embeddings (`all-MiniLM-L6-v2`).
4. **DeBERTa NLI Classification**: Evaluates bidirectional entailment and contradiction between claims and evidence passages using a DeBERTa Natural Language Inference model (`cross-encoder/nli-deberta-v3-base`).
5. **Multi-Factor Source Credibility**: Dynamically evaluates domain authority, primary vs. secondary status, cross-source corroboration, and publication recency.
6. **Robust Fallbacks & Safety**:
   - Defends against Server-Side Request Forgery (SSRF) and private network probe attacks.
   - Sanitizes prompt injection attacks embedded inside unverified web pages.
   - Gracefully handles local Ollama connectivity status with heuristics when offline.
7. **Clean Streamlit Frontend**:
   - Live stage-by-stage progress bar.
   - Interactive breakdown of supporting vs. contradicting evidence.
   - Clickable source citations.
   - One-click JSON and PDF report exports.

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.11+
- (Optional but recommended) [Ollama](https://ollama.com/) with `qwen3:8b` or compatible model installed.

### 2. Running Backend (FastAPI)
Run using `python run.py backend` OR using `python -m uvicorn` (which avoids Windows Application Control policy blocking `.exe` wrapper binaries):
```bash
# Recommended (From Workspace Root):
python run.py backend

# OR from backend folder:
cd backend
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Swagger UI will be available at: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### 3. Running Frontend (Streamlit)
```bash
# Recommended (From Workspace Root):
python run.py frontend

# OR from frontend folder:
cd frontend
python -m streamlit run streamlit_app.py
```
- The dashboard will open at: `http://localhost:8501`

---

## 📊 Evaluation & Testing

A verification test suite and sample benchmark dataset are included in `tests/` and `data/test_claims.json`.

Run unit and integration tests:
```bash
pytest tests/ -v
```
