# CourseAtlas (Corrective RAG)

Local corrective RAG web app that grades retrieved course excerpts and rewrites weak queries before answering with numbered citations.

## What it does

Standard RAG grabs the top few chunks and hopes for the best, which means a slightly off-phrased student question gets you a polite shrug. CourseAtlas wraps FAISS retrieval in a LangGraph loop that grades each passage against the original question, keeps useful partial matches, and rewrites weak searches up to two times before either answering with citations or abstaining. You can run it against the 3 bundled sample courses or upload up to 20 of your own PDF, CSV, DOCX, and TXT files into an isolated in-memory index, all running locally over Ollama so nothing leaves `127.0.0.1`.

## Demo

![CourseAtlas Corrective RAG landing view](media/landing.png)

![Grounded Q&A with search trace and source excerpts](media/qa_with_trace.png)

![Custom document upload and search mode settings](media/uploads_and_settings.png)

## Installation

Requirements:

- Python 3.11
- [Ollama](https://ollama.com/download/windows) running locally on `127.0.0.1:11434`
- Local Ollama models: `llama3.2:3b` and `nomic-embed-text`

Create a virtual environment, install dependencies, and pull both models (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Quick start

Build the local FAISS index for the sample courses and start the Gradio server:

```powershell
python -m src.ingest
python -m src.app
```

Open `http://127.0.0.1:7860` and you should see the CourseAtlas chat interface with the `Search scope` dropdown, `Use your own documents` upload drawer, `How the latest answer was found` trace accordion, and `Advanced settings` mode toggle (`Thorough search (recommended)` vs `Standard search`).

## Project structure

```text
Project03-corrective-rag/
├── data/
│   ├── artificial_intelligence/  # glossary.txt, lecture.pdf, reference.csv, study_notes.docx
│   ├── data_mining/              # same four formats for Data Mining
│   └── robotics/                 # same four formats for Robotics and ROS 2
├── media/                        # UI screenshots for this README
├── src/
│   ├── __init__.py               # package marker so `python -m src.app` actually works
│   ├── app.py                    # Gradio 6.30 UI, upload handler, and search trace viewer
│   ├── config.py                 # model names, chunking, upload limits, and score cutoff
│   ├── corrective.py             # LangGraph retrieve-grade-rewrite-generate/abstain loop
│   ├── document_loader.py        # text extraction for PDF, CSV, DOCX, and TXT
│   ├── evaluate.py               # 8-case paired Standard vs Corrective RAG script
│   ├── ingest.py                 # CLI entry point to build and save the FAISS index
│   ├── rag_chain.py              # single-pass baseline RAG chain and prompt
│   ├── retriever.py              # course filter and cosine similarity threshold
│   ├── text_processor.py         # whitespace cleanup and RecursiveCharacterTextSplitter
│   ├── uploads.py                # in-memory FAISS builder with file count and 20 MB guards
│   └── vector_store.py           # FAISS IndexFlatIP + JSON metadata + SHA-256 fingerprint
├── tests/
│   ├── test_corrective.py        # 8 unit tests for grading, rewrites, partial merge, uploads
│   └── test_rag.py               # 8 unit tests for loaders, persistence, citations, abstention
├── .gitignore
├── LICENSE
└── requirements.txt
```

## Configuration

| Variable / Setting | What it does | Default |
|---|---|---|
| `RAG_LLM` | Ollama chat model for grading, rewriting, and answering | `llama3.2:3b` |
| `RAG_EMBEDDINGS` | Ollama embedding model for document and query vectors | `nomic-embed-text` |
| `OLLAMA_URL` | Base URL for the local Ollama server | `http://127.0.0.1:11434` |
| `CHUNK_SIZE` | Character limit per text chunk (`src/config.py`) | `800` |
| `CHUNK_OVERLAP` | Character overlap between consecutive chunks (`src/config.py`) | `150` |
| `TOP_K` | Maximum chunks retrieved per search pass (`src/config.py`) | `4` |
| `MIN_SCORE` | Minimum cosine similarity to keep a match (`src/config.py`) | `0.35` |
| `MAX_REWRITES` | Maximum query rewrite attempts in corrective mode (`src/config.py`) | `2` |
| `MAX_UPLOAD_FILES` | Maximum files per custom upload session (`src/config.py`) | `20` |
| `MAX_UPLOAD_BYTES` | Combined upload size cap in bytes (`src/config.py`) | `20971520` (20 MB) |

## Dataset

The bundled `data/` folder contains 12 sample files across 3 courses (`Data Mining`, `Robotics and ROS 2`, `Artificial Intelligence`), with 4 formats per course: `lecture.pdf`, `reference.csv`, `study_notes.docx`, and `glossary.txt`. `src/document_loader.py` preserves page, CSV row, or DOCX paragraph/table locations, and `src/text_processor.py` splits the cleaned text into 37 chunks indexed under `vectorstore/`. Custom uploads (`src/uploads.py`) accept up to 20 files (20 MB total, capped at 2,000 chunks) and stay in memory for the active session only.

## Approach

`src/vector_store.py` prepends Nomic prefixes (`search_document: ` and `search_query: `), L2-normalizes vectors, and stores them in `faiss.IndexFlatIP` with JSON metadata and a SHA-256 corpus fingerprint. In corrective mode (`src/corrective.py`), LangGraph runs `retrieve -> grade`: `llama3.2:3b` (temperature `0`, `num_ctx=4096`) grades each candidate excerpt individually with a YES/NO check (`is_affirmative`), retaining accepted chunks across attempts while dropping rejected ones. If no excerpts pass or `generate` still returns `INSUFFICIENT`, `rewrite` generates one alternate query (stopping early on empty, multiline, oversized, or duplicate queries) up to `MAX_REWRITES=2`, then either generates a cited answer with citation ID validation or falls back to abstention.

## Results

- Offline unit suite (`tests/test_corrective.py` and `tests/test_rag.py` with mock embeddings and deterministic model outputs): 16/16 passing (`1.76s`).
- Bundled sample index (`vectorstore/chunks.json`): 37 chunks indexed with `nomic-embed-text`.
- Live paired evaluation (`src/evaluate.py` against `nomic-embed-text` and `llama3.2:3b`): 8/8 expected-source/abstention checks in `standard` mode and 7/8 in `corrective` mode (abstaining after 3 attempts on `"How do systems roll up summarized historical facts?"`, where the source excerpt defines `"Roll-up"` without mentioning `"historical facts"`).

## Reproducing the results

Run the offline unit suite without Ollama:

```powershell
python -m unittest discover -s tests -v
```

With Ollama running and both models pulled, build the sample index and run the 8-case paired comparison:

```powershell
python -m src.ingest
python -m src.evaluate
```

## What I learned

Asking a small 3B model to grade four concatenated excerpts in one JSON blob caused it to mis-index IDs and drop the actual source chunk. Switching to one binary YES/NO check per excerpt, routing `INSUFFICIENT` generation back to `rewrite` while keeping partial evidence, and matching `num_ctx=4096` with `RAGChain` (so Ollama stops reloading VRAM between modes) brought live Corrective evaluation from 4/8 to 7/8. Capping rewrites at two and halting on normalized duplicate queries keeps the graph from spinning when the answer simply is not in the notes.

## License

MIT License, see [LICENSE](LICENSE).
