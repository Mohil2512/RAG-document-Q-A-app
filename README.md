# DocuMind

DocuMind is a local-first document Q&A application. Upload PDFs, ask questions in plain language, and receive answers grounded in retrieved passages with document and page citations. When the indexed passages do not support an answer, DocuMind returns: **I couldn't find this in the uploaded documents**.

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> EXTRACT[Extract text per page]
    EXTRACT --> CHUNK[Chunk at 800 chars with 150 overlap]
    CHUNK --> EMBED[Provider embedding client]
    EMBED --> CHROMA[(Persistent ChromaDB)]
    QUESTION[Question] --> QEMBED[Embed query]
    QEMBED --> RETRIEVE[Retrieve top-k passages]
    CHROMA --> RETRIEVE
    RETRIEVE --> PROMPT[Grounded prompt with source labels]
    PROMPT --> LLM[Provider LLM]
    LLM --> ANSWER[Cited answer and source snippets]
```

## Run Locally

Requirements: Python 3.11, Node.js 20+, and (for local inference) Ollama. Copy `.env.example` to `.env`, choose a provider, and set its values. Install the backend and frontend dependencies:

```powershell
Copy-Item .env.example .env
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
npm ci
```

Start the API and frontend in separate terminals:

```powershell
uvicorn app.main:app --reload --port 8000
npm run dev
```

Open `http://localhost:5173`. The API is available at `http://localhost:8000`; its liveness endpoint is `GET /health`.

## Run With Docker

Set `.env` values for the selected provider, then run:

```powershell
docker compose up --build
```

Open `http://localhost:8080`. Compose persists Chroma data in the `chroma_data` volume and proxies API and SSE traffic through the frontend container. The API is also exposed at `http://localhost:8001` by default; change `API_PORT` if that host port is occupied. The default Ollama URL expects Ollama on the host; pull the configured models before asking questions:

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
```

## LLM Providers

Set `LLM_PROVIDER` to exactly one of `ollama`, `openai`, `azure_openai`, or `anthropic`. Credentials are read from environment variables and are never stored in source code.

| Provider | Required settings | Notes |
| --- | --- | --- |
| `ollama` | `OLLAMA_BASE_URL`, `OLLAMA_CHAT_MODEL`, `OLLAMA_EMBEDDING_MODEL` | Local chat and embedding models; no API key. |
| `openai` | `OPENAI_API_KEY`, `OPENAI_CHAT_MODEL`, `OPENAI_EMBEDDING_MODEL` | Uses OpenAI chat and embedding APIs. |
| `azure_openai` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_CHAT_DEPLOYMENT`, `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` | Deployment names must match the deployments in your Azure resource. |
| `anthropic` | `ANTHROPIC_API_KEY`, `ANTHROPIC_CHAT_MODEL`, plus Ollama embedding settings | Anthropic does not provide a general-purpose embedding API in this implementation, so embeddings use the configured local Ollama model. |

`LLMClient` and `EmbeddingClient` are independent protocols. `create_llm_client` and `create_embedding_client` select adapters from `LLM_PROVIDER`, while the FastAPI application accepts injected clients so tests can mock all model calls.

## API

Upload a PDF (maximum 20 MB):

```bash
curl -F "file=@report.pdf" http://localhost:8000/documents
```

List and delete documents:

```bash
curl http://localhost:8000/documents
curl -X DELETE http://localhost:8000/documents/DOCUMENT_ID
```

Ask a question:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What was the reported launch date?"}'
```

The response contains `answer` and `sources`; each source includes `document`, one-based `page`, `snippet`, and a similarity `score`. Follow-up requests may include up to six recent messages in `history`, using `role` (`user` or `assistant`) and `content` fields. The server rewrites follow-ups into a standalone retrieval question before searching.

Request a Server-Sent Events response with `POST /ask?stream=true`. Events are sent as `sources`, `token`, and `done`. Providers without streaming support fall back to one completion emitted as a single token event.

## Design Decisions

- **Chunking:** 800 characters with 150 characters of overlap balances context continuity with focused retrieval. Chunks are created independently per PDF page so page citations remain exact.
- **ChromaDB:** persistent local storage keeps setup approachable and supports explicit vectors from any configured embedding provider. The collection uses cosine distance and stores document, page, and chunk metadata alongside every vector.
- **Reducing hallucinations:** the prompt limits answers to retrieved context, treats document text as untrusted data rather than instructions, requires source labels, and specifies an exact no-answer response. A configurable similarity threshold avoids calling the model when nothing is sufficiently relevant. These are mitigations, not a proof that a generative model can never hallucinate.
- **Provider boundary:** separate chat and embedding protocols allow SDKs and credentials to change without changing retrieval or API logic. Anthropic chat uses Ollama for embeddings because Anthropic has no general-purpose embedding API here.
- **Local persistence:** Chroma is appropriate for a small portfolio/demo deployment; the app does not claim multi-tenant isolation or production-grade distributed availability.

## Evaluation

The evaluation uses ten factual questions about a fictional sample PDF. It creates `eval/sample.pdf` if absent, embeds the sample, and reports the fraction of questions whose expected answer text appears in the top retrieved passages:

```powershell
python eval/run_eval.py
```

The evaluation exercises the configured embedding provider and Chroma, but does not call an LLM. It is a small retrieval smoke evaluation, not a measure of answer quality.

## Security and Limitations

PDF content can contain prompt-injection instructions. DocuMind labels retrieved content as untrusted and instructs the model to ignore instructions found inside documents, but prompt injection cannot be eliminated by prompting alone. Treat model output as untrusted, do not use it as authorization or executable input, and verify important claims against the cited page.

The project currently supports text-based PDFs only; image-only/scanned PDFs need OCR. Retrieval uses dense cosine similarity without reranking, hybrid search, access control, or document-level tenancy. Local Ollama availability and remote provider quotas affect response time and availability. The similarity threshold is a simple configurable cutoff, not a calibrated confidence score.

If upload fails with a provider-unavailable message while using Ollama, install/start Ollama on the host and pull both configured models. For Docker Compose, `OLLAMA_DOCKER_BASE_URL` defaults to `http://host.docker.internal:11434` so the backend container can reach the host service; `OLLAMA_BASE_URL` is reserved for running the backend directly on the host.

## Future Improvements

- Hybrid keyword and dense retrieval.
- Cross-encoder reranking and a broader evaluation dataset.
- OCR for scanned documents and structured table extraction.
- Authentication, per-user document isolation, and audit history.
- Azure AI Search for managed indexing, hybrid search, and enterprise-scale operations.

## Checks

```powershell
ruff check app tests eval
pytest --cov=app --cov-report=term-missing
npm run build
```

GitHub Actions runs Ruff, pytest with coverage, the Vite production build, and Docker image builds on pushes and pull requests.

Built with AI-assisted development (agentic tools), with all code reviewed and tested by me.