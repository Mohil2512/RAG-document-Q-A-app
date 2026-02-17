"""Question-answering endpoint."""

import json

from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse

from app.models.qa import AskRequest, AskResponse
from app.services.qa import QuestionAnsweringService

router = APIRouter(tags=["questions"])


def _event(name: str, payload: dict) -> str:
    """Encode one named server-sent event."""
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask_question(
    request: Request, payload: AskRequest, stream: bool = False
) -> Response | AskResponse:
    """Retrieve relevant passages and answer, optionally streaming SSE token events."""
    settings = request.app.state.settings
    service = QuestionAnsweringService(
        llm_client=request.app.state.llm_client,
        embedding_client=request.app.state.embedding_client,
        vector_store=request.app.state.vector_store,
        top_k=settings.retrieval_top_k,
        minimum_score=settings.retrieval_min_score,
    )
    if not stream:
        return service.ask(payload.question, payload.history)

    sources, tokens = service.stream(payload.question, payload.history)

    def event_stream():
        """Emit source metadata followed by answer tokens and a final event."""
        source_data = [source.model_dump() for source in sources]
        yield _event("sources", {"sources": source_data})
        answer_parts: list[str] = []
        try:
            for token in tokens:
                answer_parts.append(token)
                yield _event("token", {"token": token})
            yield _event("done", {"answer": "".join(answer_parts), "sources": source_data})
        except Exception:
            yield _event("error", {"message": "The answer stream was interrupted."})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )