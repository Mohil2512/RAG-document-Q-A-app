"""Application service for retrieving context and generating grounded answers."""

from collections.abc import Iterator

from app.llm.client import EmbeddingClient, LLMClient
from app.models.qa import AnswerSource, AskResponse, ConversationTurn
from app.services.prompting import NOT_FOUND_ANSWER, build_qa_prompts
from app.vectorstore.models import RetrievedChunk
from app.vectorstore.store import VectorStore


class QuestionAnsweringService:
    """Coordinate retrieval, relevance checks, prompt building, and generation."""

    def __init__(
        self,
        llm_client: LLMClient,
        embedding_client: EmbeddingClient,
        vector_store: VectorStore,
        top_k: int = 5,
        minimum_score: float = 0.15,
    ) -> None:
        self._llm_client = llm_client
        self._embedding_client = embedding_client
        self._vector_store = vector_store
        self._top_k = top_k
        self._minimum_score = minimum_score

    def retrieve(
        self, question: str, history: list[ConversationTurn] | None = None
    ) -> list[RetrievedChunk]:
        """Rewrite a follow-up when needed and retrieve sufficiently relevant chunks."""
        turns = (history or [])[-6:]
        search_question = question
        if turns:
            transcript = "\n".join(f"{turn.role}: {turn.content}" for turn in turns)
            rewrite_prompt = (
                f"Conversation:\n{transcript}\n\nLatest question:\n{question}\n\n"
                "Standalone search question:"
            )
            rewritten = self._llm_client.complete(
                "Rewrite the latest question as a concise standalone search query. "
                "Use only entities already present in the conversation. Return only the query; "
                "do not answer the question.",
                rewrite_prompt,
            ).strip()
            search_question = rewritten or question

        query_embedding = self._embedding_client.embed_query(search_question)
        results = self._vector_store.query(query_embedding, self._top_k)
        return [chunk for chunk in results if chunk.score >= self._minimum_score]

    def _sources(self, chunks: list[RetrievedChunk]) -> list[AnswerSource]:
        """Convert retrieved chunks to the stable API citation shape."""
        return [
            AnswerSource(
                document=chunk.document_name,
                page=chunk.page_number,
                snippet=chunk.text[:500],
                score=round(chunk.score, 4),
            )
            for chunk in chunks
        ]

    def ask(
        self, question: str, history: list[ConversationTurn] | None = None
    ) -> AskResponse:
        """Answer a question from sufficiently relevant uploaded document chunks."""
        relevant = self.retrieve(question, history)
        if not relevant:
            return AskResponse(answer=NOT_FOUND_ANSWER, sources=[])

        system_prompt, user_prompt = build_qa_prompts(question, relevant)
        answer = self._llm_client.complete(system_prompt, user_prompt).strip()
        return AskResponse(
            answer=answer or NOT_FOUND_ANSWER,
            sources=self._sources(relevant),
        )

    def stream(
        self, question: str, history: list[ConversationTurn] | None = None
    ) -> tuple[list[AnswerSource], Iterator[str]]:
        """Return sources and an answer-token iterator, falling back to one completion."""
        relevant = self.retrieve(question, history)
        if not relevant:
            return [], iter([NOT_FOUND_ANSWER])

        system_prompt, user_prompt = build_qa_prompts(question, relevant)
        streaming_method = getattr(self._llm_client, "stream", None)
        if callable(streaming_method):
            tokens = (token for token in streaming_method(system_prompt, user_prompt) if token)
        else:
            answer = self._llm_client.complete(system_prompt, user_prompt).strip()
            tokens = iter([answer or NOT_FOUND_ANSWER])
        return self._sources(relevant), tokens