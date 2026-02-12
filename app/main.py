"""FastAPI application entry point."""

import logging

from fastapi import FastAPI
from fastapi import HTTPException as FastAPIHTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.requests import Request
from fastapi.responses import JSONResponse

from app.api.ask import router as ask_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.core.config import Settings, get_settings
from app.llm.client import EmbeddingClient, LLMClient, ProviderUnavailableError
from app.llm.factory import create_embedding_client, create_llm_client
from app.services.ingestion import DocumentIngestionError
from app.vectorstore.store import ChromaVectorStore, VectorStore

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    vector_store: VectorStore | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    config = settings or get_settings()
    application = FastAPI(title=config.app_name)
    application.state.settings = config
    application.state.llm_client = llm_client or create_llm_client(config)
    application.state.embedding_client = embedding_client or create_embedding_client(config)
    application.state.vector_store = vector_store or ChromaVectorStore(
        config.chroma_persist_directory
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(ask_router)

    @application.exception_handler(DocumentIngestionError)
    async def handle_document_error(
        request: Request, error: DocumentIngestionError
    ) -> JSONResponse:
        """Return validation failures using one stable error response shape."""
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "invalid_document", "message": str(error)}},
        )

    @application.exception_handler(FastAPIHTTPException)
    async def handle_http_error(
        request: Request, error: FastAPIHTTPException
    ) -> JSONResponse:
        """Return expected HTTP errors using the centralized response shape."""
        return JSONResponse(
            status_code=error.status_code,
            content={
                "error": {
                    "code": "not_found" if error.status_code == 404 else "request_error",
                    "message": str(error.detail),
                }
            },
        )

    @application.exception_handler(ProviderUnavailableError)
    async def handle_provider_error(
        request: Request, error: ProviderUnavailableError
    ) -> JSONResponse:
        """Report unavailable model providers without disguising them as server bugs."""
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "provider_unavailable",
                    "message": str(error),
                }
            },
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
        """Log unexpected errors and avoid exposing internal details to API callers."""
        logger.exception("unhandled_request_error", exc_info=error)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "The request could not be completed.",
                }
            },
        )

    return application


app = create_app()