"""Document upload and listing endpoints."""

import logging
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import Response

from app.models.qa import DocumentResponse, DocumentUploadResponse
from app.services.ingestion import chunk_pages, extract_pdf_pages, sanitize_filename
from app.vectorstore.store import VectorStore

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)


@router.post("", response_model=DocumentUploadResponse, status_code=201)
def upload_document(
    request: Request, file: Annotated[UploadFile, File()]
) -> DocumentUploadResponse:
    """Validate, extract, embed, and persist one uploaded PDF."""
    settings = request.app.state.settings
    max_size_bytes = settings.max_upload_size_mb * 1024 * 1024
    content = file.file.read(max_size_bytes + 1)
    safe_name = sanitize_filename(file.filename or "")
    pages = extract_pdf_pages(safe_name, content, max_size_bytes)
    chunks = chunk_pages(pages, safe_name, settings.chunk_size, settings.chunk_overlap)
    embeddings = request.app.state.embedding_client.embed_texts([chunk.text for chunk in chunks])
    document_id = str(uuid4())
    vector_store: VectorStore = request.app.state.vector_store
    vector_store.add_document(document_id, safe_name, chunks, embeddings)
    stored_document = next(
        document
        for document in vector_store.list_documents()
        if document.document_id == document_id
    )
    logger.info(
        "document_ingested",
        extra={"document_id": document_id, "document_name": safe_name, "chunk_count": len(chunks)},
    )
    return DocumentUploadResponse(
        id=document_id,
        name=safe_name,
        uploaded_at=stored_document.uploaded_at,
        chunks=len(chunks),
    )


@router.get("", response_model=list[DocumentResponse])
def list_documents(request: Request) -> list[DocumentResponse]:
    """List documents represented in the vector store."""
    vector_store: VectorStore = request.app.state.vector_store
    return [
        DocumentResponse(
            id=document.document_id,
            name=document.document_name,
            uploaded_at=document.uploaded_at,
        )
        for document in vector_store.list_documents()
    ]


@router.delete("/{document_id}", status_code=204)
def delete_document(request: Request, document_id: str) -> Response:
    """Delete a document and every vector indexed for it."""
    vector_store: VectorStore = request.app.state.vector_store
    if not any(document.document_id == document_id for document in vector_store.list_documents()):
        raise HTTPException(status_code=404, detail="Document not found.")
    vector_store.delete_document(document_id)
    logger.info("document_deleted", extra={"document_id": document_id})
    return Response(status_code=204)