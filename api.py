"""
FastAPI entry point for the Multimodal Conversational CRAG POC.

This module runs independently of app.py and reuses the existing component
classes. It does not import or call app.py.

Run from the project root:
    python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload

Open:
    http://127.0.0.1:8000/docs
"""

import os
import time
import threading
from pathlib import Path
from typing import Optional

import chromadb
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from config import (
    PDF_DIR,
    AUDIO_DIR,
    VIDEO_DIR,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    INITIAL_SEARCH_K,
    RERANK_TOP_K,
    RETRY_SEARCH_K,
    RETRY_RERANK_K,
)

from parser import PDFParser
from audio_parser import AudioParser
from video_parser import VideoParser
from video_frame_parser import VideoFrameParser
from video_frame_processor import VideoFrameProcessor
from chunker import DocumentChunker
from embedder import DocumentEmbedder
from search import SemanticSearcher
from reranker import CrossEncoderReranker
from judge import RetrievalJudge
from llm import LocalLLM


app = FastAPI(
    title="Multimodal Conversational CRAG API",
    description=(
        "REST API for indexing PDF, audio and video files and asking "
        "questions using the existing multimodal CRAG pipeline.\n\n"
        "## RAG pipeline architecture\n\n"
        "The diagram below shows the document-indexing path and the question-answering "
        "path, including the Retrieval Judge and CRAG retry.\n\n"
        "![Multimodal RAG pipeline architecture](/rag-architecture.svg)\n\n"
        "**Main endpoints:** `POST /index` indexes a document; `POST /chat` asks a "
        "question; `GET /health` checks API responsiveness; `GET /collections` "
        "shows ChromaDB collection counts."
    ),
    version="1.0.0",
)

SUPPORTED_PDF = {".pdf"}
SUPPORTED_AUDIO = {".mp3", ".wav", ".m4a", ".flac"}
SUPPORTED_VIDEO = {".mp4", ".avi", ".mov", ".mkv"}
SUPPORTED_EXTENSIONS = SUPPORTED_PDF | SUPPORTED_AUDIO | SUPPORTED_VIDEO

# The current parser/chunker pipeline writes shared files such as
# extracted.json, chunks.json and video_frames.json. Serialize indexing
# and querying to avoid an API query reading those files during indexing.
PIPELINE_LOCK = threading.RLock()

# Load expensive query components lazily, after a collection has been indexed.
_components = None
_components_lock = threading.Lock()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask")
    source: Optional[str] = Field(
        default=None,
        description=(
            "Optional exact source filename, for example 'Hindi.mp4'. "
            "Must match the source metadata stored in ChromaDB."
        ),
    )


def _safe_filename(filename: Optional[str]) -> str:
    """Return a basename only, handling both Windows and POSIX paths."""
    if not filename:
        raise HTTPException(status_code=400, detail="Uploaded file has no filename")

    # Uploads may originate from a Windows client while the API runs elsewhere.
    name = filename.replace("\\", "/").split("/")[-1].strip()

    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")

    return name


def _destination_for_extension(extension: str) -> Path:
    if extension in SUPPORTED_PDF:
        return Path(PDF_DIR)
    if extension in SUPPORTED_AUDIO:
        return Path(AUDIO_DIR)
    if extension in SUPPORTED_VIDEO:
        return Path(VIDEO_DIR)
    raise HTTPException(
        status_code=400,
        detail=f"Unsupported file extension '{extension}'. "
               f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}",
    )


def _get_components():
    """
    Initialize query components once per API process.

    SemanticSearcher uses get_collection(), so the collection must exist
    before the first chat request. Index a document first if this is a new
    ChromaDB directory.
    """
    global _components

    if _components is not None:
        return _components

    with _components_lock:
        if _components is None:
            client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
            collection_names = {
                getattr(item, "name", item)
                for item in client.list_collections()
            }

            if COLLECTION_NAME not in collection_names:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"ChromaDB collection '{COLLECTION_NAME}' does not "
                        "exist yet. Index a document through POST /index first."
                    ),
                )

            _components = {
                "searcher": SemanticSearcher(),
                "reranker": CrossEncoderReranker(),
                "judge": RetrievalJudge(),
                "llm": LocalLLM(),
            }

    return _components


def _invalidate_components():
    """Force query components to be initialized against the current index."""
    global _components
    with _components_lock:
        _components = None


def _index_file(source_path: Path, source_name: str) -> dict:
    """
    Run the same per-file indexing stages used by app.py.

    This function is called in a worker thread because parsing, transcription,
    vision processing and embedding can take a long time.
    """
    extension = source_path.suffix.lower()
    started = time.perf_counter()

    with PIPELINE_LOCK:
        if extension in SUPPORTED_PDF:
            PDFParser().parse_pdf(str(source_path))

        elif extension in SUPPORTED_AUDIO:
            AudioParser().parse_audio(str(source_path))

        elif extension in SUPPORTED_VIDEO:
            # Branch 1: extract audio and transcribe the video's speech.
            VideoParser().parse_video(str(source_path))

            # Branch 2: extract sampled frames and describe them with vision.
            frames = VideoFrameParser().parse_video_frames(str(source_path))
            if not frames:
                raise RuntimeError("No video frames were extracted.")

            frame_processor = VideoFrameProcessor()
            processed_frames = frame_processor.process_frames(frames)

            if not processed_frames:
                raise RuntimeError(
                    "No video frames were processed. Check the Ollama "
                    "connection and configured vision model."
                )

            frame_processor.save_results(processed_frames)

        else:
            raise ValueError(f"Unsupported file extension: {extension}")

        # Keep the existing project methods and call sequence.
        chunks = DocumentChunker().chunk_document(source_name=source_name)
        DocumentEmbedder().create_embeddings()

        # Refresh lazy query objects after indexing has completed.
        _invalidate_components()

        elapsed = time.perf_counter() - started

        # The chunker methods in this project return the generated chunks.
        chunk_count = len(chunks) if chunks is not None else None

        return {
            "source": source_name,
            "file_type": extension,
            "chunks_created": chunk_count,
            "indexing_time_seconds": round(elapsed, 3),
            "collection": COLLECTION_NAME,
        }


def _answer_question(question: str, source: Optional[str]) -> dict:
    """Run the existing rewrite → retrieve → rerank → judge → retry → answer flow."""
    started = time.perf_counter()

    with PIPELINE_LOCK:
        components = _get_components()
        searcher = components["searcher"]
        reranker = components["reranker"]
        judge = components["judge"]
        llm = components["llm"]

        search_query = llm.rewrite_question(question)

        # Initial retrieval and reranking.
        results = searcher.search(
            search_query,
            top_k=INITIAL_SEARCH_K,
            source=source,
        )
        results = reranker.rerank(
            question,
            results,
            top_k=RERANK_TOP_K,
        )
        context = searcher.build_context(results)

        retry_performed = False
        judge_score = None
        decision = "NO_CONTEXT"

        # Match app.py behavior: if there is no context, do not call the judge
        # or generate an answer.
        if context:
            judge_score, decision = judge.evaluate(question, context)

            if decision == "BAD":
                retry_performed = True

                results = searcher.search(
                    search_query,
                    top_k=RETRY_SEARCH_K,
                    source=source,
                )
                results = reranker.rerank(
                    question,
                    results,
                    top_k=RETRY_RERANK_K,
                )
                context = searcher.build_context(results)

                if context:
                    judge_score, decision = judge.evaluate(question, context)
                else:
                    decision = "BAD"

 #       if decision == "GOOD" and context:
 #           answer = llm.generate_response(question, context)
 #       else:
 #           answer = (
 #               "Sorry, I couldn't find enough relevant information "
 #               "in the indexed documents."
 #           )
        if decision == "GOOD" and context:
            print("\n[DEBUG] Retrieval accepted.", flush=True)
            print("[DEBUG] Calling llm.generate_response()...", flush=True)

            llm_start = time.perf_counter()

            answer = llm.generate_response(question, context)

            llm_elapsed = time.perf_counter() - llm_start

            print(
                f"[DEBUG] LLM call completed in {llm_elapsed:.2f} seconds.",
                flush=True,
            )
            print(f"[DEBUG] Answer length: {len(answer)} characters.", flush=True)

        else:
            answer = (
                "Sorry, I couldn't find enough relevant information "
                "in the indexed documents."
            )

        elapsed = time.perf_counter() - started

        return {
            "question": question,
            "search_query": search_query,
            "source_filter": source,
            "answer": answer,
            "retrieval_status": decision,
            "judge_score": judge_score,
            "retry_performed": retry_performed,
            "context_length": len(context or ""),
            "processing_time_seconds": round(elapsed, 3),
        }


@app.get("/rag-architecture.svg", include_in_schema=False)
def rag_architecture_diagram():
    """Serve the architecture SVG embedded in the Swagger description."""
    svg = r'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="780" viewBox="0 0 1100 780" role="img" aria-labelledby="title desc">
  <title id="title">Multimodal Conversational RAG / CRAG Pipeline</title>
  <desc id="desc">Indexing pipeline for PDF, audio and video documents, and query pipeline with vector search, reranking, retrieval judging, retry and answer generation.</desc>
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L9,3 z" fill="#526579"/></marker>
    <style>
      .heading{font:700 22px Arial,sans-serif;fill:#14283e}
      .subheading{font:700 16px Arial,sans-serif;fill:#14283e}
      .label{font:14px Arial,sans-serif;fill:#14283e}
      .small{font:12px Arial,sans-serif;fill:#33485e}
      .box{stroke:#8ba0b5;stroke-width:1.5;rx:12;ry:12}
      .arrow{fill:none;stroke:#526579;stroke-width:2.2;marker-end:url(#arrow)}
      .dashed{fill:none;stroke:#ad6b20;stroke-width:2.2;stroke-dasharray:7 5;marker-end:url(#arrow)}
    </style>
  </defs>
  <rect width="1100" height="780" fill="#ffffff"/>
  <text x="550" y="35" text-anchor="middle" class="heading">Multimodal Conversational RAG / CRAG</text>

  <rect x="24" y="55" width="1052" height="230" rx="16" fill="#f4f8fc" stroke="#c8d6e4"/>
  <text x="48" y="83" class="subheading">1. Document indexing</text>
  <rect x="48" y="105" width="190" height="68" class="box" fill="#e5efff"/>
  <text x="143" y="132" text-anchor="middle" class="label">PDF / Audio / Video</text>
  <text x="143" y="153" text-anchor="middle" class="small">POST /index</text>
  <path d="M238 139 H278" class="arrow"/>
  <rect x="280" y="105" width="225" height="68" class="box" fill="#e8f5ee"/>
  <text x="392" y="130" text-anchor="middle" class="label">Extract content</text>
  <text x="392" y="151" text-anchor="middle" class="small">Docling · Whisper · OpenCV</text>
  <text x="392" y="165" text-anchor="middle" class="small">Gemma vision descriptions</text>
  <path d="M505 139 H545" class="arrow"/>
  <rect x="547" y="105" width="160" height="68" class="box" fill="#fff1d9"/>
  <text x="627" y="132" text-anchor="middle" class="label">Chunk text</text>
  <text x="627" y="153" text-anchor="middle" class="small">DocumentChunker</text>
  <path d="M707 139 H747" class="arrow"/>
  <rect x="749" y="105" width="135" height="68" class="box" fill="#f0eaff"/>
  <text x="816" y="132" text-anchor="middle" class="label">Embed</text>
  <text x="816" y="153" text-anchor="middle" class="small">BGE-M3</text>
  <path d="M884 139 H924" class="arrow"/>
  <rect x="926" y="105" width="125" height="68" class="box" fill="#dff4f1"/>
  <text x="988" y="132" text-anchor="middle" class="label">ChromaDB</text>
  <text x="988" y="153" text-anchor="middle" class="small">Persistent index</text>
  <text x="550" y="225" text-anchor="middle" class="small">Video frames are described as text by the vision model; those descriptions are embedded with other chunks.</text>
  <text x="550" y="246" text-anchor="middle" class="small">The index is reused by the question-answering path below.</text>

  <rect x="24" y="305" width="1052" height="450" rx="16" fill="#fbfcfe" stroke="#c8d6e4"/>
  <text x="48" y="334" class="subheading">2. Question answering (POST /chat)</text>
  <rect x="48" y="365" width="160" height="62" class="box" fill="#e5efff"/>
  <text x="128" y="390" text-anchor="middle" class="label">User question</text>
  <text x="128" y="410" text-anchor="middle" class="small">Optional source filter</text>
  <path d="M208 396 H248" class="arrow"/>
  <rect x="250" y="365" width="175" height="62" class="box" fill="#e8f5ee"/>
  <text x="337" y="390" text-anchor="middle" class="label">Rewrite question</text>
  <text x="337" y="410" text-anchor="middle" class="small">Qwen local LLM</text>
  <path d="M425 396 H465" class="arrow"/>
  <rect x="467" y="365" width="175" height="62" class="box" fill="#dff4f1"/>
  <text x="554" y="390" text-anchor="middle" class="label">Semantic search</text>
  <text x="554" y="410" text-anchor="middle" class="small">BGE-M3 + ChromaDB</text>
  <path d="M642 396 H682" class="arrow"/>
  <rect x="684" y="365" width="165" height="62" class="box" fill="#fff1d9"/>
  <text x="766" y="390" text-anchor="middle" class="label">CrossEncoder</text>
  <text x="766" y="410" text-anchor="middle" class="small">Rerank candidates</text>
  <path d="M849 396 H889" class="arrow"/>
  <rect x="891" y="365" width="155" height="62" class="box" fill="#f0eaff"/>
  <text x="968" y="390" text-anchor="middle" class="label">Build context</text>
  <text x="968" y="410" text-anchor="middle" class="small">Top ranked chunks</text>
  <path d="M968 427 V462" class="arrow"/>
  <rect x="836" y="464" width="210" height="65" class="box" fill="#f0eaff"/>
  <text x="941" y="489" text-anchor="middle" class="label">Retrieval Judge</text>
  <text x="941" y="510" text-anchor="middle" class="small">Is context sufficient?</text>
  <path d="M836 497 H745" class="arrow"/>
  <rect x="555" y="464" width="188" height="65" class="box" fill="#e4f5e9"/>
  <text x="649" y="489" text-anchor="middle" class="label">GOOD</text>
  <text x="649" y="510" text-anchor="middle" class="small">Generate final answer</text>
  <path d="M649 529 V570" class="arrow"/>
  <rect x="555" y="572" width="188" height="58" class="box" fill="#e5efff"/>
  <text x="649" y="596" text-anchor="middle" class="label">Qwen local LLM</text>
  <text x="649" y="615" text-anchor="middle" class="small">Answer from context</text>
  <path d="M743 601 H790" class="arrow"/>
  <rect x="792" y="572" width="254" height="58" class="box" fill="#dff4f1"/>
  <text x="919" y="596" text-anchor="middle" class="label">Return answer to client</text>
  <text x="919" y="615" text-anchor="middle" class="small">JSON response from /chat</text>
  <path d="M941 529 V548 H457 V601 H553" class="dashed"/>
  <text x="463" y="542" class="small" fill="#8b5318">BAD: broaden retrieval and rerank again</text>
  <path d="M941 529 V688 H649 V632" class="arrow"/>
  <text x="810" y="679" class="small">If retry is still insufficient, return fallback message</text>
  <text x="48" y="724" class="small">Reranker: orders chunks by relevance. Judge: decides whether assembled context is sufficient.</text>
</svg>'''
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/")
def root():
    return {
        "name": "Multimodal Conversational CRAG API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    # This confirms that the API process is responding; it does not guarantee
    # that Ollama or every model is currently available.
    return {"status": "ok"}


@app.post("/index")
async def index_document(file: UploadFile = File(...)):
    """
    Upload and index one PDF, audio file or video file.

    One file per request is intentional because the current project uses
    shared intermediate files (for example extracted.json and chunks.json).
    """
    source_name = _safe_filename(file.filename)
    extension = Path(source_name).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {extension or '(no extension)'}",
        )

    destination_dir = _destination_for_extension(extension)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination_path = destination_dir / source_name

    try:
        # Stream to disk instead of holding the entire media file in memory.
        with destination_path.open("wb") as output:
            while True:
                data = await file.read(1024 * 1024)
                if not data:
                    break
                output.write(data)

        result = await run_in_threadpool(
            _index_file,
            destination_path,
            source_name,
        )

        return {
            "status": "success",
            "message": "File indexed successfully.",
            **result,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Indexing failed: {exc}",
        ) from exc
    finally:
        await file.close()


@app.post("/chat")
async def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:
        result = await run_in_threadpool(
            _answer_question,
            question,
            request.source,
        )
        return result

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Question processing failed: {exc}",
        ) from exc


@app.get("/collections")
def collections():
    """Show available ChromaDB collections and their record counts."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        output = []

        for item in client.list_collections():
            name = getattr(item, "name", item)
            collection = client.get_collection(name=name)
            output.append({
                "name": name,
                "record_count": collection.count(),
            })

        return {
            "database_path": str(CHROMA_DB_DIR),
            "collections": output,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not inspect ChromaDB: {exc}",
        ) from exc
