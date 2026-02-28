from fastapi import FastAPI, File, UploadFile, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import json
import os

from app.auth import verify_api_key
from app.models import ProcessResponse, OptimizeResponse, SuggestFieldsResponse
from app.ocr_service import process_document, optimize_document, suggest_fields_from_document

app = FastAPI(
    title="DeepRead-style OCR API",
    description="High-accuracy OCR with type-safe JSON and confidence flags.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths relative to project root (parent of app/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def root():
    """Serve landing page."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"message": "OCR API running. Use POST /v1/process with X-API-Key and file."}


@app.get("/app")
async def app_page():
    """Serve the OCR app (upload + confidence results)."""
    app_path = os.path.join(STATIC_DIR, "app.html")
    if os.path.isfile(app_path):
        return FileResponse(app_path)
    return {"message": "App not found. Ensure static/app.html exists."}


@app.get("/v1/suggest-fields")
async def suggest_fields_get():
    return {
        "error": "Method Not Allowed",
        "message": "Use POST with X-API-Key and file (PDF or image) to get suggested fields.",
        "docs": "/docs",
    }


@app.post("/v1/suggest-fields", response_model=SuggestFieldsResponse)
async def suggest_fields(
    file: UploadFile = File(...),
    _: str = Depends(verify_api_key),
):
    """
    Upload a document (PDF or image). Returns suggested extraction fields detected from the document structure.
    Use these to choose which fields to extract, then call POST /v1/process with the same file and extraction_schema.
    """
    content = await file.read()
    return suggest_fields_from_document(content, file.filename or "file")


@app.get("/v1/process")
async def process_get():
    """GET not allowed; use POST with X-API-Key and file."""
    return {
        "error": "Method Not Allowed",
        "message": "Use POST with X-API-Key header and multipart form: file, optional extraction_schema",
        "docs": "/docs",
    }


@app.post("/v1/process", response_model=ProcessResponse)
async def process(
    file: UploadFile = File(...),
    extraction_schema: str = Form(None),
    use_ai: bool = Form(False, description="If true, use AI model for schema extraction (requires AI_PROVIDER config)"),
    _: str = Depends(verify_api_key),
):
    """
    Upload a document (PDF or image). Returns structured JSON with confidence and HIL flags.
    Optional: pass `extraction_schema` as JSON string to extract typed fields (e.g. vendor, date, total).
    """
    content = await file.read()
    schema_obj = None
    if extraction_schema:
        try:
            schema_obj = json.loads(extraction_schema)
        except json.JSONDecodeError:
            pass
    return process_document(content, file.filename or "file", schema=schema_obj, use_ai=use_ai)


@app.get("/v1/optimize")
async def optimize_get():
    return {
        "error": "Method Not Allowed",
        "message": "Use POST with X-API-Key, file, and ground_truth (JSON). Optional: extraction_schema.",
        "docs": "/docs",
    }


@app.post("/v1/optimize", response_model=OptimizeResponse)
async def optimize(
    file: UploadFile = File(...),
    ground_truth: str = Form(..., description="JSON object: expected field names and values"),
    extraction_schema: str = Form(None),
    use_ai: bool = Form(False, description="If true, use AI model for schema extraction during optimize"),
    _: str = Depends(verify_api_key),
):
    """
    Optimize/train: upload a document and ground truth (expected extraction).
    Returns accuracy vs ground truth and suggestions to improve your schema.
    """
    content = await file.read()
    try:
        gt = json.loads(ground_truth)
    except json.JSONDecodeError as e:
        return OptimizeResponse(success=False, warnings=[f"Invalid ground_truth JSON: {e}"])
    schema_obj = None
    if extraction_schema:
        try:
            schema_obj = json.loads(extraction_schema)
        except json.JSONDecodeError:
            pass
    return optimize_document(
        content,
        file.filename or "file",
        ground_truth=gt,
        extraction_schema=schema_obj,
        use_ai=use_ai,
    )


@app.get("/favicon.ico")
async def favicon():
    """Avoid 404 when browser requests favicon."""
    favicon_path = os.path.join(STATIC_DIR, "favicon.ico")
    if os.path.isfile(favicon_path):
        return FileResponse(favicon_path, media_type="image/x-icon")
    from fastapi.responses import Response
    return Response(status_code=204)


@app.get("/health")
async def health():
    return {"status": "ok"}
