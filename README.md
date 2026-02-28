# DocRead — OCR API for developers

High-accuracy OCR with **type-safe JSON**, **confidence metadata**, and **human-in-the-loop (HIL) flags**. Inspired by [DeepRead](https://www.deepread.tech/).

## Features

- **REST API** — `POST /v1/process` (extract) and `POST /v1/optimize` (train vs ground truth). No SDKs.
- **Multi-model consensus** — Two Tesseract passes (PSM 3 + 6) are merged; disagreements get `hil_flag` and "Consensus not reached".
- **Type-safe output** — Structured JSON with `value`, `hil_flag`, `confidence`, `consensus_reached`, and optional `reason` per field.
- **Schema-based extraction** — Optional `extraction_schema` (e.g. `vendor`, `date`, `total`) for invoices and documents.
- **Optimizer / Train** — Upload a document + ground truth (expected JSON); get accuracy per field and suggestions to improve your schema.
- **Prevent silent failures** — Low-confidence or model-disagreement extractions are flagged so they never reach your DB unreviewed.
- **PDF & images** — Supports PDF (multi-page) and common image formats.

## Quick start

### 1. Install dependencies

```bash
cd /Users/saisrinivaspedhapolla/Desktop/ocr
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Tesseract OCR** must be installed on your system:

- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`
- **Windows:** [Tesseract installer](https://github.com/UB-Mannheim/tesseract/wiki)

### 2. Run the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

To avoid reloads when files in `.venv` change, use:

```bash
uvicorn app.main:app --reload --reload-dir app --reload-dir static --port 8000
```

- **Landing page:** [http://localhost:8000/](http://localhost:8000/)
- **API docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health:** [http://localhost:8000/health](http://localhost:8000/health)

### 3. Call the API

Default API key (dev): `dr_dev_12345`. Override with env `API_KEY`.

Use a path to your document (or the included `sample.png` / `sample.pdf` — see below):

```bash
curl -X POST "http://localhost:8000/v1/process" \
  -H "X-API-Key: dr_dev_12345" \
  -F "file=@./sample.png" \
  -F 'extraction_schema={"vendor":"string","date":"string","total":"number"}'
```

Response shape:

```json
{
  "success": true,
  "raw_text": "...",
  "fields": {
    "vendor": { "value": "Acme Corp", "hil_flag": false, "confidence": 0.92 },
    "total": { "value": 1250.0, "hil_flag": true, "reason": "Confidence 0.88 (Threshold 0.90)", "confidence": 0.88 }
  },
  "pages": [{ "page": 1, "raw_text": "...", "confidence": 0.91 }],
  "warnings": [],
  "consensus_reached": true
}
```

### Optimize (train against ground truth)

```bash
curl -X POST "http://localhost:8000/v1/optimize" \
  -H "X-API-Key: dr_dev_12345" \
  -F "file=@./sample.pdf" \
  -F 'ground_truth={"vendor":"Acme Corp","total":1250.0}' \
  -F 'extraction_schema={"vendor":"string","total":"number"}'
```

Response includes `accuracy_overall`, `accuracy_per_field`, `extraction_result`, `ground_truth`, and `suggestions`.

## Configuration

- `API_KEY` — API key for `X-API-Key` header (default: `dr_dev_12345`).
- `CONFIDENCE_THRESHOLD` — Fields below this confidence get `hil_flag: true` (default: `0.90`).
- `USE_CONSENSUS` — Run two OCR models and merge (`true`, default); set to `false` for single-pass only.

## Optional: AI model extraction (better fields)

DocRead can optionally use an AI model to convert OCR text into structured JSON fields with confidence.

### Enable OpenAI-compatible provider

Set in your `.env` (or environment variables):

- `USE_AI=true`
- `AI_PROVIDER=openai`
- `AI_BASE_URL=https://api.openai.com/v1`
- `AI_MODEL=gpt-4o-mini`
- `AI_API_KEY=...`

Then call the API with `use_ai=true` (form field) and provide `extraction_schema`.

### Enable local Ollama provider

- `USE_AI=true`
- `AI_PROVIDER=ollama`
- `AI_BASE_URL=http://localhost:11434`
- `AI_MODEL=llama3.1`

### Example request (AI enabled)

```bash
curl -X POST "http://localhost:8000/v1/process" \
  -H "X-API-Key: dr_dev_12345" \
  -F "file=@./sample.png" \
  -F 'extraction_schema={"vendor":"string","date":"string","total":"number"}' \
  -F "use_ai=true"
```

### Sample files

The repo includes `sample.png` and `sample.pdf` (invoice-style text) for testing. To regenerate them:

```bash
python scripts/create_sample.py
```

## Project layout

```
ocr/
├── sample.png          # Sample image for testing (created by scripts/create_sample.py)
├── sample.pdf          # Sample PDF for testing
├── scripts/
│   └── create_sample.py
├── app/
│   ├── main.py       # FastAPI app, routes
│   ├── config.py     # Settings
│   ├── models.py     # Pydantic response models
│   ├── auth.py       # API key verification
│   └── ocr_service.py # OCR, consensus merge, schema extraction, optimizer
├── static/
│   └── index.html    # Landing page
├── requirements.txt
└── README.md
```

## License

MIT.
