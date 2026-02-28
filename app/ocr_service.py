import io
import re
import json
from typing import Optional, Any

import pytesseract
from PIL import Image, ImageEnhance, ImageOps

from app.config import settings
from app.models import ExtractionField, ProcessResponse, OptimizeResponse, SuggestFieldsResponse, SuggestedField
from app.ai_extractor import extract_fields_ai


def _preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Improve image for Tesseract: grayscale, contrast, optional scale. Helps accuracy on certificates/scans."""
    if img.mode != "L":
        img = ImageOps.grayscale(img)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.2)
    w, h = img.size
    if w < 1200 or h < 1200:
        scale = max(1200 / w, 1200 / h, 1.5)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def _image_from_bytes(data: bytes, filename: str) -> list[Image.Image]:
    """Convert upload to one or more PIL Images (e.g. PDF → multiple pages)."""
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=data, filetype="pdf")
            images = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                img = pix.pil_image()
                images.append(img)
            doc.close()
            return images
        except Exception:
            pass
        try:
            from pdf2image import convert_from_bytes
            return convert_from_bytes(data, dpi=200)
        except Exception:
            pass
    # Single image
    img = Image.open(io.BytesIO(data))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return [img]


def _run_ocr_psm(images: list[Image.Image], psm: int = 3) -> tuple[str, list[dict]]:
    """Run Tesseract OCR with given PSM. Returns full text and per-page data."""
    full_text_parts = []
    pages = []
    config = f"--psm {psm}"
    for i, img in enumerate(images):
        img_work = _preprocess_for_ocr(img)
        data = pytesseract.image_to_data(img_work, config=config, output_type=pytesseract.Output.DICT)
        page_text = pytesseract.image_to_string(img_work, config=config)
        full_text_parts.append(page_text)
        confs = [int(c) for c in data["conf"] if c != "-1"]
        avg_conf = sum(confs) / len(confs) / 100.0 if confs else 0.0
        pages.append({
            "page": i + 1,
            "raw_text": page_text,
            "confidence": round(avg_conf, 4),
        })
    return "\n\n".join(full_text_parts), pages


def _run_ocr(images: list[Image.Image]) -> tuple[str, list[dict]]:
    """Run Tesseract OCR (default PSM 3)."""
    return _run_ocr_psm(images, psm=3)


def _slug(s: str) -> str:
    """Turn a label into a field name: lowercase, spaces to underscores, alphanumeric + underscore."""
    s = re.sub(r"[^\w\s]", "", s.lower())
    s = re.sub(r"\s+", "_", s.strip())
    return s or "field"


def _guess_type(value: str) -> str:
    """Guess string vs number from value."""
    v = value.strip()
    if not v:
        return "string"
    if re.match(r"^[\d,.\s\$€£%+-]+$", v) and re.search(r"\d", v):
        return "number"
    return "string"


def _suggest_fields_from_text(raw_text: str) -> list[SuggestedField]:
    """
    Suggest extraction fields from any document by detecting structure in the text.
    No fixed document type: works for invoices, forms, certificates, letters, receipts, etc.
    Looks for Label: value, Label / value, Label - value, and similar patterns.
    """
    seen: set[str] = set()
    out: list[SuggestedField] = []

    # Generic patterns: "Label" followed by separator and "value" (any document structure)
    patterns = [
        re.compile(r"([A-Za-z][A-Za-z0-9\s\-&.,\'()]+?)\s*[\/:]\s*([^\n]+)", re.MULTILINE),
        re.compile(r"([A-Za-z][A-Za-z0-9\s\-&.,\'()]+?)\s*[-–—]\s*([^\n]+)", re.MULTILINE),
        re.compile(r"([A-Za-z][A-Za-z0-9\s\-&.,\'()]+?)\s{2,}([^\n]+)", re.MULTILINE),
        re.compile(r"^([A-Za-z][A-Za-z0-9\s\-&.,\'()]+?)\s*:\s*([^\n]+)", re.MULTILINE),
        re.compile(r"([A-Za-z][A-Za-z0-9\s\-&.,\'()]+?)\s*#\s*([^\n]+)", re.MULTILINE),
    ]
    for pattern in patterns:
        for m in pattern.finditer(raw_text):
            label = m.group(1).strip()
            value = (m.group(2).strip() if m.lastindex >= 2 else "")[:100]
            name = _slug(label)
            if len(name) < 2 or len(name) > 50:
                continue
            if name in seen:
                continue
            seen.add(name)
            ftype = _guess_type(value)
            out.append(SuggestedField(name=name, type=ftype))

    # Also: short lines that look like section/field headers (e.g. "Customer Name" on its own line)
    for line in raw_text.splitlines():
        line = line.strip()
        if 3 <= len(line) <= 50 and re.match(r"^[A-Za-z][A-Za-z0-9\s\-&.,\'()]+$", line):
            name = _slug(line)
            if name and name not in seen and not name.startswith("http"):
                seen.add(name)
                out.append(SuggestedField(name=name, type="string"))

    return out[:40]  # cap so UI stays usable


def suggest_fields_from_document(file_content: bytes, filename: str) -> SuggestFieldsResponse:
    """Run OCR on document and suggest extraction fields from structure/labels. Accepts PDF, image (any type)."""
    try:
        images = _image_from_bytes(file_content, filename)
    except Exception as e:
        return SuggestFieldsResponse(
            success=False,
            warnings=[f"Failed to load document: {e}"],
        )
    try:
        raw_text, _ = _run_ocr(images)
    except Exception as e:
        err = str(e).strip()
        if "tesseract" in err.lower():
            return SuggestFieldsResponse(
                success=False,
                warnings=["Tesseract OCR not installed or not on PATH. Install: brew install tesseract"],
            )
        return SuggestFieldsResponse(success=False, warnings=[f"OCR failed: {err}"])
    suggested = _suggest_fields_from_text(raw_text)
    preview = raw_text[:3000] + ("..." if len(raw_text) > 3000 else "")
    return SuggestFieldsResponse(
        success=True,
        raw_text_preview=preview,
        suggested_fields=suggested,
        warnings=[],
    )


def _extract_with_schema(raw_text: str, schema: Optional[dict]) -> tuple[dict[str, ExtractionField], list[str]]:
    """
    Extract structured fields from raw text using optional schema.
    Schema format: { "field_name": "string" | "number" | { "type": "...", "pattern": "..." } }
    We use simple heuristics and regex; confidence is simulated from pattern match strength.
    """
    fields: dict[str, ExtractionField] = {}
    warnings: list[str] = []

    if not schema or not isinstance(schema, dict):
        # No schema: return a single "text" field with full raw text and overall confidence
        lines = [s.strip() for s in raw_text.splitlines() if s.strip()]
        avg_len = sum(len(l) for l in lines) / len(lines) if lines else 0
        # Heuristic: more content and longer lines = higher confidence
        conf = min(0.99, 0.7 + 0.002 * avg_len) if lines else 0.5
        hil = conf < settings.confidence_threshold
        fields["text"] = ExtractionField(
            value=raw_text.strip(),
            hil_flag=hil,
            reason=f"Confidence {conf:.2f} (Threshold {settings.confidence_threshold})" if hil else None,
            confidence=round(conf, 2),
        )
        return fields, warnings

    # Common invoice/document patterns
    patterns = {
        "vendor": re.compile(r"(?:vendor|from|seller|company)\s*[:\#]\s*([A-Za-z0-9\s\.\&\,]+)", re.I),
        "date": re.compile(r"(?:date|invoice\s*date)\s*[:\#]\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})", re.I),
        "total": re.compile(r"(?:total|amount|sum)\s*[:\#]\s*[\$]?\s*([\d,]+\.?\d*)", re.I),
        "invoice_number": re.compile(r"(?:invoice\s*#?|number|id)\s*[:\#]\s*([A-Za-z0-9\-]+)", re.I),
        "amount": re.compile(r"[\$]?\s*([\d,]+\.\d{2})\s*(?:USD|usd)?", re.I),
    }

    for key, spec in schema.items():
        if isinstance(spec, str):
            type_hint = spec
            pattern = patterns.get(key.lower())
        elif isinstance(spec, dict):
            type_hint = spec.get("type", "string")
            pat_str = spec.get("pattern")
            pattern = re.compile(pat_str, re.I) if pat_str else patterns.get(key.lower())
        else:
            continue

        value: Any = None
        confidence = 0.0
        if pattern:
            m = pattern.search(raw_text)
            if m:
                raw_val = m.group(1).strip()
                if type_hint == "number":
                    try:
                        value = float(re.sub(r"[^\d.]", "", raw_val))
                    except ValueError:
                        value = raw_val
                else:
                    value = raw_val
                confidence = 0.85 + (0.1 * (len(raw_val) / max(len(raw_val), 1)))

        if value is None:
            # Fallback: try generic number for total/amount
            if "total" in key.lower() or "amount" in key.lower():
                nums = re.findall(r"[\$]?\s*([\d,]+\.\d{2})", raw_text)
                value = float(nums[-1].replace(",", "")) if nums else None
                confidence = 0.75 if value is not None else 0.0
            else:
                value = ""
                confidence = 0.5

        confidence = min(0.99, round(confidence, 2))
        hil = confidence < settings.confidence_threshold
        fields[key] = ExtractionField(
            value=value,
            hil_flag=hil,
            reason=f"Confidence {confidence:.2f} (Threshold {settings.confidence_threshold})" if hil else None,
            confidence=confidence,
        )

    return fields, warnings


def _normalize_value(v: Any) -> str:
    """Normalize for consensus comparison."""
    if v is None:
        return ""
    if isinstance(v, float):
        return str(round(v, 2))
    return str(v).strip().lower()


def _merge_consensus(
    fields1: dict[str, ExtractionField],
    fields2: dict[str, ExtractionField],
) -> tuple[dict[str, ExtractionField], bool]:
    """Merge two extraction results. Consensus = same value; else HIL and take higher confidence."""
    merged: dict[str, ExtractionField] = {}
    all_agreed = True
    for key in set(fields1) | set(fields2):
        f1 = fields1.get(key)
        f2 = fields2.get(key)
        if f1 is None:
            merged[key] = f2
            all_agreed = False
            continue
        if f2 is None:
            merged[key] = f1
            all_agreed = False
            continue
        v1 = _normalize_value(f1.value)
        v2 = _normalize_value(f2.value)
        if v1 == v2:
            # Consensus: use f1 and boost confidence slightly
            conf = min(0.99, (f1.confidence or 0) * 1.05)
            merged[key] = ExtractionField(
                value=f1.value,
                hil_flag=conf < settings.confidence_threshold,
                reason=f1.reason,
                confidence=round(conf, 2),
            )
        else:
            # Disagreement: flag for human review, use higher-confidence value
            all_agreed = False
            c1 = f1.confidence or 0
            c2 = f2.confidence or 0
            better = f1 if c1 >= c2 else f2
            merged[key] = ExtractionField(
                value=better.value,
                hil_flag=True,
                reason="Consensus not reached (multi-model disagreement)",
                confidence=better.confidence,
            )
    return merged, all_agreed


def process_document(
    file_content: bytes,
    filename: str,
    schema: Optional[dict] = None,
    use_consensus: Optional[bool] = None,
    use_ai: Optional[bool] = None,
) -> ProcessResponse:
    """Main pipeline: document → [optional multi-model OCR] → structured data with confidence and HIL flags."""
    if use_consensus is None:
        use_consensus = getattr(settings, "use_consensus", True)
    if use_ai is None:
        use_ai = getattr(settings, "use_ai", False)
    try:
        images = _image_from_bytes(file_content, filename)
    except Exception as e:
        return ProcessResponse(
            success=False,
            warnings=[f"Failed to load document: {e}"],
        )

    try:
        if use_consensus:
            raw1, pages1 = _run_ocr_psm(images, psm=3)
            raw2, pages2 = _run_ocr_psm(images, psm=6)
            pages = pages1
            if len(pages) == len(pages2):
                for i, p in enumerate(pages):
                    p["confidence"] = round((p["confidence"] + pages2[i]["confidence"]) / 2, 4)
            raw_text = raw1 if len(raw1) >= len(raw2) else raw2
            fields1, w1 = _extract_with_schema(raw1, schema)
            fields2, w2 = _extract_with_schema(raw2, schema)
            fields, consensus_reached = _merge_consensus(fields1, fields2)
            warnings = list(dict.fromkeys(w1 + w2))

            # Optional AI structured extraction (overrides regex extraction when available)
            if use_ai and isinstance(schema, dict) and schema:
                ai_fields, ai_warnings = extract_fields_ai(raw_text, schema)
                warnings = list(dict.fromkeys(warnings + ai_warnings))
                for k, v in ai_fields.items():
                    if v.value is not None and v.value != "":
                        fields[k] = v
            return ProcessResponse(
                success=True,
                raw_text=raw_text[:5000] + ("..." if len(raw_text) > 5000 else ""),
                fields=fields,
                pages=pages,
                warnings=warnings,
                consensus_reached=consensus_reached,
            )
        raw_text, pages = _run_ocr(images)
        fields, warnings = _extract_with_schema(raw_text, schema)
        if use_ai and isinstance(schema, dict) and schema:
            ai_fields, ai_warnings = extract_fields_ai(raw_text, schema)
            warnings = list(dict.fromkeys(warnings + ai_warnings))
            for k, v in ai_fields.items():
                if v.value is not None and v.value != "":
                    fields[k] = v
        return ProcessResponse(
            success=True,
            raw_text=raw_text[:5000] + ("..." if len(raw_text) > 5000 else ""),
            fields=fields,
            pages=pages,
            warnings=warnings,
            consensus_reached=None,
        )
    except Exception as e:
        err = str(e).strip()
        if "tesseract" in err.lower() or "TesseractNotFoundError" in type(e).__name__:
            return ProcessResponse(
                success=False,
                warnings=[
                    "Tesseract OCR is not installed or not on PATH. "
                    "Install it: macOS: brew install tesseract | Linux: apt install tesseract-ocr",
                ],
            )
        return ProcessResponse(success=False, warnings=[f"OCR failed: {err}"])


def _field_accuracy(extracted: Any, expected: Any) -> float:
    """Per-field match: 1.0 if match, 0.0 if not. Normalize numbers and strings."""
    if expected is None and extracted is None:
        return 1.0
    if expected is None or extracted is None:
        return 0.0
    if isinstance(expected, (int, float)) and isinstance(extracted, (int, float)):
        return 1.0 if abs(float(expected) - float(extracted)) < 0.01 else 0.0
    return 1.0 if _normalize_value(extracted) == _normalize_value(expected) else 0.0


def optimize_document(
    file_content: bytes,
    filename: str,
    ground_truth: dict[str, Any],
    extraction_schema: Optional[dict] = None,
    use_ai: bool = False,
) -> OptimizeResponse:
    """
    Train/optimize: run extraction and compare to ground truth.
    Returns accuracy per field and overall, plus suggestions to improve schema.
    """
    result = process_document(file_content, filename, schema=extraction_schema or ground_truth, use_ai=use_ai)
    if not result.success:
        return OptimizeResponse(
            success=False,
            warnings=result.warnings,
        )
    extracted = {k: f.value for k, f in result.fields.items()}
    accuracy_per_field: dict[str, float] = {}
    for key, expected in ground_truth.items():
        ext = extracted.get(key)
        accuracy_per_field[key] = _field_accuracy(ext, expected)
    n = len(ground_truth) or 1
    accuracy_overall = sum(accuracy_per_field.values()) / n
    suggestions: list[str] = []
    for key, acc in accuracy_per_field.items():
        if acc < 1.0:
            suggestions.append(
                f"Field '{key}': extracted {extracted.get(key)} vs ground_truth {ground_truth.get(key)}. "
                "Consider adding a custom pattern for this field."
            )
    if accuracy_overall < 0.95 and extraction_schema:
        suggestions.append("Try refining extraction_schema with type and pattern for low-accuracy fields.")
    return OptimizeResponse(
        success=True,
        accuracy_overall=round(accuracy_overall, 4),
        accuracy_per_field=accuracy_per_field,
        extraction_result=extracted,
        ground_truth=ground_truth,
        suggestions=suggestions,
        warnings=result.warnings,
    )
