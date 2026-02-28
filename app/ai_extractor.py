import json
import re
from typing import Any, Optional

import httpx

from app.config import settings
from app.models import ExtractionField


def _coerce_type(value: Any, type_hint: str) -> Any:
    if value is None:
        return None
    if type_hint == "number":
        if isinstance(value, (int, float)):
            return float(value)
        try:
            return float(re.sub(r"[^\d.\-]", "", str(value)))
        except Exception:
            return value
    return str(value)


def _extract_json_object(text: str) -> Optional[dict]:
    """
    Best-effort JSON extraction from a model response.
    Supports either a raw JSON object, or fenced ```json blocks.
    """
    if not text:
        return None
    text = text.strip()
    # Fenced blocks
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        try:
            return json.loads(candidate)
        except Exception:
            pass
    # Direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Find first {...} blob
    m2 = re.search(r"(\{[\s\S]*\})", text)
    if m2:
        try:
            return json.loads(m2.group(1))
        except Exception:
            return None
    return None


def extract_fields_ai(
    raw_text: str,
    extraction_schema: dict[str, Any],
) -> tuple[dict[str, ExtractionField], list[str]]:
    """
    AI post-processor: convert noisy OCR text into structured fields with confidence.

    Providers:
    - OpenAI-compatible: AI_PROVIDER=openai, AI_BASE_URL, AI_API_KEY, AI_MODEL
    - Ollama (local): AI_PROVIDER=ollama, AI_BASE_URL (default http://localhost:11434)
    """
    warnings: list[str] = []
    provider = getattr(settings, "ai_provider", "none")
    if provider == "none":
        return {}, ["AI provider disabled (AI_PROVIDER=none)"]

    # Limit context to keep requests small and fast
    text_for_model = raw_text.strip()
    if len(text_for_model) > 20000:
        text_for_model = text_for_model[:20000]
        warnings.append("raw_text truncated for AI extraction (20k chars)")

    system = (
        "You are an information extraction engine. "
        "Given OCR text and a requested schema, return ONLY JSON."
    )
    user = {
        "schema": extraction_schema,
        "instructions": (
            "Extract the fields from the OCR text.\n"
            "Return JSON in this exact shape:\n"
            "{\n"
            "  \"fields\": {\n"
            "    \"<field>\": {\"value\": <typed>, \"confidence\": <0..1>, \"reason\": <string optional>}\n"
            "  }\n"
            "}\n"
            "Rules:\n"
            "- Include every field in the schema.\n"
            "- Confidence is your estimated probability the value is correct.\n"
            "- If not found, set value to null and confidence to 0.\n"
            "- No extra keys outside 'fields'.\n"
        ),
        "ocr_text": text_for_model,
    }

    base_url = getattr(settings, "ai_base_url", "").rstrip("/")
    model = getattr(settings, "ai_model", "")
    api_key = getattr(settings, "ai_api_key", None)

    content_text: Optional[str] = None
    timeout = httpx.Timeout(60.0, connect=10.0)
    with httpx.Client(timeout=timeout) as client:
        if provider == "openai":
            if not base_url:
                base_url = "https://api.openai.com/v1"
            if not model:
                model = "gpt-4o-mini"
            if not api_key:
                return {}, ["AI_API_KEY is not set (cannot use OpenAI provider)"]

            url = f"{base_url}/chat/completions"
            payload = {
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(user)},
                ],
                "response_format": {"type": "json_object"},
            }
            headers = {"Authorization": f"Bearer {api_key}"}
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                return {}, [f"AI extraction failed: {resp.status_code} {resp.text[:200]}"]
            data = resp.json()
            content_text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content"))

        elif provider == "ollama":
            if not base_url:
                base_url = "http://localhost:11434"
            if not model:
                model = "llama3.1"
            url = f"{base_url}/api/chat"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(user)},
                ],
                "stream": False,
                "options": {"temperature": 0},
            }
            resp = client.post(url, json=payload)
            if resp.status_code >= 400:
                return {}, [f"AI extraction failed: {resp.status_code} {resp.text[:200]}"]
            data = resp.json()
            content_text = ((data.get("message") or {}).get("content"))
        else:
            return {}, [f"Unknown AI_PROVIDER: {provider}"]

    obj = _extract_json_object(content_text or "")
    if not obj or "fields" not in obj or not isinstance(obj["fields"], dict):
        return {}, ["AI extraction returned invalid JSON"]

    out: dict[str, ExtractionField] = {}
    for key, spec in extraction_schema.items():
        type_hint = spec if isinstance(spec, str) else (spec.get("type", "string") if isinstance(spec, dict) else "string")
        field_obj = obj["fields"].get(key, {}) if isinstance(obj["fields"], dict) else {}
        value = field_obj.get("value") if isinstance(field_obj, dict) else None
        confidence = field_obj.get("confidence") if isinstance(field_obj, dict) else None
        reason = field_obj.get("reason") if isinstance(field_obj, dict) else None

        try:
            if confidence is None:
                confidence_f = None
            else:
                confidence_f = float(confidence)
                if confidence_f < 0:
                    confidence_f = 0.0
                if confidence_f > 1:
                    confidence_f = 1.0
        except Exception:
            confidence_f = None

        typed_value = _coerce_type(value, type_hint)
        hil = (confidence_f is None) or (confidence_f < settings.confidence_threshold)
        out[key] = ExtractionField(
            value=typed_value,
            confidence=round(confidence_f, 4) if confidence_f is not None else None,
            hil_flag=hil,
            reason=reason if hil else None,
        )

    return out, warnings

