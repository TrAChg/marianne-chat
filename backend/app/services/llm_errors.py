import asyncio
import math
import re

from google.genai import errors as genai_errors

_STATUS_CODE_RE = re.compile(r"\b(429|503|502|504|500|408)\b")
_RETRY_DELAY_RE = re.compile(
    r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s|retry\s+in\s+(\d+(?:\.\d+)?)\s*s",
    flags=re.IGNORECASE,
)
_TOKEN_OVERFLOW_MARKERS: tuple[str, ...] = (
    "input_token_count",
    "generatecontentinputtokens",
    "limit: 16000",
    "tokens per minute",
    "token count exceeds",
)


class LLMError(Exception):
    def __init__(self, message: str, code: str = "llm_error", retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.retryable = retryable


class LLMUnavailableError(LLMError):
    def __init__(self, message: str, code: str = "all_models_unavailable") -> None:
        super().__init__(message, code=code, retryable=False)


def _extract_status_code(exc: Exception, raw_text: str) -> int | None:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return 408
    if isinstance(exc, genai_errors.APIError) and isinstance(exc.code, int):
        return exc.code
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    match = _STATUS_CODE_RE.search(raw_text)
    return int(match.group(1)) if match else None


def _extract_retry_delay(raw_text: str) -> str:
    match = _RETRY_DELAY_RE.search(raw_text)
    if not match:
        return "quelques instants"
    seconds_str = match.group(1) or match.group(2)
    try:
        seconds = max(1, math.ceil(float(seconds_str)))
    except (TypeError, ValueError):
        return "quelques instants"
    return f"{seconds}s"


def _collect_error_text(exc: Exception) -> str:
    parts = [str(exc)]
    for attr in ("response_json", "details", "message"):
        val = getattr(exc, attr, None)
        if val:
            parts.append(str(val))
    return " ".join(parts)


def format_user_friendly_llm_error(exc: Exception | None) -> str:
    if exc is None:
        return (
            "Le service d'IA est temporairement indisponible. "
            "Veuillez réessayer dans quelques instants."
        )
    if isinstance(exc, LLMError) and exc.code == "missing_api_key":
        return exc.message

    raw_text = _collect_error_text(exc)
    lowered = raw_text.lower()
    status_code = _extract_status_code(exc, raw_text)
    is_token_overflow = any(marker in lowered for marker in _TOKEN_OVERFLOW_MARKERS)

    if is_token_overflow:
        delay = _extract_retry_delay(raw_text)
        return (
            "Limite de jetons par minute dépassée (document trop volumineux sans RAG). "
            f"Activez le mode RAG ou GraphRAG, ou réessayez dans {delay}."
        )
    if status_code == 429 or "resource_exhausted" in lowered or "quota" in lowered:
        delay = _extract_retry_delay(raw_text)
        return f"Les modèles gratuits sont momentanément saturés. Veuillez réessayer dans {delay}."
    if status_code in (408, 500, 502, 503, 504) or isinstance(
        exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError)
    ):
        return (
            "Le service d'IA est temporairement indisponible. "
            "Veuillez réessayer dans quelques instants."
        )
    return (
        "Le service d'IA a rencontré une erreur temporaire. "
        "Veuillez réessayer dans quelques instants."
    )
