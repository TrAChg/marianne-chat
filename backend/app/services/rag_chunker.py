import re
from dataclasses import dataclass

DEFAULT_CHUNK_SIZE = 1400
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_MAX_CHUNKS = 1500

_PAGE_MARKER_RE = re.compile(r"(?m)^[ \t]*\[Page\s+(\d+)\][ \t]*$")
_SPLIT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\n{2,}"), "\n\n"),
    (re.compile(r"\n(?=#{1,6}\s)"), "\n"),
    (re.compile(r"\n+"), "\n"),
    (re.compile(r"(?<=[.!?…])\s+"), " "),
    (re.compile(r"\s+"), " "),
)


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    page_number: int | None
    content: str


def _split_into_page_sections(text: str) -> list[tuple[int | None, str]]:
    matches = list(_PAGE_MARKER_RE.finditer(text))
    if not matches:
        stripped = text.strip()
        return [(None, stripped)] if stripped else []

    sections: list[tuple[int | None, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((None, preamble))

    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((page_num, body))

    return sections


def _split_oversized(
    text: str,
    max_len: int,
    depth: int = 0,
    leading_sep: str = "",
) -> list[tuple[str, str]]:
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_len:
        return [(leading_sep, stripped)]
    if depth >= len(_SPLIT_RULES):
        return [
            (leading_sep if idx == 0 else "", stripped[i : i + max_len])
            for idx, i in enumerate(range(0, len(stripped), max_len))
        ]

    pattern, join_sep = _SPLIT_RULES[depth]
    parts = [p.strip() for p in pattern.split(stripped) if p.strip()]
    if len(parts) <= 1:
        return _split_oversized(stripped, max_len, depth + 1, leading_sep)

    units: list[tuple[str, str]] = []
    for idx, part in enumerate(parts):
        part_sep = leading_sep if idx == 0 else join_sep
        if len(part) <= max_len:
            units.append((part_sep, part))
        else:
            units.extend(_split_oversized(part, max_len, depth + 1, part_sep))
    return units


def _extract_overlap_tail(text: str, max_overlap: int) -> str:
    if max_overlap <= 0 or not text:
        return ""
    if len(text) <= max_overlap:
        return text.strip()
    tail = text[-max_overlap:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) - 1:
        return tail[space_idx + 1 :].strip()
    return tail.strip()


def _pack_units(
    units: list[tuple[str, str]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    effective_overlap = min(chunk_overlap, max(0, chunk_size // 3))
    chunks: list[str] = []
    current = ""

    for sep, unit in units:
        if not current:
            current = unit
            continue

        candidate = f"{current}{sep}{unit}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        chunks.append(current)
        room = chunk_size - len(unit) - len(sep)
        overlap_budget = min(effective_overlap, room)
        tail = _extract_overlap_tail(current, overlap_budget)
        current = f"{tail}{sep}{unit}" if tail else unit

    if current:
        chunks.append(current)
    return chunks


def chunk_document_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> list[TextChunk]:
    if not text or not text.strip() or max_chunks <= 0:
        return []

    safe_size = max(100, chunk_size)
    safe_overlap = max(0, min(chunk_overlap, safe_size // 3))
    sections = _split_into_page_sections(text)

    result: list[TextChunk] = []
    for page_number, section_text in sections:
        if len(result) >= max_chunks:
            break
        units = _split_oversized(section_text, safe_size)
        for chunk_text in _pack_units(units, safe_size, safe_overlap):
            if len(result) >= max_chunks:
                break
            result.append(
                TextChunk(
                    chunk_index=len(result),
                    page_number=page_number,
                    content=chunk_text,
                )
            )
    return result
