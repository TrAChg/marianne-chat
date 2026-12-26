import re

from app.services.rag_context import normalize_search_text

_DOTTED_LEADER_RE = re.compile(r"\.{3,}|(?:\.\s+){2,}\.")
_TOC_NUMBERED_LINE_RE = re.compile(
    r"^\s*(?:(?:chapitre|chapter)\s+)?\d+(?:\.\d+)*\.?\s+\S.+\s+\d{1,4}\s*$",
    flags=re.IGNORECASE,
)
_TOC_TRAILING_PAGE_RE = re.compile(r"(?:\s{2,}|\.{2,}|\t)\d{1,4}\s*$")
_TOC_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:table\s+des\s+matieres|sommaire|table\s+of\s+contents|contents)\s*(?:\n|$)"
)


def is_toc_like_chunk(content: str) -> bool:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(lines) < 3:
        return False

    dotted_lines = 0
    toc_entry_lines = 0
    for line in lines:
        has_dots = bool(_DOTTED_LEADER_RE.search(line))
        if has_dots:
            dotted_lines += 1
            toc_entry_lines += 1
            continue
        if len(line) <= 120 and (
            _TOC_NUMBERED_LINE_RE.match(line) or _TOC_TRAILING_PAGE_RE.search(line)
        ):
            toc_entry_lines += 1

    total = len(lines)
    if dotted_lines >= 3 and (dotted_lines / total) >= 0.25:
        return True
    if toc_entry_lines >= 4 and (toc_entry_lines / total) >= 0.4:
        return True

    normalized_head = normalize_search_text("\n".join(lines[:6]))
    return bool(_TOC_HEADER_RE.search(normalized_head)) and toc_entry_lines >= 3
