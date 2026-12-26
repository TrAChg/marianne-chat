import re

from app.services.rag_context import normalize_search_text

_STRONG_GLOBAL_PHRASES: tuple[str, ...] = (
    "table of contents",
    "table des matieres",
    "main sections",
    "main topics",
    "main chapters",
    "big picture",
    "whole book",
    "all chapters",
    "every chapter",
    "muc luc",
    "muc chinh",
    "cac chuong",
    "noi dung chinh",
    "buc tranh",
    "toan bo sach",
    "grandes parties",
    "chapitres principaux",
    "vue d ensemble",
    "tous les chapitres",
    "plan du livre",
    "plan du document",
    "sommaire",
)

_GLOBAL_VERBS: tuple[str, ...] = (
    "summarize",
    "summarise",
    "summary",
    "overview",
    "outline",
    "tom tat",
    "tong quan",
    "cau truc",
    "khai quat",
    "resume",
    "resumer",
    "synthese",
)

_BOOK_SCOPE_MARKERS: tuple[str, ...] = (
    "this book",
    "the book",
    "this document",
    "the document",
    "entire",
    "quyen sach",
    "cuon sach",
    "sach nay",
    "tai lieu nay",
    "duoi cac muc",
    "ce livre",
    "ce document",
    "ouvrage",
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_intent_text(query: str) -> str:
    folded = normalize_search_text(query).replace("đ", "d")
    return " ".join(_WORD_RE.findall(folded))


def is_global_overview_query(query: str) -> bool:
    normalized = _normalize_intent_text(query)
    if not normalized:
        return False

    padded = f" {normalized} "
    if any(f" {phrase} " in padded for phrase in _STRONG_GLOBAL_PHRASES):
        return True

    has_global_verb = any(f" {verb} " in padded for verb in _GLOBAL_VERBS)
    if not has_global_verb:
        return False

    if any(f" {marker} " in padded for marker in _BOOK_SCOPE_MARKERS):
        return True

    tokens = normalized.split()
    return len(tokens) <= 3
