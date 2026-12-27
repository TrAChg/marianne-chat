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

_SCOPED_STRUCTURAL_TERMS: tuple[str, ...] = (
    "architecture",
    "structure",
    "organization",
    "organisation",
    "global",
    "gobal",
)

_CHITCHAT_TOKENS: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "okie",
        "yes",
        "no",
        "yep",
        "nope",
        "sure",
        "alright",
        "oui",
        "non",
        "d",
        "accord",
        "vang",
        "da",
        "hi",
        "hello",
        "hey",
        "bonjour",
        "salut",
        "bonsoir",
        "coucou",
        "xin",
        "chao",
        "thanks",
        "thank",
        "you",
        "merci",
        "beaucoup",
        "cam",
        "on",
        "got",
        "it",
        "understood",
        "compris",
        "hieu",
        "roi",
        "ro",
        "ca",
        "va",
        "de",
        "rien",
        "khong",
        "co",
        "gi",
        "au",
        "revoir",
        "bye",
        "goodbye",
        "please",
        "pls",
        "stp",
        "svp",
        "ban",
        "oi",
        "nha",
        "nhe",
        "nhieu",
        "a",
    }
)

_UI_EXPORT_VERBS: frozenset[str] = frozenset(
    {
        "export",
        "exporter",
        "xuat",
        "download",
        "telecharger",
        "print",
        "imprimer",
        "save",
        "sauvegarder",
    }
)

_UI_EXPORT_TARGETS: frozenset[str] = frozenset(
    {
        "pdf",
        "markdown",
        "md",
        "chat",
        "conversation",
    }
)

_UI_META_FILLERS: frozenset[str] = frozenset(
    {
        "can",
        "could",
        "you",
        "do",
        "does",
        "i",
        "we",
        "how",
        "to",
        "as",
        "in",
        "en",
        "the",
        "this",
        "a",
        "an",
        "file",
        "fichier",
        "ban",
        "co",
        "khong",
        "duoc",
        "peux",
        "tu",
        "pouvez",
        "vous",
        "comment",
        "please",
        "pls",
        "stp",
        "svp",
        "un",
        "une",
        "le",
        "la",
        "ce",
        "cette",
    }
)

_BARE_QUERY_FILLERS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "it",
        "this",
        "all",
        "please",
        "pls",
        "me",
        "us",
        "give",
        "provide",
        "write",
        "make",
        "create",
        "can",
        "you",
        "could",
        "un",
        "une",
        "le",
        "la",
        "les",
        "ce",
        "ca",
        "tout",
        "moi",
        "nous",
        "stp",
        "svp",
        "merci",
        "fais",
        "faire",
        "donne",
        "donner",
        "peux",
        "tu",
        "vous",
        "hay",
        "giup",
        "toi",
        "minh",
        "cho",
        "di",
        "nhe",
        "nao",
        "nay",
        "lai",
        "ho",
    }
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_ROMAN_NUMERAL = r"(?:x{1,3}(?:ix|iv|v?i{0,3})|ix|iv|vi{0,3}|i{1,3})"
_LOCAL_SCOPE_RE = re.compile(
    r"\b(?:chapter|chapitre|chap|ch|chuong|part|partie|phan|section|subsection|muc|"
    rf"appendix|annexe)\s+(?:(?:no|n|so)\s+)?(?:\d+|{_ROMAN_NUMERAL})\b"
    r"|\b(?:chapters|chapitres|parts|parties|sections|subsections|pages?|trang|p)\s+\d+\b"
    r"|\b(?:this|ce|cet|cette)\s+"
    r"(?:chapter|chapitre|part|partie|section|subsection|page|appendix|annexe)\b"
    r"|\b(?:chuong|phan|muc|trang)\s+nay\b"
)


def _normalize_intent_text(query: str) -> str:
    folded = normalize_search_text(query).replace("đ", "d")
    return " ".join(_WORD_RE.findall(folded))


def _is_bare_global_verb_query(normalized: str, matched_verbs: list[str]) -> bool:
    padded = f" {normalized} "
    for verb in matched_verbs:
        needle = f" {verb} "
        while needle in padded:
            padded = padded.replace(needle, " ")
    return all(tok in _BARE_QUERY_FILLERS for tok in padded.split())


def is_global_overview_query(query: str) -> bool:
    normalized = _normalize_intent_text(query)
    if not normalized or _LOCAL_SCOPE_RE.search(normalized):
        return False

    padded = f" {normalized} "
    if any(f" {phrase} " in padded for phrase in _STRONG_GLOBAL_PHRASES):
        return True

    has_book_scope = any(f" {marker} " in padded for marker in _BOOK_SCOPE_MARKERS)
    if has_book_scope and any(f" {term} " in padded for term in _SCOPED_STRUCTURAL_TERMS):
        return True

    matched_verbs = [verb for verb in _GLOBAL_VERBS if f" {verb} " in padded]
    if not matched_verbs:
        return False

    if has_book_scope:
        return True

    return _is_bare_global_verb_query(normalized, matched_verbs)


def is_chitchat_or_meta_query(query: str) -> bool:
    normalized = _normalize_intent_text(query)
    if not normalized:
        return False

    tokens = normalized.split()
    if len(tokens) <= 6 and all(tok in _CHITCHAT_TOKENS for tok in tokens):
        return True

    if len(tokens) <= 12:
        token_set = set(tokens)
        has_verb = bool(token_set & _UI_EXPORT_VERBS)
        has_target = bool(token_set & _UI_EXPORT_TARGETS)
        allowed = _UI_EXPORT_VERBS | _UI_EXPORT_TARGETS | _UI_META_FILLERS
        if has_verb and has_target and all(tok in allowed for tok in tokens):
            return True

    return False
