import re
import unicodedata
from dataclasses import dataclass

from app.services.rag_context import STOPWORDS

MAX_ENTITY_WORDS = 6
_COMBINING_RE = re.compile(r"[\u0300-\u036f]")
TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

_UPPER = r"A-ZÀ-ÖØ-ÞŒŸ"
_LOWER = r"a-zß-öø-ÿœ"
_ALNUM = rf"{_UPPER}{_LOWER}0-9"

_ACRONYM_RE = re.compile(rf"\b[{_UPPER}][{_UPPER}0-9]{{1,7}}\b")
_MIXED_CASE_RE = re.compile(
    rf"\b(?:[{_LOWER}]+[{_UPPER}]|[{_UPPER}][{_LOWER}0-9]+[{_UPPER}])[{_ALNUM}]*\b"
)
_HYPHEN_RE = re.compile(rf"\b[{_UPPER}][{_ALNUM}]*(?:-[{_ALNUM}]+)+\b")
_TITLE_WORD = rf"[{_UPPER}][{_ALNUM}]*[{_LOWER}][{_ALNUM}]*(?:-[{_ALNUM}]+)*"
_TITLE_PHRASE_RE = re.compile(rf"\b{_TITLE_WORD}(?:[ \t]+{_TITLE_WORD}){{1,4}}\b")
_HEADING_RE = re.compile(
    r"(?:^|\n\n|\n(?=#{1,6}\s))[ \t]*(?:#{1,6}[ \t]+|\d+(?:\.\d+)*\.?[ \t]+)?"
    rf"([{_UPPER}][^\n.!?:;,()]{{2,70}})[ \t]*(?=\n|$)"
)
_ROMAN_RE = re.compile(r"^(?=.)X{0,3}(?:IX|IV|V?I{0,3})$")

_GENERIC_TERMS: frozenset[str] = frozenset(
    {
        "introduction", "conclusion", "chapitre", "chapter", "section", "figure", "tableau",
        "table", "page", "annexe", "appendix", "references", "reference", "bibliographie",
        "summary", "resume", "abstract", "contents", "sommaire", "exercice", "exercise",
        "exemple", "example", "definition", "theoreme", "theorem", "remarque", "remark",
        "note", "partie", "part", "preface", "glossaire", "index", "pdf", "isbn", "issn",
        "doi", "http", "https", "url", "www", "fig", "cours", "course", "lecture", "slide",
        "generale", "general", "overview", "notes", "pages", "copyright", "tome",
    }
)  # fmt: skip
_METHOD_HINTS: frozenset[str] = frozenset(
    {
        "algorithm", "algorithme", "method", "methode", "analysis", "analyse", "decomposition",
        "regression", "logging", "partitioning", "partition", "minimisation", "optimisation",
        "optimization", "estimation", "classification", "clustering", "indexing", "transform",
        "transformation", "learning", "apprentissage", "model", "modele", "mixture",
    }
)  # fmt: skip
_ACRONYM_STOPWORDS: frozenset[str] = frozenset(
    {
        "by", "as", "not", "on", "if", "at", "up", "no", "so", "out", "off", "all", "any", "but",
        "new", "old", "one", "two", "see", "use", "may", "now", "yet", "own", "per", "via", "also",
        "both", "each", "else", "even", "ever", "just", "less", "many", "more", "most", "much",
        "must", "none", "only", "over", "same", "such", "than", "then", "very", "well", "used",
        "using", "true", "false", "null", "deux", "trois", "autre", "autres", "soit", "entre",
        "sous", "avant", "apres", "selon", "comme", "ainsi", "aussi", "toute", "toutes", "moins",
        "select", "where", "order", "group", "values", "set", "case", "when", "limit", "offset",
        "having", "union", "join", "left", "right", "inner", "outer", "cross", "insert", "update",
        "delete", "create", "alter", "drop", "begin", "commit", "end", "default", "check",
        "unique", "primary", "foreign", "key",
        "rm", "rn", "rd", "rk", "rp", "rq",
        "spam", "eggs", "foo", "bar", "baz", "qux", "abc", "xyz",
    }
)  # fmt: skip
_EDITORIAL_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("see",),
    ("voir",),
    ("for", "more"),
    ("more", "details"),
    ("next", "chapter"),
    ("previous", "chapter"),
    ("test", "your"),
    ("chapter", "summary"),
    ("plus", "de", "details"),
)


@dataclass(frozen=True)
class Candidate:
    name: str
    canonical: str
    shape: str


def fold(text: str) -> str:
    return _COMBINING_RE.sub("", unicodedata.normalize("NFKD", text.lower()))


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(fold(text))


def _is_noise_token(token: str) -> bool:
    return token in STOPWORDS or token in _GENERIC_TERMS


def _trim_noise_edges(tokens: list[str]) -> list[str]:
    start, end = 0, len(tokens)
    while start < end and _is_noise_token(tokens[start]):
        start += 1
    while end > start and _is_noise_token(tokens[end - 1]):
        end -= 1
    return tokens[start:end]


def _is_valid_acronym(raw: str) -> bool:
    folded = fold(raw)
    if (
        raw.isdigit()
        or folded in _GENERIC_TERMS
        or folded in STOPWORDS
        or folded in _ACRONYM_STOPWORDS
    ):
        return False
    return not _ROMAN_RE.match(raw)


def _has_editorial_prefix(tokens: list[str]) -> bool:
    for prefix in _EDITORIAL_PREFIXES:
        size = len(prefix)
        if len(tokens) >= size and tuple(tokens[:size]) == prefix:
            return True
    return False


def _make_candidate(raw: str, shape: str) -> Candidate | None:
    tokens = tokenize(raw)
    if shape in {"phrase", "heading"}:
        if _has_editorial_prefix(tokens):
            return None
        tokens = _trim_noise_edges(tokens)
        if _has_editorial_prefix(tokens):
            return None
        if len(tokens) < 2 or len(tokens) > MAX_ENTITY_WORDS:
            return None
        if any(tok.isdigit() for tok in tokens):
            return None
    if not tokens or all(_is_noise_token(tok) or tok.isdigit() for tok in tokens):
        return None
    canonical = " ".join(tokens)
    if len(canonical) < 2 or len(canonical) > 120:
        return None
    return Candidate(name=_display_name(raw, tokens, shape), canonical=canonical, shape=shape)


def _display_name(raw: str, tokens: list[str], shape: str) -> str:
    if shape not in {"phrase", "heading"}:
        return raw
    kept = [(word, toks) for word in raw.split() if (toks := tokenize(word))]
    while kept and all(_is_noise_token(tok) for tok in kept[0][1]):
        kept.pop(0)
    while kept and all(_is_noise_token(tok) for tok in kept[-1][1]):
        kept.pop()
    return " ".join(word for word, _ in kept) if kept else " ".join(tokens)


def find_candidates(content: str) -> dict[str, Candidate]:
    found: dict[str, Candidate] = {}
    raw_matches: list[tuple[str, str]] = []
    raw_matches += [(m, "acronym") for m in _ACRONYM_RE.findall(content) if _is_valid_acronym(m)]
    raw_matches += [(m, "mixed") for m in _MIXED_CASE_RE.findall(content)]
    raw_matches += [(m, "hyphen") for m in _HYPHEN_RE.findall(content)]
    raw_matches += [(m, "phrase") for m in _TITLE_PHRASE_RE.findall(content)]
    raw_matches += [(m.strip(), "heading") for m in _HEADING_RE.findall(content)]
    for raw, shape in raw_matches:
        candidate = _make_candidate(raw, shape)
        if candidate is None:
            continue
        existing = found.get(candidate.canonical)
        if existing is None or (existing.shape == "heading" and shape != "heading"):
            found[candidate.canonical] = candidate
    return found


def classify_entity(candidate: Candidate, has_non_heading_form: bool) -> str:
    if candidate.shape == "heading" and not has_non_heading_form:
        return "section"
    if candidate.shape in {"mixed", "hyphen"} and " " not in candidate.name:
        return "component"
    if candidate.shape == "acronym":
        return "entity"
    if any(tok in _METHOD_HINTS for tok in candidate.canonical.split()):
        return "method"
    return "concept"
