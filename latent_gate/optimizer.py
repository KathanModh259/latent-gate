"""
TokenOptimizer — deterministic, extractive-first input-token reduction.

Stages run safest-first; lossy stages only run when the level (or a token
budget) asks for them:

  1. protect   Lock fenced code, inline code, URLs and quoted strings behind
               placeholders so no later stage can alter them.
  2. lossless  Drop trailing whitespace and repeated blank lines, strip ANSI
               codes, minify JSON (whitespace only — number and string spellings
               are untouched), fold exact-duplicate lines and paragraphs.
  3. collapse  Fold log lines that differ only in numbers/ids, even when other
               messages sit between them (per 500-line window). Lines
               whose words, quoted text or URLs differ are never folded together,
               and the first line with a rare value (one 500 among 200s) is kept.
  4. filler    Remove politeness/hedging phrases inside sentences, and "sooooo" stretching.
  5. select    Only with a token budget, or "aggressive" plus a question: keep the sentences most relevant
               to the question (BM25 + requirement cues), in original order.

Guarantees:
  - The result never has more tokens than the input.
  - Protected spans are restored byte-for-byte.
  - Same input -> same output, so provider-side prompt caching keeps working
    (LLM rewriting breaks it, since each call phrases things differently).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from typing import Callable, List, Optional, Sequence, Tuple

LEVELS = ("lossless", "balanced", "aggressive")
DEFAULT_AGGRESSIVE_RATIO = 0.5

# Files where whitespace, repetition and "please" can all be meaningful
SOURCE_SUFFIXES = frozenset(""".py .pyi .js .jsx .mjs .cjs .ts .tsx .java .kt .scala .go .rs .c .h
    .cc .cpp .hpp .cs .swift .rb .php .pl .lua .r .jl .dart .ex .exs .hs .sql .sh .bash .zsh .ps1
    .bat .cmd .css .scss .less .html .htm .xml .svg .vue .svelte .yaml .yml .toml .ini .cfg .conf
    .env .properties .tf .proto .graphql .gradle .cmake .diff .patch""".split())

# ============================================================================
# Token counting
# ============================================================================


@lru_cache(maxsize=1)
def _get_encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except Exception:  # not installed, or offline with no cached BPE file
        return None


_PIECE_RE = re.compile(r"[^\W\d_]+|\d{1,3}|[^\w\s]+|\s+")


def _heuristic_tokens(text: str) -> int:
    """
    BPE-shaped estimate used when tiktoken is unavailable.

    Calibrated against o200k_base on this repo's code, docs and JSON
    (mean abs error ~6%, worst ~15%): words ~1 token per 8 chars, punctuation
    runs ~1 per 3 chars, digit groups of 3, multi-char whitespace runs 1.
    """
    n = 0
    for m in _PIECE_RE.finditer(text):
        piece = m.group()
        first = piece[0]
        if first.isalpha():
            n += 1 + (len(piece) - 1) // 8
        elif first.isdigit():
            n += 1
        elif first.isspace():
            n += 1 if len(piece) > 1 else 0
        else:
            n += math.ceil(len(piece) / 3)
    return n


def count_tokens(text: str) -> int:
    """Count tokens with tiktoken (o200k_base) when available, else a calibrated estimate."""
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return _heuristic_tokens(text)


def token_counter_name() -> str:
    return "tiktoken/o200k_base" if _get_encoder() is not None else "heuristic"


# ============================================================================
# Critical facts (used to verify that a rewrite didn't drop information)
# ============================================================================

_URL_RE = re.compile(r"\bhttps?://[^\s<>\"'`]+")
_FACT_RES = [
    _URL_RE,
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),  # emails
    re.compile(r"`[^`\n]+`"),  # inline code
    re.compile(r"(?<![\w.])\d+(?:[.,:/-]\d+)*%?"),  # numbers, versions, dates, times
    re.compile(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b"),  # snake_case
    re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b"),  # camelCase
    re.compile(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b"),  # PascalCase
    re.compile(r"\b[A-Z]{2,}[0-9]*\b"),  # ACRONYMS
    re.compile(
        r"\b[\w-]+\.(?:py|js|ts|tsx|jsx|json|ya?ml|md|txt|csv|html|css|go|rs|java|sql|toml|sh)\b"
    ),
]


def extract_facts(text: str) -> set:
    """Spans a faithful rewrite must keep verbatim: numbers, identifiers, URLs, code..."""
    facts = set()
    for rx in _FACT_RES:
        for m in rx.finditer(text):
            facts.add(m.group().rstrip(".,;:!?)"))
    facts.discard("")
    return facts


def missing_facts(original: str, candidate: str) -> List[str]:
    """Facts present in `original` that `candidate` lost (sorted for stable output)."""
    return sorted(f for f in extract_facts(original) if f not in candidate)


# ============================================================================
# Filler removal
# ============================================================================


# Parenthetical hedges only (comma-delimited): "Use caching if possible" is a real
# soft preference and must stay; ", if at all possible," is pure padding.
_HEDGE_RE = re.compile(
    r",\s*(?:if (?:at all )?possible|if you (?:can|could|don'?t mind|do not mind)|"
    r"when you (?:get|have) a (?:chance|moment|minute)|at your (?:earliest )?convenience)\s*,",
    re.I,
)
_TRAILING_HEDGE_RE = re.compile(
    r"\s*,\s*(?:when you (?:get|have) a (?:chance|moment|minute)|at your (?:earliest )?convenience)"
    r"(?=\s*[.!?]*$)",
    re.I,
)
# Request wrappers at the start of a sentence (after an optional bullet marker)
_LEAD_RE = re.compile(
    r"(^\s*(?:[-*•]\s+|\d+[.)]\s+)?|(?<=[.!?] ))"
    r"(?:(?:could|can|would|will) you(?:\s+(?:please|kindly))*|please|kindly|"
    r"i(?: would|'d) (?:really )?(?:like|love) (?:for )?you to|i (?:want|need) you to|"
    r"i was wondering if you could|do you think you could|"
    r"(?:is|would) it be possible (?:for you )?to|is it possible (?:for you )?to|"
    r"i(?: would|'d) (?:really )?appreciate it if you could)"
    r"[\s,]+([a-z])",
    re.I,
)
_APPRECIATE_RE = re.compile(
    r",?\s*(?:and\s+)?i(?: would|'d)? (?:really |greatly |truly )?appreciate "
    r"(?:your|any|the) help(?: with (?:this|it|that))?",
    re.I,
)
_TRAILING_THANKS_RE = re.compile(
    r"\s*[,;–—-]\s*(?:thanks|thank you)(?: (?:so|very) much)?(?: in advance)?\s*[!.]*$", re.I
)
_WORD_FILLER_RE = re.compile(r"\b(?:kindly|please)\s+([a-z])", re.I)
_TRAILING_PLEASE_RE = re.compile(r",?\s*\bplease\b(?=\s*[.!?]*$)", re.I)
_TO_ME_RE = re.compile(r"\b(explain|describe)\s+(?:to\s+)?me\b", re.I)
_INTENSE_DETAIL_RE = re.compile(
    r"\bin (?:great|full|much|a lot of|extreme|lots of) (detail|depth)\b", re.I
)
# "explain what the differences are between A and B" -> "explain the differences between A and B"
_WHAT_ARE_RE = re.compile(
    r"\b(explain|describe|list|compare|summari[sz]e|outline)((?: in (?:detail|depth))?) "
    r"what (the [^,.?!\ue000]{1,60}?) (?:are|is) (between|of|in|for|among)\b",
    re.I,
)
# Meaning-identical plain-English replacements (deliberately short list: e.g.
# "with respect to" is NOT here — "derivative with respect to x" is precise math)
_WORDY = [
    (re.compile(r"\bin order to\b", re.I), "to"),
    (re.compile(r"\bdue to the fact that\b", re.I), "because"),
    (re.compile(r"\bfor the purpose of\b", re.I), "for"),
    (re.compile(r"\bat this point in time\b", re.I), "now"),
    (re.compile(r"\bin the event that\b", re.I), "if"),
    (re.compile(r"\bmake sure that\b", re.I), "make sure"),
    (re.compile(r"\ball of the\b", re.I), "all the"),
    (re.compile(r"\bas a result of this\b,?", re.I), "so"),
    (re.compile(r"\b(and|but) in addition to that,?\s+(we|you|i)\b", re.I), r"\1 \2"),
    (re.compile(r"\bin addition to that\b,?", re.I), "also"),
    (re.compile(r"\ba wide (?:variety|range) of(?: different)?\b", re.I), "many"),
    (re.compile(r"\ba large amount of\b", re.I), "much"),
    (re.compile(r"\ba large number of\b", re.I), "many"),
    (re.compile(r"\b(?:is|are|am) able to\b", re.I), "can"),
    (re.compile(r"\bwhat (we|you|i) need to do is(?: to)?\b", re.I), r"\1 need to"),
    (re.compile(r"\btake (?:a|some) (?:moment|minute|time) to\s+(\w)", re.I), r"\1"),
    # "carefully read all of the following instructions and act as" -> "act as"
    (
        re.compile(
            r"\b(?:carefully )?read (?:carefully )?(?:all (?:of )?)?(?:the following|these|the) "
            r"(?:instructions|rules|guidelines)(?: carefully| below)? and (?=act as\b)(\w)",
            re.I,
        ),
        r"\1",
    ),
    # Stacked emphasis: "Your primary, overarching, and most critical objective in this
    # specific interaction is to" -> "Your primary objective is to"
    (
        re.compile(
            r"\b(your|the) (\w+), (?:\w+, )*(?:and )?(?:most )?\w+ (objective|goal|task|job|aim)"
            r"(?: in this (?:specific )?(?:interaction|conversation|chat))? is to\b",
            re.I,
        ),
        r"\1 \2 \3 is to",
    ),
    (re.compile(r"\b(do not|don'?t|never),? under any circumstances?,?", re.I), r"\1"),
    (re.compile(r"\b(before you) even think about (?:attempting|trying) to\b", re.I), r"\1"),
    (
        re.compile(r"\b(?:strictly )?adhere to the following (rules|instructions)\b", re.I),
        r"follow these \1",
    ),
    (
        re.compile(
            r"\backnowledge that you understand (?:these|the|my) (?:instructions|rules) "
            r"by (?:immediately )?(?=\w+ing\b)",
            re.I,
        ),
        "start by ",
    ),
    (re.compile(r"\b(any) (?:form|kind|type|sort) of\b", re.I), r"\1"),
    (re.compile(r"\b((?:any|no)\b[^.?!,;]{1,40}?) whatsoever\b", re.I), r"\1"),
    (re.compile(r"\bevery single\b", re.I), "every"),
    (re.compile(r"\byou are required to\b", re.I), "you must"),
    (re.compile(r"\bone additional time\b", re.I), "once more"),
    (re.compile(r"\ball rolled into one(?: persona)?\b", re.I), "in one"),
    (re.compile(r"\bensure that\b", re.I), "ensure"),
]
# Sentence openers that carry no information; the sentence starts at what follows
_OPENER_RE = re.compile(
    r"(^\s*(?:[-*•]\s+|\d+[.)]\s+)?|(?<=[.!?] ))"
    r"(?:i (?:just )?(?:wanted|want|would like) to (?:quickly )?(?:reach out|touch base|follow up)"
    r"(?: and (?:touch base|follow up))?(?= (?:regarding|about|on)\b)|"
    r"as you (?:may |might |probably )?(?:already )?know,|basically,|honestly,|"
    r"furthermore,|moreover,|additionally,|"
    r"(?:hi|hello|hey)(?: there)?,? how are you(?: doing)?[?!.,]*)\s*(\w)",
    re.I,
)
# "I think it would be great if everyone could review X" -> "everyone should review X";
# "it would be great if you could explain X" -> "explain X"
_WOULD_BE_GREAT_RE = re.compile(
    r"\b(?:i think (?:that )?)?it would be (?:really |very )?(?:great|nice|good|helpful) "
    r"if (?:(everyone|we|they) could\b|you could (?:please )?(\w))",
    re.I,
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])(?=\s|$)")  # not ".env", ":8080"
_DUP_COMMA_RE = re.compile(r",(?:\s*,)+")
_COMMA_BEFORE_END_RE = re.compile(r",\s*([.!?])")
_MULTI_SPACE_RE = re.compile(r"(?<=\S) {2,}")


def _match_case(old: str, new: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


# Aggressive only. Articles before a lowercase word ("The Who", "vitamin A", "a to z"
# stay), and intensifiers unless negated ("not very fast" is not "not fast").
_ARTICLE_RE = re.compile(r"\b([Aa]n?|[Tt]he)\s+(?!(?:to|and|or|is|in|of|are|as)\b)([a-z])")
_INTENSIFIER_RE = re.compile(
    r"(?<!\bnot )\b(?:really|very|quite|basically|actually|simply|essentially|"
    r"extremely|incredibly|extraordinarily|deeply|relentlessly|thoroughly|absolutely|truly)"
    r" +(?=[a-z])"
)


def _telegraph(line: str) -> str:
    """Drop words a model does not need to read: articles and intensifiers."""
    s = _ARTICLE_RE.sub(lambda m: _match_case(m.group(1), m.group(2)), line)
    return _INTENSIFIER_RE.sub("", s)


# "sooooo", "HELLLLOOOO": no English word has one letter four times in a row. Words touching
# digits or symbols (keys, hashes, hex) are left alone, and so are DNA sequences and words
# made of a single letter ("AAAA" records, "xxxx" masks).
_STRETCHED_RE = re.compile(r"(?<![\w+/=.@\\-])(?=[a-z]*([a-z])\1{3})[a-z]+(?![\w+/=@\\-])", re.I)
_RUN_RE = re.compile(r"([a-z])\1{3,}", re.I)
_DNA_RE = re.compile(r"[ACGTUN]+$")
_SHOUT_RE = re.compile(r"(?<=\w)(?:!{2,}|\?{2,})(?=\s|$)")
_OFTEN_STRETCHED = frozenset(
    "hello hi hey hiya please thanks thank welcome bye goodbye good great nice cool love yes yeah "
    "no nope so very really much long too wow help stop wait now come look need want sorry".split()
)


def _unstretch(m) -> str:
    word = m.group()
    if len(set(word.lower())) == 1 or _DNA_RE.match(word):
        return word
    runs = _RUN_RE.findall(word)
    # The known word if there is one ("HELLLLOOOO" -> "HELLO"), else two of each letter,
    # which still reads as what was typed
    for sizes in product((1, 2), repeat=min(len(runs), 6)):
        left = iter(sizes)
        guess = _RUN_RE.sub(lambda r: r.group(1) * next(left, 2), word)
        if guess.lower() in _OFTEN_STRETCHED:
            return guess
    return _RUN_RE.sub(r"\1\1", word)


def strip_filler_phrases(line: str) -> str:
    """
    Remove politeness/hedging filler *inside* a line, keeping its meaning.

    Runs on every prose line at the "balanced" and "aggressive" levels, so it
    must never drop content words the LLM needs. Protected spans (code, URLs,
    quotes) arrive as opaque placeholders and are never affected.

    Deliberately kept: soft preferences ("use caching if possible"), scope words
    ("in detail", "step by step", "only", "exactly"), and anything not in a
    known-safe pattern — a missed saving costs a few tokens, a wrong deletion
    changes the task.

    Example:
        "Could you please, if at all possible, kindly explain to me in great detail
         what the main differences are between TCP and UDP protocols?"
        -> "Explain in detail the main differences between TCP and UDP protocols?"
    """
    s = _STRETCHED_RE.sub(_unstretch, line)
    s = _SHOUT_RE.sub(lambda m: m.group()[0], s)
    s = _HEDGE_RE.sub(" ", s)
    s = _TRAILING_HEDGE_RE.sub("", s)
    s = _APPRECIATE_RE.sub("", s)
    s = _TRAILING_THANKS_RE.sub("", s)
    s = _OPENER_RE.sub(lambda m: m.group(1) + m.group(2).upper(), s)
    s = _LEAD_RE.sub(lambda m: m.group(1) + m.group(2).upper(), s)
    s = _WOULD_BE_GREAT_RE.sub(
        # The match may start with "I", so its capital only counts at a sentence start
        lambda m: _match_case(
            "A" if re.search(r"(?:^|[.!?])\s*$", m.string[: m.start()]) else "a",
            f"{m.group(1)} should" if m.group(1) else m.group(2),
        ),
        s,
    )
    s = _WORD_FILLER_RE.sub(lambda m: _match_case(m.group(), m.group(1)), s)
    s = _TRAILING_PLEASE_RE.sub("", s)
    s = _TO_ME_RE.sub(r"\1", s)
    s = _INTENSE_DETAIL_RE.sub(r"in \1", s)
    s = _WHAT_ARE_RE.sub(r"\1\2 \3 \4", s)
    for rx, repl in _WORDY:
        s = rx.sub(lambda m, repl=repl: _match_case(m.group(), m.expand(repl)), s)
    # Tidy what the removals left behind, without touching leading indentation
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _DUP_COMMA_RE.sub(",", s)
    s = _COMMA_BEFORE_END_RE.sub(r"\1", s)
    s = s.rstrip()
    return "" if not any(ch.isalnum() or ch == _PH_OPEN for ch in s) else s


# ============================================================================
# Protection (placeholders)
# ============================================================================

_PH_OPEN, _PH_CLOSE = "\ue000", "\ue001"
_PH_RE = re.compile(f"{_PH_OPEN}(\\d+){_PH_CLOSE}")
_FENCE_RE = re.compile(r"(?ms)^[ \t]*(```|~~~)[^\n]*\n.*?^[ \t]*\1[ \t]*$")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_QUOTE_RE = re.compile(r'"[^"\n]{1,300}"')
_SINGLE_QUOTE_RE = re.compile(r"(?<![\w'])'[^'\n]{1,300}'(?![\w'])")  # not apostrophes
_LOG_FENCE_LANGS = {"log", "logs", "text", "txt", "console", "output", "stderr", "stdout"}
_JSON_FENCE_LANGS = {"json", "jsonc", "json5"}


class _Vault:
    """Holds protected spans; `lock` swaps a span for an opaque placeholder."""

    def __init__(self):
        self.spans: List[str] = []

    def lock(self, span: str) -> str:
        self.spans.append(span)
        return f"{_PH_OPEN}{len(self.spans) - 1}{_PH_CLOSE}"

    def restore(self, text: str) -> str:
        for _ in range(4):  # spans may nest (e.g. a URL inside a quote)
            if _PH_OPEN not in text:
                break
            text = _PH_RE.sub(lambda m: self.spans[int(m.group(1))], text)
        return text


def _minify_json_text(src: str) -> str:
    """Remove insignificant whitespace from JSON text without re-serializing values."""
    out, in_str, esc = [], False, False
    for ch in src:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif not ch.isspace():
            out.append(ch)
    return "".join(out)


def _minify_json_spans(text: str, vault: Optional[_Vault]) -> str:
    """Find multi-line JSON values starting at a line start; minify (and optionally lock) them."""
    decoder = json.JSONDecoder()
    out, pos = [], 0
    for m in re.finditer(r"(?m)^[ \t]*([\[{])", text):
        start = m.start(1)
        if start < pos:
            continue
        try:
            _, end = decoder.raw_decode(text, start)
        except ValueError:
            continue
        span = text[start:end]
        if "\n" not in span:
            continue
        mini = _minify_json_text(span)
        out.append(text[pos:start])
        out.append(vault.lock(mini) if vault else mini)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _clean_fence(block: str, level: str, question: str = "") -> str:
    """Compact fenced JSON and logs; any other fence is code and returned untouched."""
    lines = block.split("\n")
    opener, closer, body = lines[0], lines[-1], lines[1:-1]
    lang = opener.strip().lstrip("`~").strip().lower()
    filled = [ln for ln in body if ln.strip()]
    if lang in _JSON_FENCE_LANGS or (lang == "" and filled and filled[0].lstrip()[0] in "{["):
        mini = _minify_json_spans("\n".join(body), None)
        return "\n".join([opener, mini, closer])
    if lang in _LOG_FENCE_LANGS or (
        lang == "" and 2 * sum(bool(_is_log(ln)) for ln in filled) > len(filled)
    ):
        body = _collapse_blank_runs([ln.rstrip() for ln in body], keep=1)
        body = _collapse_line_runs(
            body, templated=level != "lossless", all_lines_are_logs=True, question=question
        )
        return "\n".join([opener.rstrip(), *body, closer.rstrip()])
    return block


def _protect(text: str, vault: _Vault, level: str, question: str = "") -> str:
    text = _FENCE_RE.sub(lambda m: vault.lock(_clean_fence(m.group(0), level, question)), text)
    # An unterminated fence protects everything after it (pasted code without closing ```)
    idx = text.find("```")
    if idx != -1:
        line_start = text.rfind("\n", 0, idx) + 1
        text = text[:line_start] + vault.lock(text[line_start:].rstrip())
    text = _minify_json_spans(text, vault)
    text = _INLINE_CODE_RE.sub(lambda m: vault.lock(m.group(0)), text)

    def _lock_url(m):
        url = m.group(0)
        trail = len(url) - len(url.rstrip(".,;:!?)"))
        return vault.lock(url[: len(url) - trail]) + url[len(url) - trail :]

    text = _URL_RE.sub(_lock_url, text)
    text = _QUOTE_RE.sub(lambda m: vault.lock(m.group(0)), text)
    return _SINGLE_QUOTE_RE.sub(lambda m: vault.lock(m.group(0)), text)


# ============================================================================
# Lossless normalization & repetition
# ============================================================================

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_INVISIBLE_RE = re.compile("[\u200b\u2060\ufeff\u00ad]")  # joiners (200c/d) carry meaning
_INNER_SPACES_RE = re.compile(r"(?<=\S) {2,}(?=\S)")  # not tabs: "a\\t\\tb" is an empty TSV cell
_LEVEL = r"\b(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\b"
_LOG_LINE_RE = re.compile(
    _LEVEL + r"|^\s*\[?\d{4}-\d{2}-\d{2}"
    r"|\b\d{2}:\d{2}:\d{2}"
    r"|\b\d{1,2}:\d{1,2}:\d{1,2}[:.,]\d{1,3}\b"  # 9:5:2:13, unpadded
    r"|^(?:\S+\s+){2,6}1\d{9}\s+\S+"  # unix time among the leading columns
    r'|^\s*\{.*"(?:level|severity|lvl|msg|message)"\s*:'  # JSON log line
    r"|^\s*at \S+\(.*\)$"
)
# Dated CSV rows are data: every value counts, so they are never folded
_CSV_ROW_RE = re.compile(rf"^(?!.*{_LEVEL})(?=(?:[^,]*,){{2}})(?!.*, )(?!\s*[\[{{])")
_TEMPLATE_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|0x[0-9a-f]+|[0-9a-f]{12,}|\d+",
    re.I,
)


def _unwrap(text: str) -> str:
    """
    Drop the quote marks around a whole pasted prompt: they would hide its first words
    from the filler stage. Short one-line quotes are protected spans and stay.
    """
    s = text.strip()
    if len(s) > 300 and s[0] == s[-1] == '"' and s.count('"') == 2:
        return s[1:-1]
    return text


def _pre_normalize(text: str) -> str:
    """Safe everywhere, including inside code."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ANSI_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    return text.replace("\u00a0", " ")


def _normalize_prose(text: str, inner_spaces: bool = True) -> str:
    """
    Whitespace cleanup that preserves leading indentation (unfenced code stays valid).
    `inner_spaces` also squeezes space runs inside prose lines (alignment is lost).
    """
    lines = [ln.rstrip() for ln in text.split("\n")]
    if inner_spaces:
        lines = [ln if _CODE_LINE_RE.search(ln) else _INNER_SPACES_RE.sub(" ", ln) for ln in lines]
    return "\n".join(_collapse_blank_runs(lines, keep=1)).strip("\n")


def _collapse_blank_runs(lines: List[str], keep: int) -> List[str]:
    out, blanks = [], 0
    for ln in lines:
        blanks = blanks + 1 if not ln.strip() else 0
        if blanks <= keep:
            out.append(ln)
    return out


def _is_log(line: str) -> bool:
    return bool(_LOG_LINE_RE.search(line)) and not _CSV_ROW_RE.match(line)


def _collapse_line_runs(
    lines: List[str],
    templated: bool,
    all_lines_are_logs: bool = False,
    vault: Optional[_Vault] = None,
    question: str = "",
) -> List[str]:
    """
    Fold repeats. Consecutive exact repeats become `line [×N]` (lossless).
    With `templated`, LOG lines differing only in numbers/ids are then folded by
    `_fold_logs`. Never applied to non-log prose: a list like "req 1..req 8"
    must not be folded.

    Lines are compared with protected spans restored: placeholders are numbered,
    so comparing them would make different quoted errors or URLs look alike.
    """
    items: List[_Line] = []
    for line in lines:
        raw = vault.restore(line) if vault else line
        prev = items[-1] if items else None
        # repeated code must stay valid code
        if prev and raw == prev.raw and raw.strip() and (prev.log or not _CODE_LINE_RE.search(raw)):
            prev.count += 1
        else:
            items.append(_Line(line, raw, all_lines_are_logs or _is_log(raw)))
    if not templated:
        return [it.render() for it in items]
    if not all_lines_are_logs:
        _mark_repeating_output(items)

    # Lines naming an id from the question are what the reader is looking for
    pins = [w for w in _ID_RE.findall(question) if len(w) >= 3]
    pins = [w for w in pins if sum(w in it.raw for it in items) <= _MAX_PINNED]
    out = []
    for i in range(0, len(items), _LOG_WINDOW):
        out.extend(_fold_logs(items[i : i + _LOG_WINDOW], pins))
    return out


def _shape(line: str) -> str:
    return _TEMPLATE_RE.sub("#", " ".join(line.split()))


# A list item, table row or markup, or too few words to be a log message
_NOT_MESSAGE_RE = re.compile(r"^\s*(?:[-*+•|#<>{}\[]|\d+[.)] )|^\s*\S+(?:\s+\S+){0,2}\s*$")


def _mark_repeating_output(items: List["_Line"]) -> None:
    """
    Program output without timestamps or levels: several message shapes, each repeated many
    times. One repeated shape alone could be a list of facts, so it is left as it is.
    """
    shapes = {}
    for it in items:
        raw = it.raw
        if not (
            it.log
            or _NOT_MESSAGE_RE.search(raw)
            or _CODE_LINE_RE.search(raw)
            or _CSV_ROW_RE.match(raw)
        ):
            shapes.setdefault(_shape(raw), []).append(it)
    repeated = [g for shape, g in shapes.items() if "#" in shape and len(g) >= 20]
    if len(repeated) >= 3:
        for group in repeated:
            for it in group:
                it.log = True


@dataclass
class _Line:
    text: str
    raw: str  # with protected spans restored
    log: bool
    count: int = 1

    def render(self) -> str:
        return f"{self.text} [×{self.count}]" if self.count > 1 else self.text


# Folding restarts every window, so a long log still shows when things happened
_LOG_WINDOW = 500
_MAX_PINNED = 20
_ID_RE = re.compile(r"[\w.\-]*\d[\w.\-]*\w|\d{3,}")
_SLOT_LABEL_RE = re.compile(r"(?:\w+ )?[\w\-=:/.]*$")  # "id=" or, before a space, "order "
_FULL_TIME_RE = re.compile(r"\d{4}[-./]\d{2}[-./]\d{2}[T -]\d{2}[:.]\d{2}[:.]\d{2}(?:[.,]\d+)?")
_LEAD_TIME_RE = re.compile(
    r"^[\s\[(-]*(?:\d{6} \d{6}\b|(?:[A-Z][a-z]{2} )?"
    r"(?:(?:\d{2,4}[-/.]\d{2}(?:[-/.]\d{2,4})?|\d{8}|[A-Z][a-z]{2} +\d{1,2})[T ,-]+)?"
    r"\d{1,2}:\d{1,2}:\d{1,2}(?:[.,:]\d{1,6})?(?: \d{4}\b)?)"
)


def _log_time(line: str) -> Tuple[int, int]:
    """Span of the line's own timestamp, or (0, 0)."""
    m = _LEAD_TIME_RE.match(line) or _FULL_TIME_RE.search(line, 0, 160)
    return m.span() if m else (0, 0)


_MAX_RARE_VALUES = 8  # a field with more distinct values than this is a measurement, not a state
_DOMINANT_SHARE = 0.8


def _fold_logs(items: List[_Line], pins: Sequence[str] = ()) -> List[str]:
    """
    Fold same-shaped log lines, whether or not other lines sit between them.

    Always kept in place: the first line of each shape, the first line showing each rare
    value of an otherwise nearly constant field (one status=500 among 200s), and lines
    containing a `pins` string. An unbroken run also keeps its last line. A marker after a
    kept line counts the folded lines and gives their values.
    """
    groups = {}
    for i, it in enumerate(items):
        if it.log and len(it.raw.strip()) >= 12:
            groups.setdefault(_shape(it.raw), []).append(i)

    dropped, markers = set(), {}
    for idx in groups.values():
        if len(idx) < 3:
            continue
        unbroken = idx[-1] - idx[0] == len(idx) - 1
        first = items[idx[0]].raw.strip()
        values = {i: _TEMPLATE_RE.findall(items[i].raw) for i in idx}
        fields, keep = _varying_fields(first, idx, values)
        keep |= {i for i in idx if any(p in items[i].raw for p in pins)}
        if unbroken:
            keep.add(idx[-1])
        # one marker per gap in an unbroken run; otherwise one for the whole group
        gaps, gap, anchor = [], [], idx[0]
        for i in idx:
            if i not in keep:
                gap.append(i)
            elif unbroken:
                gaps.append((anchor, gap))
                gap, anchor = [], i
        gaps.append((anchor, gap))
        for anchor, gap in gaps:
            if len(gap) < 2:
                continue
            where = ""
            if not unbroken:
                last = items[gap[-1]].raw.strip()
                time = last[slice(*_log_time(last))].strip(" []()-")
                where = f" mixed in until {time}" if time else " mixed in below"
            marker = _summarize_gap(
                sum(items[i].count for i in gap), [values[i] for i in gap], fields, where
            )
            if len(marker) < sum(len(items[i].text) for i in gap):
                dropped.update(gap)
                markers[anchor] = marker

    out = []
    for i, it in enumerate(items):
        if i not in dropped:
            out.append(it.render())
        if i in markers:
            out.append(markers[i])
    return out


def _varying_fields(first: str, idx: List[int], values) -> Tuple[list, set]:
    """([(slot, label, has rare values)], lines to keep) for one group of same-shaped lines."""
    time_start, time_end = _log_time(first)  # shown by the kept lines and the marker
    fields, keep = [], {idx[0]}
    for k, m in enumerate(_TEMPLATE_RE.finditer(first)):
        if time_start <= m.start() < time_end:
            continue
        counts = Counter(values[i][k] for i in idx)
        if len(counts) == 1:
            continue
        top, top_n = counts.most_common(1)[0]
        rare = top_n >= _DOMINANT_SHARE * len(idx) and len(counts) <= _MAX_RARE_VALUES
        if rare:
            seen = {top}
            for i in idx:
                if values[i][k] not in seen:
                    seen.add(values[i][k])
                    keep.add(i)
        fields.append((k, _SLOT_LABEL_RE.search(first[: m.start()]).group(), rare))
    return fields, keep


def _summarize_gap(
    n: int, gap: List[List[str]], fields, where: str = "", max_fields: int = 6
) -> str:
    """
    "[… 58 similar lines: id=5001…5058, status=200×57/500×1 …]": counts for a field with
    a few values, otherwise its range (or how many different ids).
    """
    parts = []
    for k, label, rare in fields:
        counts = Counter(v[k] for v in gap)
        if len(counts) == 1:
            continue
        numeric = all(map(str.isdigit, counts))
        vals = sorted(counts, key=lambda v: (int(v), v)) if numeric else sorted(counts)
        if rare or len(counts) <= min(4, len(gap) // 2):
            parts.append(label + "/".join(f"{v}×{counts[v]}" for v in vals))
        elif numeric:
            parts.append(f"{label}{vals[0]}…{vals[-1]}")
        else:
            parts.append(f"{label}({len(counts)} ids)")
    if len(parts) > max_fields:
        parts[max_fields:] = [f"{len(parts) - max_fields} more fields vary"]
    detail = f": {', '.join(parts)}" if parts else ""
    return f"[… {n} similar lines{where}{detail} …]"


def _drop_duplicate_paragraphs(text: str) -> str:
    seen, out = set(), []
    for para in text.split("\n\n"):
        key = para.strip()
        if len(key) >= 40 and key in seen and not _is_code(para):
            continue
        seen.add(key)
        out.append(para)
    return "\n\n".join(out)


_CODE_LINE_RE = re.compile(
    r"^(\t| {4,})|[;{}]\s*$|^\s*(def|class|import|from|return|if|for|while|const|let|var|function)\b"
    r"|^\s*[\w.\[\]]+ *[-+*/|]?:?= *\S"
)


def _is_code(block: str) -> bool:
    """At least half the lines look like code: pasted without a fence, so leave it alone."""
    lines = [ln for ln in block.split("\n") if ln.strip()]
    return 2 * sum(bool(_CODE_LINE_RE.search(ln)) for ln in lines) >= max(len(lines), 1)


# Sentences that are *entirely* social niceties. Anchored on both ends, so a sentence
# with any real content ("Thanks — also add tests") is never matched.
_PLEASANTRY_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|greetings|good (?:morning|afternoon|evening))"
    r"(?: there| all| everyone| team| guys| folks)?"
    r"|(?:thanks|thank you|thx|many thanks|cheers)(?: (?:so|very) much)?(?: in advance)?"
    r"(?: for (?:your|the|any|all your) (?:help|time|support|consideration|attention)"
    r"(?: and (?:help|time|support|consideration|attention))?)?"
    r"(?:,? i (?:really |greatly )?appreciate it)?"
    r"|thanks again(?:,? you'?re the best)?"
    r"|(?:i(?:'m| am) )?looking forward to (?:your (?:reply|response)|hearing from you)"
    r"(?: (?:soon|at your earliest convenience))?"
    r"|(?:please )?(?:don'?t|do not) hesitate to (?:let me know|reach out|contact me|ask)"
    r"(?: if you have any (?:questions|concerns)(?: or (?:questions|concerns))?)?(?: whatsoever)?"
    r"|(?:please )?let me know if you have any (?:questions|concerns)"
    r"(?: or (?:questions|concerns))?(?: whatsoever)?"
    r"|i(?:'m| am) working on (?:a|this) project"
    r"|(?:i'?m working on (?:a|this) project(?: and)? )?i was wondering if you could "
    r"(?:(?:possibly|please) )*help me(?: out)?(?: with (?:something|this))?"
    r"|i hope (?:you'?re|you are|this (?:message |email |note )?finds you) (?:doing )?(?:well|good|great)"
    r"|(?:any|your) help (?:would be|is|will be) (?:greatly |much |really )?appreciated"
    r"|(?:best|kind|warm) regards|regards|sincerely"
    r")[\s!.,:;)(-]*$",
    re.I,
)


def _drop_pleasantries(line: str) -> str:
    kept = [s for s in _split_sentences(line) if not _PLEASANTRY_RE.match(s.strip())]
    return " ".join(kept)


def _apply_filler(text: str, telegraph: bool = False) -> str:
    blocks = []
    for block in text.split("\n\n"):
        if not _is_code(block):
            out = []
            for ln in block.split("\n"):
                if ln.strip() and not (_CODE_LINE_RE.search(ln) or _is_log(ln)):
                    # Twice: removing a hedge can leave a sentence that is pure courtesy
                    ln = _drop_pleasantries(strip_filler_phrases(_drop_pleasantries(ln)))
                    if telegraph:
                        ln = _telegraph(ln)
                    if not ln.strip():
                        continue
                out.append(ln)
            block = "\n".join(out)
        blocks.append(block)
    return "\n\n".join(blocks)


# ============================================================================
# Query-aware extractive selection
# ============================================================================

_STOPWORDS = frozenset("""a an the and or but if then else of to in on at by for with from into over
    is are was were be been being am do does did done have has had having it its
    this that these those there here what which who whom whose when where why how
    i me my we our you your he she they them their his her as so than too very can
    could would should will shall may might must just also about not no yes all any
    some such only own same other more most each few both up down out off again
    further once please kindly""".split())
_CUE_RE = re.compile(
    r"\b(must|should|need|needs|required?|never|always|don'?t|do not|ensure|only|exactly|"
    r"return|output|format|include|avoid|without|at least|at most|limit|deadline)\b",
    re.I,
)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_ROLE_RE = re.compile(r"^\s*(?:please\s+)?(?:act as|you are|imagine you)\b", re.I)
_IMPERATIVE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:act as|build|write|create|implement|explain|fix|review|summari[sz]e|"
    r"make|generate|add|find|list|compare|design|refactor|convert|translate|analy[sz]e|"
    r"describe|debug|optimi[sz]e|rewrite|draft|answer|tell|show|give|help|update|remove)\b",
    re.I,
)
_HEADING_RE = re.compile(r"^\s*(#{1,6}\s|\[Doc \d+\])")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[\ue000])")
_ABBREV_RE = re.compile(r"\b(e\.g|i\.e|etc|vs|mr|mrs|dr|no|fig)\.$", re.I)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+")


def _stem(word: str) -> str:
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _terms(text: str) -> List[str]:
    return [_stem(w) for w in (t.lower() for t in _WORD_RE.findall(text)) if w not in _STOPWORDS]


def _split_sentences(line: str) -> List[str]:
    parts, buf = [], ""
    for piece in _SENT_SPLIT_RE.split(line):
        buf = f"{buf} {piece}" if buf else piece
        if not _ABBREV_RE.search(buf):
            parts.append(buf)
            buf = ""
    if buf:
        parts.append(buf)
    return parts


@dataclass
class _Unit:
    section: int
    block: int
    line: int
    text: str
    tokens: int
    locked: bool
    score: float = 0.0
    pos: int = 0
    relevant: bool = True


def _build_units(sections: Sequence[str], vault: _Vault, counter) -> List[_Unit]:
    units = []
    for si, sec in enumerate(sections):
        for bi, block in enumerate(sec.split("\n\n")):
            for li, line in enumerate(block.split("\n")):
                if not line.strip():
                    continue
                structural = (
                    _BULLET_RE.match(line)
                    or _HEADING_RE.match(line)
                    or _CODE_LINE_RE.search(line)
                    or _PH_RE.fullmatch(line.strip())
                )
                pieces = [line] if structural else _split_sentences(line)
                for piece in pieces:
                    whole_span = bool(_PH_RE.fullmatch(piece.strip()))  # a code block etc.
                    units.append(
                        _Unit(
                            si,
                            bi,
                            li,
                            piece,
                            counter(vault.restore(piece)),
                            locked=whole_span or bool(_HEADING_RE.match(piece)),
                        )
                    )
    return units


def _score_units(units: List[_Unit], question: str, vault: _Vault) -> None:
    """BM25 relevance to the question (or to the document's recurring terms), plus cues."""
    docs = [_terms(vault.restore(u.text)) for u in units]
    n = len(docs)
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    query = _terms(question)
    if not query:  # no question: the terms that recur across the text are its topic
        query = [t for t, c in sorted(df.items(), key=lambda kv: (-kv[1], kv[0])) if c >= 2][:15]
    avg_len = sum(len(d) for d in docs) / max(n, 1) or 1.0
    k1, b = 1.2, 0.75
    raw = []
    for d in docs:
        s = 0.0
        for t in set(query):
            tf = d.count(t)
            if tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
        raw.append(s)
    top = max(raw) or 1.0
    # With a question, relevance must dominate: an off-topic "Visitors must register"
    # shouldn't outrank an on-topic sentence just for containing a cue word.
    weight = 0.35 if question.strip() else 1.0
    # No position bonus: "first sentence = the ask" rewarded preambles like
    # "I'm working on a project…"; imperative/bullet/question cues find the ask directly.
    for i, u in enumerate(units):
        text = vault.restore(u.text)
        bonus = 1.5 if _CUE_RE.search(text) else 0.0
        bonus += 2.0 if _IMPERATIVE_RE.match(text) else 0.0  # "Build …", "Fix …": the ask
        bonus += 2.5 if _BULLET_RE.match(u.text) else 0.0  # listed requirements
        bonus += 1.0 if "?" in text else 0.0
        bonus += 0.5 if any(ch.isdigit() for ch in text) else 0.0
        bonus += 1.0 if _PH_OPEN in u.text else 0.0
        u.score = 3.0 * raw[i] / top + weight * bonus
        u.relevant = raw[i] > 0


def _select(
    sections: Sequence[str],
    labels: Sequence[Optional[str]],
    question: str,
    budget: int,
    vault: _Vault,
    counter,
) -> Tuple[List[str], int]:
    """Keep the highest-value units that fit `budget`; returns (sections, units_dropped)."""
    units = _build_units(sections, vault, counter)
    if not units:
        return list(sections), 0
    for i, u in enumerate(units):
        u.pos = i
    _score_units(units, question, vault)

    # A section's label (e.g. "[Doc 2]: ") is paid for only once that section
    # contributes content — dropped documents cost nothing.
    label_cost = [counter(f"{lb}: ") if lb else 0 for lb in labels]
    opened = set()
    keep, used = set(), 0

    def take(u: _Unit) -> bool:
        nonlocal used
        cost = u.tokens + (label_cost[u.section] if u.section not in opened else 0)
        if not u.locked and used + cost > budget:
            return False
        keep.add(id(u))
        opened.add(u.section)
        used += cost
        return True

    # In a single prompt, the first instruction or question IS the task: never drop it.
    # (Role preambles like "Act as an expert…" don't count as the ask.)
    if len(sections) == 1:
        for u in units:
            text = vault.restore(u.text)
            if not u.locked and not _ROLE_RE.match(text):
                if _IMPERATIVE_RE.match(text) or text.rstrip().endswith("?"):
                    u.locked = True
                    break
    for u in units:
        if u.locked:
            take(u)
    # For RAG chunks with a question, the budget is a ceiling, not a target:
    # sentences sharing no terms with the question are never sent.
    gate = bool(question.strip()) and len(sections) > 1
    for u in sorted((u for u in units if not u.locked), key=lambda u: (-u.score, u.pos)):
        if gate and not u.relevant:
            continue
        take(u)

    rebuilt = []
    for si in range(len(sections)):
        blocks = {}
        for u in units:
            if u.section == si and id(u) in keep:
                blocks.setdefault(u.block, {}).setdefault(u.line, []).append(u.text)
        rebuilt.append(
            "\n\n".join(
                "\n".join(" ".join(parts) for _, parts in sorted(lines.items()))
                for _, lines in sorted(blocks.items())
            )
        )
    return rebuilt, len(units) - len(keep)


# ============================================================================
# Public API
# ============================================================================


@dataclass
class OptimizationResult:
    text: str
    original_tokens: int
    optimized_tokens: int
    level: str
    stages: List[Tuple[str, int]] = field(default_factory=list)  # (stage, tokens after)
    units_dropped: int = 0
    counter: str = ""

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.optimized_tokens

    @property
    def compression_ratio(self) -> float:
        return self.original_tokens / max(self.optimized_tokens, 1)

    @property
    def savings_pct(self) -> float:
        return 100.0 * self.tokens_saved / max(self.original_tokens, 1)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "original_tokens": self.original_tokens,
            "optimized_tokens": self.optimized_tokens,
            "tokens_saved": self.tokens_saved,
            "compression_ratio": round(self.compression_ratio, 2),
            "savings_pct": round(self.savings_pct, 1),
            "level": self.level,
            "stages": [{"stage": s, "tokens": t} for s, t in self.stages],
            "units_dropped": self.units_dropped,
            "token_counter": self.counter,
        }


class TokenOptimizer:
    """
    Deterministic prompt optimizer.

    Levels:
      lossless    whitespace/JSON/duplicate folding only — meaning is unchanged
      balanced    + log-run folding and filler-phrase removal (default)
      aggressive  + articles and intensifiers removed; with a `question`, also sentence
                  selection to `target_ratio` (default 0.5)

    `max_tokens` or `target_ratio` (any level) enables selection whenever the text is
    over budget. Without one of these or a question, no sentence with content is dropped.
    `source=True` marks the text as a source/config file: it is returned unchanged
    unless selection runs, because any edit could change what the file means.
    """

    def __init__(self, level: str = "balanced", counter: Optional[Callable[[str], int]] = None):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
        self.level = level
        self.counter = counter or count_tokens

    def optimize(
        self,
        text: str,
        question: str = "",
        max_tokens: int = 0,
        target_ratio: float = 0.0,
        source: bool = False,
    ) -> OptimizationResult:
        return self._run([text], [None], question, max_tokens, target_ratio, source)

    def optimize_documents(
        self,
        documents: Sequence[str],
        question: str = "",
        max_tokens: int = 0,
        target_ratio: float = 0.0,
    ) -> OptimizationResult:
        """Optimize RAG chunks jointly: the budget is spent on the most relevant sentences
        across all documents, and documents with nothing relevant are dropped entirely."""
        labels = [f"[Doc {i + 1}]" for i in range(len(documents))]
        return self._run(list(documents), labels, question, max_tokens, target_ratio)

    # ------------------------------------------------------------------

    def _run(
        self, texts, labels, question, max_tokens, target_ratio, source=False
    ) -> OptimizationResult:
        original = "\n\n".join(f"{lb}: {t}" if lb else t for lb, t in zip(labels, texts))
        original_tokens = self.counter(original)
        vault, stages = _Vault(), []

        def measure(stage: str, secs: List[str]) -> None:
            stages.append((stage, self.counter(vault.restore(self._join(secs, labels)))))

        lossy = self.level != "lossless"
        if source:
            secs = list(texts)
            measure("source", secs)
        else:
            if lossy:
                texts = [_unwrap(t) for t in texts]
            secs = [_protect(_pre_normalize(t), vault, self.level, question) for t in texts]
            secs = [_normalize_prose(t, inner_spaces=lossy) for t in secs]
            secs = [
                _drop_duplicate_paragraphs(
                    "\n".join(
                        _collapse_line_runs(
                            s.split("\n"), templated=lossy, vault=vault, question=question
                        )
                    )
                )
                for s in secs
            ]
            measure("lossless+collapse" if lossy else "lossless", secs)
            if lossy:
                telegraph = self.level == "aggressive"
                secs = [_normalize_prose(_apply_filler(s, telegraph)) for s in secs]
                measure("filler", secs)

        # Without a question or a budget there is no telling which sentences matter: in a
        # prompt they are all instructions, and dropping some changes the task.
        if not max_tokens and self.level == "aggressive" and question.strip():
            target_ratio = target_ratio or DEFAULT_AGGRESSIVE_RATIO
        budget = max_tokens or (int(original_tokens * target_ratio) if target_ratio else 0)
        dropped = 0
        if budget and stages[-1][1] > budget:
            secs, dropped = _select(secs, labels, question, budget, vault, self.counter)
            measure("select", secs)

        result_text = vault.restore(self._join(secs, labels)).strip("\n")
        optimized_tokens = self.counter(result_text)
        if optimized_tokens >= original_tokens:  # never make a prompt bigger
            result_text, optimized_tokens = original, original_tokens
        return OptimizationResult(
            text=result_text,
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            level=self.level,
            stages=stages,
            units_dropped=dropped,
            counter=token_counter_name(),
        )

    @staticmethod
    def _join(secs: List[str], labels) -> str:
        return "\n\n".join(f"{lb}: {s}" if lb else s for lb, s in zip(labels, secs) if s)


def optimize(
    text: str, question: str = "", level: str = "balanced", **kwargs
) -> OptimizationResult:
    """Convenience wrapper: `optimize(text, question, level="aggressive").text`."""
    return TokenOptimizer(level=level).optimize(text, question=question, **kwargs)
