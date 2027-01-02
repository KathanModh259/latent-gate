"""Tests for the deterministic TokenOptimizer — each test pins one guarantee."""

import json
from unittest.mock import patch

import pytest

from latent_gate import optimizer as opt_mod
from latent_gate.config import PipelineConfig
from latent_gate.optimizer import (
    TokenOptimizer,
    count_tokens,
    extract_facts,
    missing_facts,
    optimize,
)
from latent_gate.text_processor import TextProcessor

PRETTY_JSON = json.dumps(
    {"users": [{"id": i, "score": 1.0, "big": 1e5, "tags": ["a b", "c"]} for i in range(10)]},
    indent=4,
)
LOGS = "\n".join(
    f"2026-09-24 12:00:{i:02d} ERROR worker-{i % 3} request id={1000 + i} failed: timeout"
    for i in range(30)
)
REQUIREMENTS = "Build it.\n" + "\n".join(
    f"- requirement {i}: must handle case {i}" for i in range(1, 9)
)

SAMPLES = [
    "",
    "hi",
    "What is 2+2?",
    PRETTY_JSON,
    LOGS,
    REQUIREMENTS,
    "Please  fix   this.\n\n\n\nThanks!!",
    "```python\ndef f(x):\n    return x  # please keep  me\n```",
]


# ---------------------------------------------------------------- guarantees


@pytest.mark.parametrize("level", ["lossless", "balanced", "aggressive"])
@pytest.mark.parametrize("text", SAMPLES)
def test_never_increases_tokens(text, level):
    r = TokenOptimizer(level).optimize(text)
    assert r.optimized_tokens <= r.original_tokens
    assert r.optimized_tokens == count_tokens(r.text)


@pytest.mark.parametrize("text", SAMPLES)
def test_deterministic(text):
    assert optimize(text).text == optimize(text).text


def test_code_block_is_restored_byte_for_byte():
    code = "```python\ndef f(x):\n    y  =  x   # please kindly keep  spacing\n    return y\n```"
    r = optimize(f"Could you please review this?\n\n{code}\n\nThanks!", level="aggressive")
    assert code in r.text


def test_urls_and_quotes_are_protected():
    text = 'Fetch https://api.example.com/v1/items?limit=10 and match  "exact   phrase  here".'
    out = optimize(text).text
    assert "https://api.example.com/v1/items?limit=10" in out
    assert '"exact   phrase  here"' in out


def test_json_minify_is_lossless_and_keeps_number_spelling():
    text = f"Data:\n```json\n{PRETTY_JSON}\n```"
    r = optimize(text, level="lossless")
    body = r.text.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    assert json.loads(body) == json.loads(PRETTY_JSON)
    assert "1.0" in body and "100000.0" in body  # re-serialization would rewrite spellings
    assert '"a b"' in body  # whitespace inside strings survives
    assert r.savings_pct > 30


def test_unfenced_json_in_prose_is_minified():
    r = optimize("Here is the payload:\n" + PRETTY_JSON, level="lossless")
    assert json.loads(r.text.split("\n", 1)[1]) == json.loads(PRETTY_JSON)


def test_log_runs_collapse_but_keep_first_and_last():
    r = optimize(f"Why does this fail?\n\n```\n{LOGS}\n```")
    assert "id=1000" in r.text and "id=1029" in r.text
    assert "28 similar lines" in r.text
    assert r.savings_pct > 70


def test_requirement_lists_are_never_folded():
    """Lines differing only by numbers are folded ONLY for logs, never for prose lists."""
    r = optimize(REQUIREMENTS, level="balanced")
    for i in range(1, 9):
        assert f"requirement {i}:" in r.text


def test_exact_duplicate_lines_keep_count():
    r = optimize("Retrying...\nRetrying...\nRetrying...\nDone", level="lossless")
    assert "Retrying... [×3]" in r.text


def test_duplicate_paragraphs_removed():
    para = "Build a REST API in FastAPI with JWT auth and Postgres storage, rate limit 100/min."
    r = optimize(f"{para}\n\n{para}\n\n{para}", level="lossless")
    assert r.text.count("FastAPI") == 1


def test_lossless_level_keeps_every_fact():
    text = f"Use v2.3.1 of `pkg` at https://x.io.\n\n{PRETTY_JSON}\n\nCall get_user_by_id(42)."
    r = optimize(text, level="lossless")
    assert missing_facts(text, r.text) == []


def test_unterminated_fence_is_protected():
    text = "Explain this:\n```js\nconst  a =  1;   // please"
    out = optimize(text).text
    assert "const  a =  1;   // please" in out


# ---------------------------------------------------------------- selection

LONG_DOC = " ".join(
    [
        "Our company was founded in 1998 in a small garage.",
        "The cafeteria serves lunch from noon until two.",
        "The refund policy allows returns within 30 days of purchase with a receipt.",
        "Employees enjoy a gym membership and free parking.",
        "Refunds are issued to the original payment method within 5 business days.",
        "The annual picnic takes place every July at the lake.",
    ]
    * 3
)


def test_selection_respects_budget_and_keeps_relevant_sentences():
    r = TokenOptimizer("balanced").optimize(
        LONG_DOC, question="What is the refund policy?", max_tokens=60
    )
    assert r.optimized_tokens <= 60
    assert "30 days" in r.text
    assert "picnic" not in r.text
    assert r.units_dropped > 0


def test_aggressive_selects_half_only_with_a_question():
    opt = TokenOptimizer("aggressive")
    r = opt.optimize(LONG_DOC, question="What is the refund policy?")
    assert r.optimized_tokens <= r.original_tokens * 0.5 + 1
    assert opt.optimize(LONG_DOC).units_dropped == 0


def test_selection_never_drops_code_blocks():
    code = "```\nSELECT * FROM refunds WHERE days <= 30;\n```"
    r = TokenOptimizer("balanced").optimize(
        f"{LONG_DOC}\n\n{code}", question="refunds", max_tokens=40
    )
    assert code in r.text


def test_documents_drop_irrelevant_docs_and_keep_labels():
    docs = [
        "The picnic is in July. Bring sunscreen and snacks for everyone attending.",
        "Refunds: returns are accepted within 30 days with a receipt. Refunds take 5 days.",
        "Parking is free for employees in lot B. Visitors must register at reception.",
    ]
    r = TokenOptimizer("balanced").optimize_documents(
        docs, question="How do refunds work?", target_ratio=0.5
    )
    assert "[Doc 2]:" in r.text and "30 days" in r.text and "5 days" in r.text
    assert "picnic" not in r.text
    assert "[Doc 3]" not in r.text  # budget left over is not spent on irrelevant chunks


# ---------------------------------------------------------------- facts & counting


def test_extract_and_missing_facts():
    text = "Set MAX_RETRIES to 5 in config.yaml, see https://docs.x.io, call parseJSON()."
    facts = extract_facts(text)
    assert {"MAX_RETRIES", "5", "config.yaml", "https://docs.x.io", "parseJSON"} <= facts
    assert missing_facts(text, "Set retries in the config.") == sorted(facts)


def test_heuristic_counter_used_without_tiktoken():
    opt_mod._get_encoder.cache_clear()
    try:
        with patch.dict("sys.modules", {"tiktoken": None}):
            opt_mod._get_encoder.cache_clear()
            assert opt_mod.token_counter_name() == "heuristic"
            assert 8 <= count_tokens("This is a test sentence with ten words in it") <= 14
    finally:
        opt_mod._get_encoder.cache_clear()


# ---------------------------------------------------------------- LLM guardrail


@pytest.fixture
def processor():
    return TextProcessor(PipelineConfig(remote_provider="ollama", compression_strategy="auto"))


VERBOSE = (
    "I would like you to write a Python function called parse_rows that reads data.csv, "
    "skips the first 2 rows, and returns at most 100 records as dictionaries. "
) * 3


def test_llm_rewrite_rejected_when_it_drops_a_fact(processor):
    bad = "Write a Python function that reads a CSV and returns records."
    with patch.object(processor, "_ollama_generate_with_fallback", return_value=(bad, "m")):
        out = processor.compress_prompt(VERBOSE)
    assert out["method"].startswith("optimizer/")
    assert "parse_rows" in out["compressed_prompt"]


def test_llm_rewrite_accepted_when_shorter_and_faithful(processor):
    good = (
        "Write Python parse_rows: read data.csv, skip first 2 rows, return <=100 records as dicts."
    )
    with patch.object(processor, "_ollama_generate_with_fallback", return_value=(good, "m")):
        out = processor.compress_prompt(VERBOSE)
    assert out["method"] == "llm/m"
    assert out["compressed_prompt"] == good
    assert out["original_tokens"] == count_tokens(VERBOSE)


def test_deterministic_strategy_never_calls_llm():
    tp = TextProcessor(
        PipelineConfig(remote_provider="ollama", compression_strategy="deterministic")
    )
    with patch.object(tp, "_ollama_generate_with_fallback") as llm:
        tp.compress_prompt(VERBOSE)
        tp.compress(VERBOSE * 5)
    llm.assert_not_called()


# ---------------------------------------------------------------- prompt structure


def test_pleasantry_sentences_removed_but_content_kept():
    text = "Hi there! I hope you're doing well.\nBuild a CLI in Go. Thanks — also add tests.\nThank you so much in advance!"
    out = optimize(text).text
    assert "Hi there" not in out and "doing well" not in out and "in advance" not in out
    assert "Build a CLI in Go." in out
    assert "Thanks — also add tests." in out  # has content, so it's not a pure pleasantry


def test_aggressive_never_drops_the_ask():
    text = (
        "I'm working on a side project and would love some input on it. "
        "It has been a long journey so far and I learned a lot along the way. "
        "Act as an expert engineer. Build a REST API in FastAPI.\n"
        "- JWT authentication\n- Rate limiting at 100 requests per minute\n- PostgreSQL storage"
    )
    out = TokenOptimizer("aggressive").optimize(text).text
    assert "Build a REST API in FastAPI." in out


EMAIL = (
    "Hi team,\n\nI hope this email finds you well. I just wanted to quickly reach out and touch base "
    "regarding the upcoming product launch that we have scheduled for March 15. As you may already "
    "know, we are planning on releasing version 3.2 of the mobile app, and I think that it would be "
    "really great if everyone could please take a moment to review the release checklist before "
    "Friday. Basically, what we need to do is make sure that all of the critical bugs are fixed, and "
    "in addition to that, we also need to make sure that the documentation has been updated. Please "
    "don't hesitate to let me know if you have any questions or concerns whatsoever.\n\n"
    "Thank you so much for your time and consideration!\n\nBest regards,\nPriya"
)


@pytest.mark.parametrize("level", ["balanced", "aggressive"])
def test_everyday_email_loses_courtesy_not_content(level):
    r = TokenOptimizer(level).optimize(EMAIL)
    assert r.optimized_tokens <= r.original_tokens * 0.5
    for fact in ("March 15", "3.2", "Friday", "checklist", "bugs", "documentation", "Priya"):
        assert fact in r.text
    assert "and everyone should review" in r.text
    for filler in ("finds you well", "hesitate", "Thank you", "As you may"):
        assert filler not in r.text


INTERVIEW = (
    '"Hello! I would really appreciate it if you could please take a moment to carefully read all '
    "of the following instructions and act as an extraordinarily curious investigative journalist "
    "and business consultant all rolled into one persona. Your primary, overarching, and most "
    "critical objective in this specific interaction is to thoroughly interrogate me before you "
    "even think about attempting to solve my problem or offer any form of advice whatsoever.\n"
    "Please make sure that you do NOT, under any circumstances, provide me with a final answer. "
    "Instead, you must strictly adhere to the following rules:\n\n"
    "1. Ask me exactly 7 questions.\n2. Question 1 must target my true hidden motive.\n\n"
    "Furthermore, ensure that your tone is sharp. After I reply, you are required to grill me one "
    "additional time on the vaguest answer, and only then deliver an action plan as a Markdown "
    "checklist. Please acknowledge that you understand these instructions by immediately asking "
    'the 7 questions based on this topic: I want to launch a side hustle."'
)


@pytest.mark.parametrize("level", ["balanced", "aggressive"])
def test_long_prompt_keeps_every_instruction(level):
    r = TokenOptimizer(level).optimize(INTERVIEW)
    assert r.units_dropped == 0 and r.optimized_tokens <= r.original_tokens * 0.75
    assert r.text.startswith("Act as")
    for part in (
        "investigative journalist",
        "business consultant",
        "interrogate me before you solve my problem",
        "do NOT provide me with",
        "follow these rules:",
        "1. Ask me exactly 7 questions.",
        "2. Question 1 must target my true hidden motive.",
        "you must grill me once more",
        "only then deliver",
        "Markdown checklist",
        "Start by asking",
        "based on this topic: I want to launch",
        "side hustle.",
    ):
        assert part in r.text, part


def test_aggressive_never_empties_a_short_message():
    out = (
        TokenOptimizer("aggressive")
        .optimize(
            "hello how are you i want to build a website for my business can you help me please"
        )
        .text
    )
    assert "build website for my business" in out


@pytest.mark.parametrize(
    "line",
    ["The Who played live.", "It is not very fast.", "Sort it from a to z.", "Use vitamin A."],
)
def test_aggressive_keeps_names_negation_and_letters(line):
    assert TokenOptimizer("aggressive").optimize(line).text == line


@pytest.mark.parametrize(
    "text, want",
    [
        ("hEEEEEEEEEEEEEEEEEEEEEEEKLLLLLLLLLLLLLLLOOOOOOOOOOOOOOOOOOOOO", "hEEKLLOO"),
        ("HELLLLLOOOOOO world is the program", "HELLO world is the program"),
        ("This is soooooo slow!!!!!!", "This is so slow!"),
        ("Make it cooooool and hmmmmm", "Make it cool and hmm"),
        ("Pleaseeeee fix the login bug", "Fix the login bug"),
    ],
)
def test_stretched_words_shrink(text, want):
    assert TokenOptimizer("balanced").optimize(text).text == want
    assert TokenOptimizer("lossless").optimize(text).text == text


@pytest.mark.parametrize(
    "text",
    [
        "Add an AAAA record for the site",
        "Mask it as xxxxxxxx in the output",
        "Find GATTTTACA in the sequence",
        "The key is abcddddd9f and sk-aaaabbbb",
        "Use `heeeeello` as the name",
        "Open www.fooooo.com/aaaab",
    ],
)
def test_stretch_rule_leaves_data_alone(text):
    assert TokenOptimizer("balanced").optimize(text).text == text


def test_hello_world_is_not_a_greeting():
    assert "Hello world" in TokenOptimizer("balanced").optimize("Hello world is the program.").text


def test_log_summary_keeps_ranges_of_varying_fields():
    out = optimize(f"```\n{LOGS}\n```").text
    marker = next(line for line in out.splitlines() if "similar lines" in line)
    assert "id=1001" in marker and "1028" in marker
    assert "worker-0" in marker


# ---------------------------------------------------------------- filler phrases

from latent_gate.optimizer import strip_filler_phrases  # noqa: E402


@pytest.mark.parametrize(
    "before,after",
    [
        (
            "Could you please, if at all possible, kindly explain to me in great detail "
            "what the main differences are between TCP and UDP protocols?",
            "Explain in detail the main differences between TCP and UDP protocols?",
        ),
        (
            "I'm working on a project and I would really appreciate your help with it.",
            "I'm working on a project.",
        ),
        ("Please make sure the code is clean.", "Make sure the code is clean."),
        ("- please add unit tests", "- Add unit tests"),
        (
            "I would like you to write a Python script in order to parse logs, thanks!",
            "Write a Python script to parse logs",
        ),
        ("Can you review this? It is slow.", "Review this? It is slow."),
    ],
)
def test_filler_removed(before, after):
    assert strip_filler_phrases(before) == after


@pytest.mark.parametrize(
    "text",
    [
        "Use caching if possible.",  # a real soft preference
        "Compute the derivative with respect to x.",  # precise math phrasing
        "Write an email that says thank you.",  # "thank you" is the content
        "Explain what the problem is.",
        "Only return JSON, exactly 3 keys, step by step.",
        "Copy the .env file to port :8080 now.",
        "Tell me if you can reproduce it.",
        "    indented line keeps its leading spaces",
    ],
)
def test_filler_leaves_meaningful_text_alone(text):
    assert strip_filler_phrases(text) == text


def test_filler_never_touches_protected_spans():
    text = 'Could you please run `please --kindly` and match "could you please"?'
    out = optimize(text).text
    assert "`please --kindly`" in out and '"could you please"' in out
    assert out.startswith("Run ")


# ---------------------------------------------------------------- nothing lost silently


def _log(i, rest):
    return f"2026-10-08 09:{i // 60:02d}:{i % 60:02d} {rest}"


@pytest.mark.parametrize("fmt", ['reason="{}"', "GET https://x.io/{} failed", "reason='{}'"])
def test_different_quoted_errors_and_urls_are_never_folded_together(fmt):
    errors = ["disk-full", "refused", "oom", "denied", "checksum", "disk-full"]
    out = optimize("\n".join(_log(i, "ERROR " + fmt.format(e)) for i, e in enumerate(errors))).text
    assert all(e in out for e in errors)


def test_same_shaped_quoted_log_lines_still_fold():
    r = optimize("\n".join(_log(i, f'ERROR job {i} failed: reason="timeout"') for i in range(50)))
    assert "48 similar lines" in r.text and "\ue000" not in r.text


def test_rare_value_keeps_its_line_and_is_counted():
    status = {150: 500, 200: 500, 210: 503}
    lines = [_log(i, f"INFO GET /o/{1000 + i} status={status.get(i, 200)}") for i in range(300)]
    r = optimize("\n".join(lines))
    assert lines[150] in r.text and lines[210] in r.text
    assert "status=200×58/500×1" in r.text  # the second 500 is counted, not hidden
    assert r.savings_pct > 90


def test_log_wording_is_never_polished():
    text = "[10.30 17:15:42] QQ.exe error : please retry the request."
    assert optimize(text).text == text


def test_clock_rollover_is_not_a_rare_value():
    r = optimize("\n".join(_log(i, f"INFO tick {i}") for i in range(50, 65)))
    assert len(r.text.splitlines()) == 3


@pytest.mark.parametrize("level", ["lossless", "balanced"])
@pytest.mark.parametrize(
    "text",
    [
        "SEP = 'a    b'\nMSG = 'could you please wait'",
        "```\nx1 = f(1)\nx2 = f(2)\nx3 = f(3)\n```",
        "```python\ns = '''a\n\n\n\nb   \n'''\n```",
        "id\tname\tcity\n1\t\tPune",  # an empty TSV cell
    ],
)
def test_pasted_code_and_tables_unchanged(text, level):
    assert optimize(text, level=level).text == text


def test_lossless_keeps_column_alignment():
    text = "NAME    READY   STATUS\nweb-1   1/1     Running"
    assert optimize(text, level="lossless").text == text


def test_repeated_code_paragraph_is_kept():
    block = "    if x is None:\n        raise ValueError(x, y, z, 1)"
    text = f"def a(x):\n\n{block}\n\ndef b(x):\n\n{block}"
    assert optimize(text, level="lossless").text == text


def test_source_files_are_untouched_unless_selecting():
    text = "# please keep  this\nkey: |\n  Please run.\n\n\n\n  Thanks!\n"
    for level in ("lossless", "balanced"):
        assert TokenOptimizer(level).optimize(text, source=True).text == text


# ---------------------------------------------------------------- interleaved logs


def _mixed(n=300):
    kinds = ["INFO start job {}", "DEBUG poll job {}", "INFO done job {}"]
    return [_log(i, kinds[i % 3].format(1000 + i)) for i in range(n)]


def test_interleaved_messages_fold_and_every_kind_survives():
    lines = _mixed()
    lines[100] = _log(100, "ERROR job 1100 lost its lease")
    r = optimize("\n".join(lines))
    assert r.savings_pct > 90
    assert all(line in r.text for line in lines[:3] + [lines[100]])
    assert "99 similar lines mixed in until 2026-10-08 09:04:57" in r.text


def test_line_with_an_id_from_the_question_is_kept():
    lines = _mixed()
    assert lines[200] not in optimize("\n".join(lines)).text
    for text in ("\n".join(lines), "```log\n" + "\n".join(lines) + "\n```"):
        assert lines[200] in optimize(text, question="What happened to job 1200?").text


def test_long_logs_restart_folding_each_window():
    lines = _mixed(1200)
    assert lines[501] in optimize("\n".join(lines)).text


def test_json_log_lines_fold():
    text = "\n".join(
        f'{{"ts":"2026-10-08T09:00:{i % 60:02d}Z","level":"info","msg":"done","id":{i}}}'
        for i in range(100)
    )
    r = optimize(text)
    assert r.savings_pct > 90 and "\ue000" not in r.text


def test_dated_csv_rows_are_data_not_logs():
    text = "\n".join(f"2026-10-{i:02d},Pune,{i * 3}" for i in range(1, 29))
    assert optimize(text).text == text


def test_repeat_counts_survive_folding():
    lines = [ln for i in range(10) for ln in [_log(i, f"INFO tick {i}")] * 3]
    assert "8 similar" not in optimize("\n".join(lines)).text
    assert "24 similar lines" in optimize("\n".join(lines)).text  # 8 folded lines x3
