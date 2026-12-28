"""
Run LatentGate on public datasets.

  logs  Loghub (16 real systems, 2,000 lines each): tokens saved, the share of the dataset's
        own labelled event types still visible, and the share of distinct long numbers kept.
        Log folding was tuned on TUNED; the other 8 systems are the fair test.
  qa    HotpotQA (distractor) and MeetingBank-QA: does a model still answer correctly from
        the reduced context? Scored with the standard SQuAD exact-match and F1.

Baselines spend the same token budget: `truncate` (keep the start) and `random` (random
sentences). `none` gives no context, showing what the model already knows.
Questions are the first N rows of each split; nothing is hand-picked.

    python scripts/public_benchmark.py logs
    python scripts/public_benchmark.py qa --dataset hotpot --n 200 --model qwen2:7b

`qa` needs Ollama, except with `--model none`, which only measures how often the answer
survives in the reduced context. Data is cached in --data (about 14 MB in total).
"""

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import statistics
import string
import time
from pathlib import Path

import requests

from latent_gate.optimizer import TokenOptimizer, _split_sentences, count_tokens

LOGHUB = "https://raw.githubusercontent.com/logpai/loghub/master/{0}/{0}_2k.log{1}"
SYSTEMS = (
    "Android Apache BGL HDFS HPC Hadoop HealthApp Linux Mac OpenSSH OpenStack Proxifier "
    "Spark Thunderbird Windows Zookeeper"
).split()
TUNED = set(SYSTEMS[::2])  # every other name, so nobody picked the easy ones
HF_ROWS = "https://datasets-server.huggingface.co/rows"
HF = {
    "hotpot": {"dataset": "hotpotqa/hotpot_qa", "config": "distractor", "split": "validation"},
    "meetingbank": {
        "dataset": "microsoft/MeetingBank-QA-Summary",
        "config": "default",
        "split": "test",
    },
}


def cached(path: Path, url: str, **params) -> str:
    if not path.exists():
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_text(encoding="utf-8", errors="replace")


def rows(data: Path, name: str, n: int) -> list:
    out = []
    for offset in range(0, n, 100):
        page = cached(
            data / f"{name}-{offset}.json", HF_ROWS, **HF[name], offset=offset, length=100
        )
        out += [r["row"] for r in json.loads(page)["rows"]]
    return out[:n]


# ---------------------------------------------------------------- logs


def bench_logs(data: Path) -> dict:
    result = []
    for name in SYSTEMS:
        text = cached(data / f"{name}.log", LOGHUB.format(name, ""))
        labels = cached(data / f"{name}.csv", LOGHUB.format(name, "_structured.csv"))
        lines = text.splitlines()
        events = [r["EventId"] for r in csv.DictReader(labels.splitlines())]
        assert len(lines) == len(events), name

        def visible(output: str) -> float:
            # whole lines only, ignoring space runs and the "[×3]" repeat marker
            kept = {" ".join(re.sub(r" \[×\d+\]$", "", ln).split()) for ln in output.splitlines()}
            seen = {e for ln, e in zip(lines, events) if " ".join(ln.split()) in kept}
            return 100 * len(seen) / len(set(events))

        start = time.perf_counter()
        r = TokenOptimizer("balanced").optimize(text)
        ms = (time.perf_counter() - start) * 1000
        head = text[: int(len(text) * r.optimized_tokens / r.original_tokens)]
        result.append(
            {
                "system": name,
                "held_out": name not in TUNED,
                "tokens": r.original_tokens,
                "saved_pct": round(r.savings_pct, 1),
                "events_visible_pct": round(visible(r.text), 1),
                "truncate_events_visible_pct": round(visible(head), 1),
                "numbers_kept_pct": round(numbers_kept(text, r.text), 1),
                "ms": round(ms),
            }
        )
    return {
        "systems": result,
        "held_out": summarize([r for r in result if r["held_out"]]),
        "all": summarize(result),
    }


def numbers_kept(before: str, after: str) -> float:
    numbers = set(re.findall(r"\d{3,}", before))
    return 100 * len(numbers & set(re.findall(r"\d{3,}", after))) / max(len(numbers), 1)


def summarize(result: list) -> dict:
    total = sum(r["tokens"] for r in result)
    return {
        "total_tokens": total,
        "saved_pct": round(sum(r["tokens"] * r["saved_pct"] for r in result) / total, 1),
        "median_saved_pct": statistics.median(r["saved_pct"] for r in result),
        "mean_events_visible_pct": round(
            statistics.mean(r["events_visible_pct"] for r in result), 1
        ),
        "mean_numbers_kept_pct": round(statistics.mean(r["numbers_kept_pct"] for r in result), 1),
        "mean_truncate_events_visible_pct": round(
            statistics.mean(r["truncate_events_visible_pct"] for r in result), 1
        ),
    }


# ---------------------------------------------------------------- question answering


def questions(data: Path, name: str, n: int) -> list:
    """[(documents, question, answer)] for the first n questions of the split."""
    if name == "hotpot":
        return [
            (
                [
                    f"{t}: {''.join(s)}"
                    for t, s in zip(r["context"]["title"], r["context"]["sentences"])
                ],
                r["question"],
                r["answer"],
            )
            for r in rows(data, name, n)
        ]
    out = []
    for r in rows(data, name, min(n, 100)):
        qa = r["QA_pairs"]
        qa = json.loads(qa) if isinstance(qa, str) else qa
        out += [([r["prompt"]], q["question"], q["answer"]) for q in qa]
    return out[:n]


def fill(sentences: list, order: list, budget: int) -> str:
    keep, used = set(), 0
    for i in order:
        cost = count_tokens(sentences[i]) + 1
        if used + cost <= budget:
            keep.add(i)
            used += cost
    return " ".join(sentences[i] for i in sorted(keep))


def contexts(docs: list, question: str, seed: int, ratios) -> dict:
    full = "\n\n".join(f"[Doc {i + 1}]: {d}" for i, d in enumerate(docs))
    sentences = [s for line in full.splitlines() for s in _split_sentences(line) if s.strip()]
    shuffled = random.Random(seed).sample(range(len(sentences)), len(sentences))
    out = {"none": "", "full": full}
    for ratio in ratios:
        budget = int(count_tokens(full) * ratio)
        pct = round(ratio * 100)
        r = TokenOptimizer("balanced").optimize_documents(
            docs, question=question, target_ratio=ratio
        )
        out[f"latentgate@{pct}"] = r.text
        out[f"truncate@{pct}"] = fill(sentences, list(range(len(sentences))), budget)
        out[f"random@{pct}"] = fill(sentences, shuffled, budget)
    return out


def normalize(s: str) -> list:
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def score(prediction: str, gold: str) -> tuple:
    """(exact match, F1), as in the SQuAD evaluation script; yes/no must match exactly."""
    p, g = normalize(prediction), normalize(gold)
    em = float(p == g)
    if g in (["yes"], ["no"]) or p in (["yes"], ["no"]):
        return em, em
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    return em, 2 * common / (len(p) + len(g)) if common else 0.0


def cached_ask(data: Path, model: str, context: str, question: str, ctx: int) -> str:
    """`ask`, with answers saved to disk so an interrupted run can resume."""
    key = hashlib.sha256(json.dumps([model, context, question, ctx]).encode()).hexdigest()
    path = data / "answers" / f"{key}.txt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(ask(model, context, question, ctx), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def ask(model: str, context: str, question: str, ctx: int = 4096) -> str:
    prompt = (
        (f"Context:\n{context}\n\n" if context else "")
        + "Answer the question with only the short answer (a few words, or yes/no). "
        + f"No explanation.\nQuestion: {question}\nAnswer:"
    )
    r = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": 40, "num_ctx": ctx},
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["response"].strip()


def bench_qa(data: Path, name: str, n: int, model: str, ratios, ctx: int) -> dict:
    scores = collections.defaultdict(list)
    # Drop inputs the model's window can't hold: Ollama would silently cut the `full` arm
    items = [q for q in questions(data, name, n) if sum(map(count_tokens, q[0])) < ctx * 0.85]
    for i, (docs, question, answer) in enumerate(items):
        for arm, context in contexts(docs, question, i, ratios).items():
            em, f1 = (
                (0.0, 0.0)
                if model == "none"
                else score(cached_ask(data, model, context, question, ctx), answer)
            )
            gold = " ".join(normalize(answer))
            found = None if gold in ("yes", "no") else gold in " ".join(normalize(context))
            scores[arm].append((em, f1, count_tokens(context), found))
        if (i + 1) % 10 == 0:
            f1 = {a: round(100 * statistics.mean(x[1] for x in v), 1) for a, v in scores.items()}
            print(i + 1, f1, flush=True)

    full = scores["full"]
    out = {"dataset": name, "model": model, "questions": len(full), "arms": {}}
    rng = random.Random(0)
    for arm, v in scores.items():
        diff = [a[1] - b[1] for a, b in zip(v, full)]
        boot = sorted(statistics.mean(rng.choices(diff, k=len(diff))) for _ in range(2000))
        out["arms"][arm] = {
            "f1": round(100 * statistics.mean(x[1] for x in v), 1),
            "em": round(100 * statistics.mean(x[0] for x in v), 1),
            "tokens_pct_of_full": round(100 * sum(x[2] for x in v) / sum(x[2] for x in full), 1),
            "answer_in_context_pct": round(
                100 * statistics.mean(x[3] for x in v if x[3] is not None), 1
            ),
            "f1_vs_full_95ci": [round(100 * boot[49], 1), round(100 * boot[1949], 1)],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="LatentGate on public benchmarks")
    ap.add_argument("task", choices=["logs", "qa"])
    ap.add_argument("--dataset", choices=sorted(HF), default="hotpot")
    ap.add_argument("--n", type=int, default=200, help="number of questions")
    ap.add_argument("--model", default="qwen2:7b", help="Ollama model, or none to skip answering")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.33])
    ap.add_argument("--ctx", type=int, default=4096, help="model context window")
    ap.add_argument("--data", type=Path, default=Path(".benchmark_data"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    if args.task == "logs":
        report = bench_logs(args.data)
    else:
        report = bench_qa(args.data, args.dataset, args.n, args.model, args.ratios, args.ctx)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
