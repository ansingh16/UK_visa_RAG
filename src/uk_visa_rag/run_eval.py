"""Rerun the evaluation and write the results tables.

    uv run python -m uk_visa_rag.run_eval --split dev
    uv run python -m uk_visa_rag.run_eval --split dev --answers      # also generate + judge
    uv run python -m uk_visa_rag.run_eval --split test --answers --confirm-test

Retrieval needs no Ollama. ``--answers`` needs Ollama with the generator and judge
models pulled. Every generation and judgement is cached in ``results/cache`` keyed by
question, configuration and prompt, so a rerun only does missing work. Test-set runs are
appended to ``results/test_runs.log`` so it is visible how often the test set was used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from uk_visa_rag.answer_eval import (
    CORRECT_PROMPT,
    OOS_REFERENCE,
    cites_any,
    declines,
    grounded,
)
from uk_visa_rag.chunking import chunk_sections
from uk_visa_rag.evalset import load_items
from uk_visa_rag.generation import PROMPTS, build_prompt, format_context
from uk_visa_rag.metrics import bootstrap_ci, evidence_spans, paired_test, score_ranking
from uk_visa_rag.pipeline import DEFAULT_SNAPSHOT
from uk_visa_rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever
from uk_visa_rag.snapshot import load_snapshot

SNAPSHOT_ID = "2026-12-08"
TOP_K = 5


def retrievers(chunks, cache_dir):
    bm = BM25Retriever(chunks)
    de = DenseRetriever(chunks, cache_dir=cache_dir)
    hy = HybridRetriever(bm, de)
    rr = RerankRetriever(hy, depth=20)
    return {
        "bm25": bm,
        "dense": de,
        "hybrid": hy,
        "bm25+rerank": RerankRetriever(bm, depth=20, score_pairs=rr.score_pairs),
        "hybrid+rerank": rr,
    }


def fmt(m, lo, hi):
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def ci(x) -> str:
    """Mean and bootstrap interval, or 'n/a' when there are no items."""
    x = pd.Series(x).astype(float)
    return fmt(*bootstrap_ci(x)) if len(x) else "n/a"


def retrieval_eval(items, sections, chunkings, cache_dir):
    texts = {s["section_id"]: s["text"] for s in sections}
    answerable = [it for it in items if it["answerable"]]
    rows, runs = [], {}
    for size, ov in chunkings:
        chunks = chunk_sections(sections, size, ov)
        for name, r in retrievers(chunks, cache_dir).items():
            per_q = []
            for it in answerable:
                ranked = [h.index for h in r.search(it["question"], 10)]
                ev = evidence_spans(it, texts)
                s = score_ranking(chunks, ranked, ev, len(it["evidence"]))
                per_q.append({"id": it["id"], "type": it["type"], **s})
            df = pd.DataFrame(per_q)
            runs[(name, size, ov)] = df
            rows.append(
                {
                    "method": name,
                    "chunks": f"{size}/{ov}",
                    "recall@5": fmt(*bootstrap_ci(df["recall@5"])),
                    "hit@5": fmt(*bootstrap_ci(df["hit@5"])),
                    "mrr@10": fmt(*bootstrap_ci(df["mrr@10"])),
                    **{
                        f"recall@5 {t}": round(g, 2)
                        for t, g in df.groupby("type")["recall@5"].mean().items()
                    },
                }
            )
    return pd.DataFrame(rows), runs


class JsonlCache:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.data[d["key"]] = d

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value: dict):
        value = {"key": key, **value}
        self.data[key] = value
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(value, ensure_ascii=False) + "\n")


def answer_eval(items, sections, method, size, ov, prompts, cache_dir, out_dir, gen, judge):
    """Generate every answer first, then judge them all, so only one model is loaded at a time
    and the two answers to a question are judged back to back (they share the context, which
    comes first in the judge prompt, so Ollama can reuse the cached prefix)."""
    chunks = chunk_sections(sections, size, ov)
    retriever = retrievers(chunks, cache_dir)[method]
    gens = JsonlCache(out_dir / "cache" / "generations.jsonl")
    grades = JsonlCache(out_dir / "cache" / "judgements.jsonl")
    plan = []
    for it in items:
        top = [chunks[h.index] for h in retriever.search(it["question"], TOP_K)]
        for p in prompts:
            prompt = build_prompt(PROMPTS[p], it["question"], top)
            key = hashlib.sha256(f"{gen.model}|{gen.options}|{prompt}".encode()).hexdigest()[:20]
            plan.append((it, top, p, prompt, key))

    for n, (it, _top, p, prompt, key) in enumerate(plan, start=1):
        if gens.get(key) is None:
            t0 = time.time()
            text = gen.generate(prompt)
            gens.put(
                key,
                {
                    "id": it["id"],
                    "prompt": p,
                    "config": f"{method} {size}/{ov}",
                    "answer": text,
                    "seconds": round(time.time() - t0, 1),
                    **gen.last_stats,
                },
            )
            print(f"generated {n}/{len(plan)} {it['id']} {p} {time.time() - t0:.0f}s", flush=True)

    rows = []
    for n, (it, top, p, _prompt, key) in enumerate(plan, start=1):
        g = gens.get(key)
        ref = it["answer"] if it["answerable"] else OOS_REFERENCE
        jkey = hashlib.sha256(
            f"{judge.model}|{judge.options}|{CORRECT_PROMPT}|{key}|{ref}".encode()
        ).hexdigest()[:20]
        j = grades.get(jkey)
        if j is None:
            t0 = time.time()
            j = {
                "id": it["id"],
                "gen_key": key,
                **judge.grade(it["question"], ref, format_context(top), g["answer"]),
            }
            grades.put(jkey, j)
            print(f"judged {n}/{len(plan)} {it['id']} {p} {time.time() - t0:.0f}s", flush=True)
        gold_titles = [
            s["title"]
            for s in sections
            if s["section_id"] in {e["section_id"] for e in it["evidence"]}
        ]
        rows.append(
            {
                "id": it["id"],
                "type": it["type"],
                "answerable": it["answerable"],
                "prompt": p,
                "answer": g["answer"],
                "gen_key": key,
                "rule_declined": declines(g["answer"]),
                "cites_gold": cites_any(g["answer"], gold_titles) if gold_titles else None,
                "judge_correct": j["correct"],
                "rule_grounded": grounded(g["answer"], format_context(top), it["question"]),
            }
        )
    return pd.DataFrame(rows)


def answer_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p, g in df.groupby("prompt"):
        a, o = g[g.answerable], g[~g.answerable]
        rows.append(
            {
                "prompt": p,
                "correct (judge, answerable)": ci(a.judge_correct.eq("yes")),
                "at least partly correct (judge)": ci(a.judge_correct.isin(["yes", "partial"])),
                "grounded (rule, answerable)": ci(a.rule_grounded),
                "cites a gold section": ci(a.cites_gold.astype(bool)),
                "declines out-of-scope (rule)": ci(o.rule_declined),
                "wrongly declines answerable (rule)": ci(a.rule_declined),
            }
        )
    return pd.DataFrame(rows)


def prompt_comparison(
    df: pd.DataFrame, a="baseline", b="decline", faithful: bool = False
) -> pd.DataFrame:
    w = df.pivot_table(
        index=["id", "type", "answerable"],
        columns="prompt",
        values=["judge_correct", "rule_declined", "cites_gold", "rule_grounded"],
        aggfunc="first",
    ).reset_index()
    rows = []
    checks = [
        ("correct (judge)", "judge_correct", lambda s: s.eq("yes"), True),
        ("declined (rule)", "rule_declined", lambda s: s.astype(bool), None),
        ("cites gold section", "cites_gold", lambda s: s.astype(bool), True),
    ]
    if faithful:
        checks.insert(1, ("faithful", "rule_grounded", lambda s: s.astype(bool), True))
    for label, col, f, only_answerable in checks:
        groups = (
            [("all answerable", w[w.answerable])]
            if only_answerable
            else [("out-of-scope", w[~w.answerable]), ("all answerable", w[w.answerable])]
        )
        if only_answerable:
            groups += [(t, g) for t, g in w[w.answerable].groupby("type")]
        for name, g in groups:
            if len(g) == 0:
                continue
            r = paired_test(f(g[(col, a)]).astype(float), f(g[(col, b)]).astype(float))
            rows.append(
                {
                    "metric": label,
                    "items": name,
                    "n": r["n"],
                    a: round(f(g[(col, a)]).mean(), 2),
                    b: round(f(g[(col, b)]).mean(), 2),
                    "diff [95% CI]": fmt(r["diff"], r["lo"], r["hi"]),
                    "p": round(r["p"], 4),
                }
            )
    return pd.DataFrame(rows)


def stratified_items(items: list[dict], n: int, seed: int) -> list[dict]:
    """About *n* items, each type in proportion to its share, in a fixed random order."""
    import random

    rng = random.Random(seed)
    out = []
    types = sorted({it["type"] for it in items})
    for t in types:
        group = [it for it in items if it["type"] == t]
        k = max(1, round(n * len(group) / len(items)))
        out.extend(rng.sample(group, min(k, len(group))))
    return sorted(out, key=lambda it: it["id"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Rerun the evaluation and write results tables.")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--answers", action="store_true", help="also generate and judge answers")
    ap.add_argument("--method", default="hybrid+rerank")
    ap.add_argument("--chunks", default="200/40")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke runs)")
    ap.add_argument(
        "--sample", type=int, default=None, help="stratified subset of N items (dev only)"
    )
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("The test set is scored once, at the end. Pass --confirm-test.")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sections = load_snapshot(DEFAULT_SNAPSHOT)
    items = load_items(Path("evalset") / f"{args.split}.jsonl")[: args.limit]
    if args.sample:
        if args.split == "test":
            raise SystemExit("The test set is always scored in full.")
        items = stratified_items(items, args.sample, seed=11)
    cache = Path("data/cache/emb")
    if args.split == "test":
        with open(out / "test_runs.log", "a") as fh:
            fh.write(
                f"{datetime.now(UTC).isoformat(timespec='seconds')} "
                f"answers={args.answers} method={args.method} chunks={args.chunks}\n"
            )

    chunkings = [(480, 60), (200, 40)]
    table, runs = retrieval_eval(items, sections, chunkings, cache)
    pd.concat([df.assign(method=k[0], chunks=f"{k[1]}/{k[2]}") for k, df in runs.items()]).to_csv(
        out / f"retrieval_{args.split}_per_question.csv", index=False
    )
    md = [
        f"# Results on the {args.split} set (snapshot {SNAPSHOT_ID})\n",
        f"Answerable questions: {sum(it['answerable'] for it in items)}; "
        f"all questions: {len(items)}. Mean [95% bootstrap interval].\n",
        "## Retrieval\n",
        table.to_markdown(index=False),
        "\n",
    ]
    pairs = [
        (("bm25", 480, 60), ("dense", 480, 60)),
        (("bm25", 480, 60), ("hybrid", 480, 60)),
        (("bm25", 200, 40), ("hybrid", 200, 40)),
        (("bm25", 200, 40), ("bm25+rerank", 200, 40)),
        (("bm25+rerank", 200, 40), ("hybrid+rerank", 200, 40)),
    ]
    prow = []
    for a, b in pairs:
        for metric in ("recall@5", "mrr@10"):
            r = paired_test(runs[a][metric], runs[b][metric])
            prow.append(
                {
                    "comparison": f"{b[0]} {b[1]}/{b[2]} vs {a[0]} {a[1]}/{a[2]}",
                    "metric": metric,
                    "diff [95% CI]": fmt(r["diff"], r["lo"], r["hi"]),
                    "p": round(r["p"], 4),
                }
            )
    md += ["## Paired retrieval comparisons\n", pd.DataFrame(prow).to_markdown(index=False), "\n"]

    if args.answers:
        from uk_visa_rag.answer_eval import OllamaJudge
        from uk_visa_rag.generation import OllamaGenerator

        size, ov = map(int, args.chunks.split("/"))
        df = answer_eval(
            items,
            sections,
            args.method,
            size,
            ov,
            ["baseline", "decline"],
            cache,
            out,
            gen := OllamaGenerator(),
            judge := OllamaJudge(),
        )
        df.to_csv(out / f"answers_{args.split}.csv", index=False)
        md += [
            f"## Answers ({args.method}, {args.chunks} chunks, top {TOP_K}, generator "
            f"{gen.model}, judge {judge.model})\n",
            answer_table(df).to_markdown(index=False),
            "\n",
            "## Prompt change: decline vs baseline (paired)\n",
            prompt_comparison(df).to_markdown(index=False),
            "\n",
        ]
    (out / f"summary_{args.split}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
