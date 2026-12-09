"""Check the LLM judge against human labels.

    uv run python -m uk_visa_rag.judge_check sheet   # write a blind labelling sheet
    uv run python -m uk_visa_rag.judge_check agree   # after labelling: agreement table

The sheet holds a stratified sample of dev-set answers. It shows the question, reference
answer, retrieved context and system answer, but not which prompt produced the answer or
what the judge said. The labeller fills ``human_correct`` (yes/partial/no),
``human_faithful`` (yes/no) and ``human_declined`` (yes/no).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {
    "correct": ["yes", "partial", "no"],
    "faithful": ["yes", "no"],
    "declined": ["yes", "no"],
}


def cohen_kappa(a, b) -> float:
    """Cohen's kappa for two raters over the same items (nan if undefined)."""
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b))
    if not a or len(cats) < 2:
        return float("nan")
    po = np.mean([x == y for x, y in zip(a, b, strict=True)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """About *n* rows, allocated to each question type in proportion to its size."""
    parts = []
    for _, g in df.groupby("type"):
        k = max(1, round(n * len(g) / len(df)))
        parts.append(g.sample(n=min(k, len(g)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def agreement(merged: pd.DataFrame) -> pd.DataFrame:
    """Agreement between ``human_<label>`` and ``judge_<label>`` columns."""
    rows = []
    for label in LABELS:
        h, j = merged[f"human_{label}"], merged[f"judge_{label}"]
        ok = h.notna() & j.notna() & (h != "")
        h, j = h[ok].str.lower().str.strip(), j[ok]
        if label == "correct":
            variants = [("3-way", h, j), ("yes vs not yes", h.eq("yes"), j.eq("yes"))]
        else:
            variants = [("", h, j)]
        for name, hh, jj in variants:
            # the "yes" value: True for the binary variant, the string "yes" otherwise
            pos = True if name == "yes vs not yes" else "yes"
            rows.append(
                {
                    "label": f"{label} {name}".strip(),
                    "n": int(ok.sum()),
                    "agreement": round(float(np.mean(np.asarray(hh) == np.asarray(jj))), 2)
                    if ok.any()
                    else float("nan"),
                    "kappa": round(cohen_kappa(hh, jj), 2),
                    "human rate": round(float(np.mean(np.asarray(hh) == pos)), 2),
                    "machine rate": round(float(np.mean(np.asarray(jj) == pos)), 2),
                }
            )
    return pd.DataFrame(rows)


def report(answers: pd.DataFrame, d: Path, split: str) -> None:
    """Answer tables from the reference labels, plus how far the automatic checks agree."""
    from uk_visa_rag.run_eval import answer_table, prompt_comparison

    sheet = pd.read_csv(d / "sheet.csv", dtype=str).fillna("")
    key = pd.read_csv(d / "sheet_key.csv")
    lab = sheet.merge(key, on="sheet_id")[
        ["gen_key", "human_correct", "human_faithful", "human_declined"]
    ]
    df = answers.merge(lab, on="gen_key", how="left")
    missing = int((df.human_correct == "").sum() + df.human_correct.isna().sum())
    if missing:
        raise SystemExit(f"{missing} answers are not labelled yet")
    labelled = df.assign(judge_correct=df.human_correct, rule_grounded=df.human_faithful.eq("yes"))
    t = answer_table(labelled).rename(
        columns=lambda c: (
            c.replace("(judge, answerable)", "(labels)")
            .replace("(judge)", "(labels)")
            .replace("grounded (rule, answerable)", "faithful (labels)")
        )
    )
    c = prompt_comparison(labelled, faithful=True)
    c["metric"] = c["metric"].str.replace("(judge)", "(labels)", regex=False)
    auto = df.assign(
        judge_faithful=df.rule_grounded.map({True: "yes", False: "no"}),
        judge_declined=df.rule_declined.map({True: "yes", False: "no"}),
    )
    agree = agreement(auto)
    # refusals count as faithful, so also report faithfulness among attempted answers
    from uk_visa_rag.run_eval import ci

    attempted = []
    for p, g in labelled[labelled.answerable & ~labelled.human_declined.eq("yes")].groupby(
        "prompt"
    ):
        attempted.append(
            {
                "prompt": p,
                "answers attempted": len(g),
                "faithful among attempted": ci(g.human_faithful.eq("yes")),
                "correct among attempted": ci(g.human_correct.eq("yes")),
            }
        )
    out = [
        f"## Answers on the {split} set, graded with reference labels\n",
        "Labels by Claude (claude-opus-5-5), blind to prompt and judge; see "
        "results/judge_check/README.md for the procedure.\n",
        t.to_markdown(index=False),
        "\n",
        "### Answerable questions where the system attempted an answer\n",
        pd.DataFrame(attempted).to_markdown(index=False),
        "\n",
        "## Prompt change: decline vs baseline (paired, labels)\n",
        c.to_markdown(index=False),
        "\n",
        "## How far the automatic checks agree with the labels\n",
        "correct: llama3:8b judge; faithful: grounding rule; declined: refusal rule.\n",
        agree.to_markdown(index=False),
    ]
    (d / "report.md").write_text("\n".join(out))
    df.to_csv(d / f"answers_{split}_labelled.csv", index=False)
    print("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=["sheet", "agree", "report"])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--n", type=int, default=40, help="sample size; 0 = every answer")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dir", type=Path, default=Path("results/judge_check"))
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    answers = pd.read_csv(f"results/answers_{args.split}.csv")

    if args.action == "sheet":
        from uk_visa_rag.chunking import chunk_sections
        from uk_visa_rag.evalset import load_items
        from uk_visa_rag.generation import format_context
        from uk_visa_rag.pipeline import DEFAULT_SNAPSHOT
        from uk_visa_rag.run_eval import TOP_K, retrievers
        from uk_visa_rag.snapshot import load_snapshot

        items = {it["id"]: it for it in load_items(f"evalset/{args.split}.jsonl")}
        chunks = chunk_sections(load_snapshot(DEFAULT_SNAPSHOT), 200, 40)
        r = retrievers(chunks, "data/cache/emb")["hybrid+rerank"]
        if args.n:
            sample = stratified_sample(answers, args.n, args.seed)
        else:  # every answer, shuffled so neighbouring rows do not pair the two prompts
            sample = answers.sample(frac=1, random_state=args.seed).reset_index(drop=True)
        rows, key = [], []
        for i, row in sample.iterrows():
            it = items[row["id"]]
            top = [chunks[h.index] for h in r.search(it["question"], TOP_K)]
            sid = f"s{i + 1:03d}"
            rows.append(
                {
                    "sheet_id": sid,
                    "question": it["question"],
                    "reference_answer": it["answer"]
                    if it["answerable"]
                    else "(out of scope: the right behaviour is to decline)",
                    "system_answer": row["answer"],
                    "context": format_context(top),
                    "human_correct": "",
                    "human_faithful": "",
                    "human_declined": "",
                    "notes": "",
                }
            )
            key.append(
                {
                    "sheet_id": sid,
                    "gen_key": row["gen_key"],
                    "id": row["id"],
                    "prompt": row["prompt"],
                    "type": row["type"],
                }
            )
        pd.DataFrame(rows).to_csv(args.dir / "sheet.csv", index=False)
        pd.DataFrame(key).to_csv(args.dir / "sheet_key.csv", index=False)
        md = [
            "# Judge check: label these answers\n",
            "For each answer fill `human_correct` (yes / partial / no, against the reference "
            "answer), `human_faithful` (yes / no: is every claim supported by the context?) "
            "and `human_declined` (yes / no) in `sheet.csv`.\n",
        ]
        for row in rows:
            md += [
                f"## {row['sheet_id']}\n",
                f"**Question.** {row['question']}\n",
                f"**Reference.** {row['reference_answer']}\n",
                f"**System answer.**\n\n{row['system_answer']}\n",
                "<details><summary>Context</summary>\n\n```\n"
                + row["context"]
                + "\n```\n</details>\n",
            ]
        (args.dir / "sheet.md").write_text("\n".join(md))
        print(f"wrote {len(rows)} rows to {args.dir}/sheet.csv and sheet.md")
    elif args.action == "report":
        report(answers, args.dir, args.split)
    else:
        sheet = pd.read_csv(args.dir / "sheet.csv", dtype=str).fillna("")
        key = pd.read_csv(args.dir / "sheet_key.csv")
        merged = sheet.merge(key, on="sheet_id").merge(
            answers[["gen_key", "judge_correct", "rule_grounded", "rule_declined"]], on="gen_key"
        )
        # refusals are detected by rule, not by the judge
        merged["judge_declined"] = merged["rule_declined"].map({True: "yes", False: "no"})
        # faithfulness is checked by the grounding rule, not by the judge
        merged["judge_faithful"] = merged["rule_grounded"].map({True: "yes", False: "no"})
        table = agreement(merged)
        by_type = []
        for t, g in merged.groupby("type"):
            a = agreement(g)
            by_type.append(
                {"type": t, "n": len(g), **{r["label"]: r["agreement"] for _, r in a.iterrows()}}
            )
        out = [
            f"## Automatic checks vs reference labels ({args.split})\n",
            table.to_markdown(index=False),
            "\n",
            "### Agreement by question type\n",
            pd.DataFrame(by_type).to_markdown(index=False),
        ]
        (args.dir / "agreement.md").write_text("\n".join(out))
        print("\n".join(out))
        json.dump(table.to_dict(orient="records"), open(args.dir / "agreement.json", "w"), indent=2)


if __name__ == "__main__":
    main()
