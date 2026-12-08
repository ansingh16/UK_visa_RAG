import pandas as pd

from uk_visa_rag.run_eval import answer_table, ci, prompt_comparison


def _df():
    rows = []
    for i in range(6):
        answerable = i < 4
        for p in ("baseline", "decline"):
            rows.append(
                {
                    "id": f"q{i}",
                    "type": "numeric" if answerable else "out_of_scope",
                    "answerable": answerable,
                    "prompt": p,
                    # decline prompt: declines both out-of-scope items and one answerable item
                    "rule_declined": (p == "decline") and (not answerable or i == 0),
                    "cites_gold": True if answerable else None,
                    "judge_correct": "yes" if answerable and i != 0 else "no",
                    "judge_faithful": "yes",
                    "judge_declined": "no",
                }
            )
    return pd.DataFrame(rows)


def test_ci_handles_empty():
    assert ci([]) == "n/a"
    assert ci([1, 1]).startswith("1.00")


def test_answer_table_rates():
    t = answer_table(_df()).set_index("prompt")
    assert t.loc["decline", "declines out-of-scope (rule)"].startswith("1.00")
    assert t.loc["baseline", "declines out-of-scope (rule)"].startswith("0.00")
    assert t.loc["decline", "wrongly declines answerable (rule)"].startswith("0.25")
    assert t.loc["baseline", "correct (judge, answerable)"].startswith("0.75")


def test_prompt_comparison_is_paired_by_item():
    c = prompt_comparison(_df())
    oos = c[(c.metric == "declined (rule)") & (c["items"] == "out-of-scope")].iloc[0]
    assert (oos.n, oos.baseline, oos.decline) == (2, 0.0, 1.0)
    ans = c[(c.metric == "declined (rule)") & (c["items"] == "all answerable")].iloc[0]
    assert ans["diff [95% CI]"].startswith("0.25")
