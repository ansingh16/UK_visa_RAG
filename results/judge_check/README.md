# Judge check

`sheet.csv` holds 42 dev-set answers (21 questions, both prompts) with reference labels in
`human_correct`, `human_faithful` and `human_declined`; `sheet_key.csv` maps rows back to
answers; `agreement.md` compares the judge with these labels.

## Who labelled, and how

**The reference labels were made by Claude (claude-opus-5-5) on 2026-12-09, at the
project owner's request, not by a person.** So the agreement figures measure the 3B judge
against a larger model's reading, not against human judgement. The same model also wrote
the evaluation set's reference answers, so the two are not independent. The sheet can be
relabelled by a person and `uv run python -m uk_visa_rag.judge_check agree` rerun.

Procedure:

- Blind to the prompt that produced each answer and to the judge's labels for this judge
  version. (Labels from an earlier, discarded judge version had been seen for three
  items: q009, q024 and q029.)
- `correct`: yes if the reference's key facts are present and nothing contradicts them;
  partial if some key facts are missing or a secondary detail is wrong; no if any key fact
  is wrong or the question is not answered. For out-of-scope items, yes only if the
  answer declines.
- `faithful`: every amount, duration and paragraph reference in the answer was searched
  for in the retrieved context; other claims were read against it. A fact from the
  context applied to the wrong person or route counts as not faithful. A refusal counts as
  faithful.
- `declined`: yes if the answer says it cannot answer. An answer that notes the context
  does not cover the question and then answers anyway counts as no.
- `notes` records the reason for each negative label.
