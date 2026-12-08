# Evaluation set

130 questions about the UK Immigration Rules, labelled against snapshot **2026-12-08**
(`data/snapshot/rules_2026-12-08.jsonl.gz`). A label is only valid for that snapshot.

| Type | What it tests | Dev | Test |
|---|---|---:|---:|
| `exact_term` | paragraph references and defined terms ("Under SW 4.1. ...") | 9 | 14 |
| `paraphrase` | plain-English questions that share few words with the rule text | 12 | 19 |
| `multi_section` | answers that need two or more sections | 7 | 11 |
| `numeric` | amounts, thresholds, ages and durations | 13 | 19 |
| `out_of_scope` | questions the Rules do not answer; the right behaviour is to decline | 10 | 16 |
| **Total** | | **51** | **79** |

## How the items were made and checked

1. **Drafting.** Claude (claude-opus-5-5) drafted every question and reference answer on
   2026-12-08 while reading the snapshot text, section by section. No question came from
   running the retrievers, so the set was not shaped by what the system gets right.
2. **Evidence check.** Each answerable item names the section(s) and quotes the passage(s)
   that answer it. `uk_visa_rag.evalset.validate` confirms that every quote appears
   verbatim in the named section (whitespace runs count as one space, because table cells
   in the source are split across lines). The reference answer was written from the
   quoted passage and read back against it.
3. **Out-of-scope check.** Each out-of-scope item carries the regex used to search the
   whole snapshot. Items were kept only if no passage answers them; passing mentions are
   recorded in `note`.
4. **Human review.** Pending. `provenance.human_review` is `"pending"` for every item.
   Seven items are flagged below for review instead of a guess.

## Split

The split was fixed before any retrieval or prompt was run on the set: stratified by
type, 40% dev / 60% test, `random.Random(20261208)`. All tuning uses `dev.jsonl`.
`test.jsonl` is scored once, at the end.

`sha256(test.jsonl)` at creation:
`e3b12358202093b9a893547a5eab4b00622d73a398f49cd588fd4479285600b3`

## Schema

```json
{"id": "q001", "type": "numeric", "question": "...",
 "evidence": [{"section_id": "immigration-rules-appendix-skilled-worker", "quote": "..."}],
 "answer": "...", "answerable": true, "split": "test",
 "provenance": {"drafted_by": "...", "drafted_on": "2026-12-08", "check": "...", "human_review": "pending"},
 "flag": null, "note": null}
```

Retrieval is scored at passage level: a retrieved chunk is relevant if its character span
overlaps the span of an evidence quote. A quote that occurs more than once in its section
(tables repeat) is relevant wherever it occurs.

## Flagged for review

| id | split | why |
|---|---|---|
| q047 | test | ATAS for a PhD depends on the subject code (ATAS 4.1); the reference answer is conditional. |
| q057 | test | Six-month suspended sentence: SUI 5.3 (discretionary) applies generally, but SUI 5.4 is stricter for visitors and the question names no route. |
| q071 | dev | Settlement lapses after 2 years abroad in general, 5 years for some groups; the answer gives the general rule. |
| q077 | test | Data scientist salary relies on the Table 1 going rate for SOC 2433 (£55,100) and assumes option A. |
| q081 | dev | Long Residence absences: CR 3.3 mixes dates and limits; the answer simplifies it. |
| q082 | test | Immigration Salary List entry has a removal date of 31 December 2026. |
| q109 | test | Citizenship question is out of scope, but Appendix HM Armed Forces mentions naturalising after 5 years' service. |

## Known biases

- Questions were written while reading the passage, so some share its wording. That
  favours BM25. The `paraphrase` type was written to avoid this, and the retrieval
  notebook reports the word overlap between question and evidence for each type.
- One author drafted everything, so phrasing is less varied than real user questions.
