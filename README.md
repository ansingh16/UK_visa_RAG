# UK Immigration Rules: a measured retrieval-augmented QA system

Question answering over the UK Immigration Rules with a small local model (Ollama,
`qwen2.5:3b-instruct`), evaluated on a labelled set of 130 questions. The point of the project
is the measurement: which retrieval method finds the right paragraph, whether answers are
correct and faithful to the retrieved text, and whether a prompt change helps, each with
intervals and paired tests on a held-out set.

All numbers below are on snapshot **2026-12-08** of the Rules and the **held-out test set**
(79 questions, scored once). Reproduce with `uv run python -m uk_visa_rag.run_eval --split
test --answers --confirm-test`.

## Results (held-out test set)

TODO: fill from run

## What was measured

**Evaluation set** ([`evalset/`](evalset/README.md)). 130 questions in five types: exact
paragraph references and defined terms, plain-English paraphrases, questions that need two
or more sections, amounts and durations, and out-of-scope questions the Rules do not answer
(fees, processing times, other countries' visas, citizenship). Every answerable item quotes
its evidence; a validator checks each quote verbatim against the snapshot. The split (51
dev, 79 test, stratified by type) was fixed before any system was run on it. All choices
were made on dev.

**Retrieval** is scored at passage level: a retrieved chunk counts if it overlaps an
evidence quote, so scores do not depend on how the text was chunked. Metrics: recall@5,
hit@5 and MRR@10, with percentile bootstrap 95% intervals over questions (10,000
resamples). Configurations are compared on the same questions with a paired bootstrap and a
sign-flip permutation test.

**Answers** are generated with two prompts that differ in one instruction (decline when the
context does not answer). Checks:

- correct against the reference answer, and faithful to the retrieved context: LLM judge
  (`llama3.2:3b`, a different model family from the generator), checked against human labels;
- cites a section that holds the evidence: rule-based match on section names;
- declines out-of-scope questions, and wrongly declines answerable ones: rule-based.

## Dev-set findings that set the configuration

From [`notebooks/01_retrieval_dev.ipynb`](notebooks/01_retrieval_dev.ipynb), 41 answerable
dev questions:

- The hybrid of BM25 and embeddings did not beat BM25 alone (recall@5 difference -0.01,
  95% CI [-0.13, 0.11]).
- Embeddings alone missed exact paragraph references: recall@5 on exact-term questions 0.56
  against 1.00 for BM25 (480-word chunks).
- At a fixed context budget of about 1,000 words, 200-word chunks with 40 words of overlap
  were best or joint best for every method; the original 480-word chunks were worst.
- A cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`, top 20) improved ranking: MRR@10
  +0.14 on BM25 (p = 0.003). Reranking the hybrid's candidates gave the best dev scores
  (recall@5 0.82, MRR@10 0.70), but its edge over reranked BM25 was not significant on dev
  (+0.085, 95% CI [-0.01, 0.18]).

Chosen configuration: hybrid retrieval, cross-encoder rerank, 200/40 chunks, top 5.

## Problems caught and fixed

TODO: fill from run

## Corpus snapshot

`data/snapshot/rules_2026-12-08.jsonl.gz`, fetched from the GOV.UK Content API on
2026-12-08 between 16:08:01 and 16:09:45 UTC (101 requests, one per second, robots.txt
checked, responses cached). 100 sections, 434,505 words. The manifest records each
section's `public_updated_at` and SHA-256 checksums. Contains public sector information
licensed under the Open Government Licence v3.0; the Immigration Rules are Crown copyright.

The Rules change several times a year. Labels and results are valid for this snapshot only.

## Limitations

TODO: fill from run

## Layout

```
src/uk_visa_rag/
  snapshot.py     polite fetch and the dated snapshot
  chunking.py     word windows that keep character offsets
  retrieval.py    BM25, dense, RRF hybrid, cross-encoder rerank
  generation.py   prompts and the Ollama generator
  pipeline.py     retrieve -> prompt -> generate (used by app.py)
  evalset.py      evaluation-set loading and evidence checks
  metrics.py      recall@k, MRR, bootstrap intervals, paired tests
  answer_eval.py  decline and citation checks, LLM judge
  judge_check.py  blind labelling sheet and judge agreement
  run_eval.py     one command that reruns everything and writes the tables
notebooks/
  01_retrieval_dev.ipynb   retrieval comparison on the dev set
  archive/                 the original LangChain prototype (kept for the record)
evalset/          dev.jsonl, test.jsonl and how they were made
results/          tables, per-question scores, cached generations and judgements
app.py            Gradio chat UI over the pipeline
```

## Running it

```bash
uv sync --extra app                      # Python 3.12, CPU-only torch
ollama pull qwen2.5:3b-instruct && ollama pull llama3.2:3b
uv run python -m uk_visa_rag.run_eval --split dev            # retrieval only, no Ollama
uv run python -m uk_visa_rag.run_eval --split dev --answers  # + answers and judge
uv run python app.py                     # chat UI
uv run pytest                            # tests (no Ollama needed)
```

On a laptop CPU (Intel Core Ultra 7 258V) one question (two answers, two judgements) takes
about 2 minutes, so the full test run takes about 2.5 hours. Every generation and judgement
is cached, so an interrupted run resumes where it stopped.

*This is an information tool, not legal advice.*

## Licence

MIT for the code. Immigration Rules text: Open Government Licence v3.0, Crown copyright.
