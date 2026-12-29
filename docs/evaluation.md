# Retrieval evaluation

The app can only answer well if search finds the right passage first. This test measures that step on its own: it does not score the wording of the AI model's answers.

## Setup

- **Documents:** six public Medicare guides, 1,281 chunks in total. They stand in for insurance policies because they are long, public and written for patients.
- **Questions:** 42, in [`questions.jsonl`](../backend/eval/questions.jsonl). 30 are everyday questions that avoid the guide's wording, and 12 are short searches for exact terms.
- **Scoring:** each question has a phrase copied from the passage that answers it. A result counts as correct if it contains that phrase.

## Results

Run in December 2026 on a laptop CPU, with `bge-small-en-v1.5` embeddings and the `jina-reranker-v1-tiny-en` reranker.

| Search | Answer ranked 1st | In top 3 | In top 6 | MRR@10 | Median time |
|---|---|---|---|---|---|
| Keyword | 26% | 45% | 48% | 0.366 | 7 ms |
| Hybrid | 52% | 76% | 88% | 0.662 | 16 ms |
| Vector | 55% | 81% | 90% | 0.685 | 11 ms |
| Hybrid + reranker | 60% | 90% | 93% | 0.736 | 502 ms |
| **Vector + reranker (default)** | **60%** | **90%** | **93%** | **0.736** | **468 ms** |

Raw numbers are in [`results.json`](../backend/eval/results.json). Times leave out embedding the question, which is cached.

## What this shows

- The reranker helps most near the top: the answer is in the first three results for 38 of 42 questions, up from 34. It adds about half a second.
- Adding keyword search did not help here, so the app uses vector search with the reranker.
- Three questions still fail with the default settings: 4 (mid-year formulary changes), 11 (refunds for earlier prescriptions) and 39 (the Part D cost cap).

## Limits

- 42 questions is a small set, so a gap of one or two questions between methods is not meaningful.
- The same questions were used to choose the default settings, so results on new questions may be lower.
- Scoring looks for one exact phrase. A passage that answers in other words is counted as a miss.
- Medicare guides are not Indian insurance policies, so results on those may differ.

## Run it again

Download these guides into `data/corpus/`:
[10050](https://www.medicare.gov/publications/10050-medicare-and-you.pdf),
[02154](https://www.medicare.gov/publications/02154-medicare-hospice-benefits.pdf),
[10116](https://www.medicare.gov/publications/10116-your-medicare-benefits.pdf),
[10969](https://www.medicare.gov/publications/10969-medicare-and-home-health-care.pdf),
[11022](https://www.medicare.gov/publications/11022-medicare-coverage-of-diabetes-supplies.pdf) and
[11109](https://www.medicare.gov/publications/11109-your-guide-to-medicare-prescription-drug-coverage.pdf).
Medicare updates them, so later editions may give different numbers.

Use a separate project name, so your own policies are not mixed in:

```bash
docker compose -p copilot-eval up --build -d
pip install httpx
python scripts/seed.py
```

Wait until every guide shows as ready at http://localhost:8000, then run:

```bash
docker compose -p copilot-eval run --rm -v ./backend/eval:/srv/eval api python -m eval.run_eval
```
