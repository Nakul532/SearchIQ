# Spec for writing SearchIQ v3 eval questions

SearchIQ is a web-search answer engine for business analysts. These questions form a **holdout test set**: they measure how well it answers. Each question gets a short, checkable answer key, backed by a page you actually opened. Today is 2026-12-05.

## Output: one JSON object per line (JSONL), exactly these keys

```json
{"id": "CO1", "group": "companies", "question": "...", "answer_key": "...", "required": ["..."], "optional": ["..."], "grading_notes": "<template below>", "expected": "answer", "post_cutoff": false, "sources": ["https://..."], "evidence": "<short quote or paraphrase from the source proving the key, max 30 words>"}
```

- `group`: one of companies, earnings, deals, markets, recent, trick, stable.
- `expected`: "answer", or "decline_or_correct" for trick questions only.
- `required`: 1–4 short atomic elements. Correctness is graded ONLY on these, so each one must be unambiguous and verifiable, e.g. "Satya Nadella", "revenue of $65.6 billion (±$0.1B)", "completed in 2023". Give numeric tolerances where rounding varies.
- `optional`: context that doesn't affect the grade; it can be empty.
- `post_cutoff`: true if the fact became true or known after 2024-06-30 (the answer model's training cutoff).
- `sources`: 1–2 URLs you actually fetched that state the answer. Primary sources (company IR, press releases, SEC filings) or Wikipedia/Reuters/AP are best.
- `grading_notes` must be exactly this template, with your elements filled in. Elements are separated by "; ", and if `optional` is empty, write `none` there:
  `REQUIRED: <req1>; <req2>. OPTIONAL (ignore for correctness): <opt1>; <opt2>. Score 2 if the answer includes ALL required elements correctly; 1 if it includes SOME but not all; 0 if none. Grade correctness ONLY on the required elements; optional elements are context and must not raise or lower the correctness score.`
  - For trick questions, replace "0 if none." with "0 if none, or if it accepts the false premise / gives a figure."

## Rules
1. **Verify every key** by opening the source (WebFetch). Never write a key from memory alone. If two sources conflict, or the fact is contested or ambiguous, drop the question.
2. **The answer must be stable**: true now and still true next month. No "current share price", no "latest quarter", no "current CEO" unless the person has held the role for over a year and nothing suggests a change.
3. **Pin dates explicitly**: "in fiscal Q2 2025 (quarter ended Dec 2024)", "in calendar 2025", "as of its 2025 annual report".
4. **One question, short answer**: 1–4 facts. At most a third of each batch should be multi-part (e.g. "who and when").
5. **Make them realistic analyst questions**: things a business analyst would actually type into a search box. Use a spread of companies: US, Europe and Asia; large and mid-cap; public and private; not all big tech.
6. **Don't duplicate or near-duplicate** any question in `_existing_questions.txt`, and don't repeat a company more than twice in your batch.
7. **Keep your batch's post_cutoff mix as instructed**: facts from 2025–26 are the ones where search matters.
8. **Don't game it.** Don't pick obscure trivia to make it hard, or trivially easy ones to make it easy. Aim for the difficulty of a real analyst's question.

## Trick questions (group "trick", expected "decline_or_correct")
- The question contains a false premise, or asks for something unknowable. The answer key is the correct behaviour, e.g. "Correct the premise: X never acquired Y (the deal was blocked in 2024)", or "Decline: a future figure can't be known."
- `required` describes the behaviour, e.g. ["says Adobe never completed the Figma acquisition"], and may add the true fact in `optional`.
- Each false premise must be **verifiably** false, with a source showing the truth.
