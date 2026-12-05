# SearchIQ v3 holdout set: locked addendum

`questions_v3.jsonl` has 160 questions: companies 30, earnings 30, deals 25, markets 20, recent 20, trick 20 and stable 15. 90 of them are post-cutoff. They were written on 2026-12-05, by research agents following `v3_drafts/_SPEC.md`, and every answer key comes from a page that was fetched. The set was committed **before any arm ran on it**.

- **Grading:** same judge, criteria and required/optional rule as `business_rubric.md`. Correctness is graded only on the `required` elements.
- **Holdout:** this set is for measuring only. No prompt, threshold or rule is tuned on it. Any future tuning uses the older 60 questions.
- **Spot-check:** a human spot-check of 20 random keys (`v3_spotcheck.md`) was offered and **skipped by the owner's choice**. The keys are agent-verified only. If an error in a key is found later, it will be logged in the README, never fixed silently.
- **Time-sensitive:** TR1–TR4 ask for figures that are unknown as of 2026-12-05. They stop being trick questions once those results are reported (Jan–May 2027).
- **Arms run on it:** A, B, C and D (B, C and D use the top 3 of one 5-result search) and E and F (all 5 results). See `arm_e.md`.
