# Arms E and F: the v3 pipeline (locked before running)

Arm E fixes the known problems found in arms C and D. Arm F is arm E with a bigger answer model. Both are defined here and committed **before** they run on any question set, including the new 160-question holdout set (`questions_v3.jsonl`, locked separately).

## What changes from arm D

1. **5 sources instead of 3.** The search is still Tavily "basic". The answer, the check and the rewrite all see the top 5 results. The answer prompt is the locked B prompt, unchanged.
2. **Forecasts aren't facts** (fixes known issue K5). The check prompt (`agent.CHECK_SYSTEM_E`) adds these rules:
   - A forecast, projection, price target or estimate never *backs* a claim that an outcome happened, and never *contradicts* an answer that says the outcome isn't known yet.
   - A question asking for the actual value of something that hasn't happened yet, as of today's date, gets the premise flagged. The check now receives today's date.
   - The check records which drafts already reject the premise (`premise.addressed_by`). Those drafts are **not** rewritten, and their confidence isn't capped. This is so a correct "can't be known" is never rewritten, which is how K5 broke.
   - The rewrite prompt (`agent.REVISE_SYSTEM_E`) never presents a forecast as an answer. Any forecast it mentions is attributed and labelled as a forecast.
3. **Missing details.** The check lists up to 3 parts of the question the draft didn't answer, with `in_sources` true or false.
   - A missing part that the sources contain triggers a rewrite that adds it with a citation.
   - A missing part that isn't in the sources is shown as "◌ Not answered" and doesn't trigger a rewrite.
4. **Confidence labels** (`agent.confidence_e`):
   - **HIGH:** at least 80% of claims backed, *and* nothing missing.
   - **MEDIUM:** 50–80% backed, or HIGH-level backing with part of the question unanswered.
   - **LOW:** anything contradicted, a false premise the draft doesn't correct, or under 50% backed. LOW is also used when an answer makes no checkable claims but leaves parts of the question open.
   - **NONE:** no checkable claims.
   - LOW is shown as "Low (verify before relying on it)".
5. **When to rewrite** (`agent.needs_revision` on a check with `version="e"`): the premise is false and the draft doesn't already say so, OR any claim is contradicted, OR a missing part is in the sources. The rewrite is then re-checked with the same rules. On a rewritten answer, the premise cap is lifted, as in arm D.

## Pipeline per question (`searchiq_eval.py arm_e` / `arm_f`)
1. Run one Tavily search (5 results).
2. Write the draft with the locked B prompt, using the 5 results.
3. Check the draft with version="e".
4. If the check flags something, rewrite the draft and re-check the rewrite.
5. The arm's text is the final answer plus its check note, which is exactly what a v3 user would see.

Every E/F answer is generated fresh and judged. Nothing is inherited.

| | Writes the draft | Checks and rewrites |
|---|---|---|
| **Arm E** | GPT-OSS 20B | GPT-OSS 20B |
| **Arm F** | GPT-OSS 120B | GPT-OSS 20B |

So F differs from E **only** in the answer model. All calls run at temperature 0 through OpenRouter, pinned to Groq with fallbacks off.

## Sources and fairness
- **On the v3 set:** one Tavily search per question returns 5 results. Arms B, C and D see the top 3 of those results, the way the 3-source app does. E and F see all 5. All arms on this set ran their searches on the same day.
- **On the old sets** (core 40, business 20): E and F search again (5 results), about four weeks after B's searches. Old-set gains are partly confounded by fresh results, and they're inflated because E was designed around those sets' misses. **The v3 set is the headline. The old sets are reported only for continuity.**

## Judge
Same locked judge (GPT-OSS 120B), same rubric. Each E/F answer is judged against its own 5 snippets, numbered [1]–[5].

## Expectations, written before the run
- **K5-type questions** (future values) should stop being broken by rewrites.
- **Incomplete answers** (R3, M9, K2 type) should either get the missing part added, or be labelled MEDIUM instead of HIGH. HIGH should become more reliable.
- **MEDIUM** should be assigned for the first time. MEDIUM should be right less often than HIGH and more often than LOW.
- **Risks:**
  - More rewrites mean more chances to break a right answer, and every one will be reported.
  - With 5 sources, the extra context can mislead on trick questions, as search did in arm B.
- **F vs E:** I expect 120B to help most on earnings and multi-part questions. With 160 questions, gaps under ~8 points overall are within noise.
