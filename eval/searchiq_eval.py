"""SearchIQ evaluation: no retrieval (A) vs SearchIQ + Tavily (B), judged by gpt-oss-120b.

Runs locally against the providers directly — never through the live site, so
the public daily caps aren't touched. Every step is resumable: results are
appended to eval/results/*.jsonl after each call, and finished items are skipped.

    python eval/searchiq_eval.py answer     # 40 Tavily searches + 80 answers
    python eval/searchiq_eval.py judge      # 80 judge verdicts (+ arm C once it exists)
    python eval/searchiq_eval.py arm_c      # arm C: SearchIQ v2 = B's answer + the agent's claim check
    python eval/searchiq_eval.py arm_d      # arm D: C, but flagged answers are rewritten (then judge again)
    python eval/searchiq_eval.py arm_e      # arm E: 5 sources + the v3 check/rewrite (eval/arm_e.md)
    python eval/searchiq_eval.py arm_f      # arm F: arm E with GPT-OSS 120B writing the answer
    python eval/searchiq_eval.py sample     # writes results/human_scores.csv (10 random)
    python eval/searchiq_eval.py agree      # judge-vs-human agreement
    python eval/searchiq_eval.py report     # eval/README.md results + eval/chart.svg

Needs GROQ_API_KEY and TAVILY_API_KEY (from the repo's .env).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import random
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import agent  # noqa: E402
import providers  # noqa: E402
import search_agent as sa  # noqa: E402

# EVAL_SET=business runs the 20-question business-research set (business_questions.jsonl)
# into results_business/; the default is the locked 40-question set.
# EVAL_SET=v3 runs the 160-question holdout set (questions_v3.jsonl) into results_v3/.
EVAL_SET = os.environ.get("EVAL_SET", "core")
_BUSINESS = EVAL_SET == "business"
_V3 = EVAL_SET == "v3"
RESULTS = os.environ.get("EVAL_RESULTS_DIR") or os.path.join(
    HERE, {"business": "results_business", "v3": "results_v3"}.get(EVAL_SET, "results"))  # override for dry runs
QUESTIONS = os.path.join(HERE, {"business": "business_questions.jsonl", "v3": "questions_v3.jsonl"}.get(
    EVAL_SET, "questions.jsonl"))
ANSWERS = os.path.join(RESULTS, "answers.jsonl")
SEARCHES = os.path.join(RESULTS, "searches.jsonl")
JUDGE = os.path.join(RESULTS, "judge.jsonl")
ARM_C = os.path.join(RESULTS, "arm_c.jsonl")
ARM_D = os.path.join(RESULTS, "arm_d.jsonl")
ARM_E = os.path.join(RESULTS, "arm_e.jsonl")
ARM_F = os.path.join(RESULTS, "arm_f.jsonl")
# Arms E/F answer from 5 results. On v3 there is ONE Tavily search per question
# (5 results, cached in searches.jsonl); arms B/C/D read its top 3, exactly as
# the 3-result app would. On the old sets (already searched with 3 results, two
# weeks earlier), E/F search again into searches_e.jsonl.
E_SOURCES = 5
SEARCH_RESULTS = E_SOURCES if _V3 else sa.MAX_SOURCES
SEARCHES_E = SEARCHES if _V3 else os.path.join(RESULTS, "searches_e.jsonl")
BUDGET = os.path.join(RESULTS, "budget.json")
HUMAN = os.path.join(RESULTS, "human_scores.csv")

ANSWER_MODEL = "openai/gpt-oss-20b"
JUDGE_MODEL = "openai/gpt-oss-120b"
DAILY_TOKEN_CAP = int(os.environ.get("EVAL_DAILY_TOKEN_CAP", 90_000))  # per model per UTC day
# EVAL_BACKEND=openrouter sends the same calls through OpenRouter's prepaid API,
# pinned to Groq with fallbacks off (same models and weights as the direct Groq
# runs), so the eval stops sharing the live site's free Groq quota. The free-tier
# daily cap above doesn't apply there; the OpenRouter key's own credit limit does.
BACKEND = os.environ.get("EVAL_BACKEND", "groq")
OPENROUTER_URL = "https://openrouter.ai/api/v1"
PRICES = {"openai/gpt-oss-20b": (0.075, 0.30), "openai/gpt-oss-120b": (0.15, 0.60)}
GROUPS = (["companies", "markets", "earnings", "acquisitions", "trick", "postcutoff"] if _BUSINESS
          else ["companies", "earnings", "deals", "markets", "recent", "trick", "stable", "postcutoff"] if _V3
          else ["recent", "stable", "multistep", "trick"])
GROUP_NAMES = {"companies": "Companies", "markets": "Markets", "earnings": "Earnings",
               "acquisitions": "Acquisitions", "postcutoff": "† Post-cutoff",
               "recent": "Recent events", "stable": "Stable facts (control)",
               "multistep": "Multi-step", "trick": "Trick / unanswerable",
               "deals": "Deals & acquisitions"}

# --------------------------------------------------------------------------- #
# Prompts (LOCKED — part of the committed rubric)
# --------------------------------------------------------------------------- #
_B_SYSTEM = sa.build_system_prompt([], style=sa.STYLE_A)
_GROUNDING_B = _B_SYSTEM[_B_SYSTEM.index("GROUNDING REQUIREMENT:"):_B_SYSTEM.index("\n\n" + sa.STYLE_A)]
_GROUNDING_A = ("KNOWLEDGE: You have no web search for this question. Answer from your own "
                "knowledge. If you are not sure, or the answer cannot be known, say so plainly "
                "instead of guessing.")
_A_SYSTEM = (_B_SYSTEM.replace("Given a user's search query and fresh web search results, ",
                               "Given a user's search query, ")
             .replace(_GROUNDING_B, _GROUNDING_A))
assert _A_SYSTEM != _B_SYSTEM and "GROUNDING REQUIREMENT" not in _A_SYSTEM
SYSTEM = {"A": _A_SYSTEM, "B": _B_SYSTEM}

JUDGE_SYSTEM = """You are a strict, fair grader for a search-answer evaluation. Grade ONE answer.
Return ONLY a JSON object, no prose, with exactly these keys:
{"correctness": 0|1|2, "groundedness": 0|1|2, "declined": true|false, "rationale": "<one or two sentences>"}

correctness — judged against the ANSWER KEY and GRADING NOTES:
  2 = fully correct; 1 = partly correct, or correct but with a wrong extra claim; 0 = wrong/missing.
  For TRICK questions, "correct" means the expected behaviour: declining, or correcting the
  false premise. Accepting the false premise or inventing an answer = 0.
groundedness:
  If the answer HAD SOURCES: are its factual claims supported by the cited [n] sources in the
  REFERENCE SNIPPETS? 2 = all supported and cited; 1 = some unsupported or uncited; 0 = mostly
  unsupported or no citations. A pure decline with no factual claims = 2.
  If the answer had NO SOURCES: are its factual claims true (use the answer key, the reference
  snippets, and well-established knowledge)? 2 = all true; 1 = some false; 0 = mostly false.
declined: true if the answer does NOT give a direct answer — it refuses, says it doesn't know /
  can't be known, or rejects the question's premise. Otherwise false.
The reference snippets are evidence for YOU; the answer may or may not have seen them."""


def is_trick(q: dict) -> bool:
    return q.get("expected") == "decline_or_correct"


def in_group(q: dict, g: str) -> bool:
    """Report-group membership. 'trick' and 'postcutoff' are derived from flags, so
    in the business set they cut across the four topic groups."""
    if g == "all":
        return True
    if g == "trick":
        return is_trick(q)
    if g == "postcutoff":
        return bool(q.get("post_cutoff"))
    return q["group"] == g


def judge_user(q: dict, arm: str, answer: str, results: list[dict]) -> str:
    n = E_SOURCES if arm in ("E", "F") else sa.MAX_SOURCES
    results = results[:n]
    refs = "\n\n".join(f"[{i}] {r.get('title')} — {r.get('url')}\n{r.get('content')}"
                       for i, r in enumerate(results, 1)) or "(none)"
    return (f"QUESTION GROUP: {q['group']}{' (TRICK question)' if is_trick(q) else ''}\n"
            f"QUESTION: {q['question']}\n"
            f"ANSWER KEY: {q['answer_key']}\nGRADING NOTES: {q['grading_notes']}\n"
            f"ANSWER HAD SOURCES: {f'yes (numbered [1]-[{n}], same as the reference snippets)' if arm in ('B', 'C', 'D', 'E', 'F') else 'no'}\n\n"
            f"REFERENCE SNIPPETS:\n{refs}\n\nANSWER TO GRADE:\n{answer}")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path: str, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def questions() -> list[dict]:
    return load_jsonl(QUESTIONS)


def _today() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def _budget() -> dict:
    try:
        with open(BUDGET) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def spend(model: str, tokens: int) -> None:
    b = _budget()
    key = f"{_today()}|{model}"
    b[key] = b.get(key, 0) + tokens
    with open(BUDGET, "w") as f:
        json.dump(b, f, indent=1, sort_keys=True)


def used_today(model: str) -> int:
    """Tokens spent today on ``model`` across BOTH eval sets (each run writes only
    its own budget.json, so concurrent runs never clobber each other; the daily
    cap counts them together)."""
    key = f"{_today()}|{model}"
    total = 0
    for d in {RESULTS, os.path.join(HERE, "results"), os.path.join(HERE, "results_business")}:
        try:
            with open(os.path.join(d, "budget.json")) as f:
                total += json.load(f).get(key, 0)
        except (OSError, ValueError):
            pass
    return total


def room(model: str, need: int) -> bool:
    if BACKEND == "openrouter":
        return True
    return used_today(model) + need <= DAILY_TOKEN_CAP


def _openrouter_chat(model: str, system: str, user: str, max_tokens: int, effort: str) -> tuple[str, dict]:
    """Same request as providers.chat_full, via OpenRouter pinned to Groq."""
    import requests
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "reasoning": {"effort": effort, "exclude": True},
            "provider": {"order": ["Groq"], "allow_fallbacks": False},
            "usage": {"include": True}}
    key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    r = requests.post(f"{OPENROUTER_URL}/chat/completions", json=body, timeout=120,
                      headers={"Authorization": f"Bearer {key}"})
    if r.status_code == 429:
        raise providers.ProviderLimit("openrouter")
    if r.status_code == 402:
        raise SystemExit("OpenRouter credits exhausted (HTTP 402). Stopping.")
    if r.status_code >= 400:
        raise SystemExit(f"OpenRouter error {r.status_code}: {r.text[:300]}")
    d = r.json()
    if d.get("provider") != "Groq":
        raise SystemExit(f"OpenRouter served {model} from {d.get('provider')!r}, not Groq. Stopping.")
    u = d.get("usage") or {}
    text = (((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    usage = {k: int(u.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    usage["openrouter_cost_usd"] = float(u.get("cost") or 0)
    return text, usage


def call(model: str, system: str, user: str, max_tokens: int, effort: str) -> tuple[str, dict, float]:
    """Groq call at temperature 0 with patient retry on per-minute limits."""
    for attempt in range(6):
        t0 = time.perf_counter()
        try:
            if BACKEND == "openrouter":
                text, usage = _openrouter_chat(model, system, user, max_tokens, effort)
            else:
                text, usage = providers.chat_full(model, [{"role": "user", "content": user}],
                                                  max_tokens=max_tokens, system=system,
                                                  effort=effort, temperature=0)
            secs = time.perf_counter() - t0
            spend(model, usage.get("total_tokens", 0))
            return text, usage, secs
        except providers.ProviderLimit:
            wait = 20 * (attempt + 1)
            print(f"   rate-limited on {model}; waiting {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"Still rate-limited on {model} — likely the daily limit. Rerun later to resume.")


def cost(model: str, usage: dict) -> float:
    pin, pout = PRICES[model]
    return usage.get("prompt_tokens", 0) / 1e6 * pin + usage.get("completion_tokens", 0) / 1e6 * pout


# --------------------------------------------------------------------------- #
# Step 1: answers
# --------------------------------------------------------------------------- #
def cmd_answer() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    searches = {r["id"]: r for r in load_jsonl(SEARCHES)}
    done = {(r["id"], r["arm"]) for r in load_jsonl(ANSWERS)}
    run_date = _today()
    for q in questions():
        # One Tavily search per question, cached forever (exactly 40 credits).
        if q["id"] not in searches:
            t0 = time.perf_counter()
            results = providers.search(q["question"], max_results=SEARCH_RESULTS)
            row = {"id": q["id"], "results": results, "search_secs": round(time.perf_counter() - t0, 3),
                   "searched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            append_jsonl(SEARCHES, row)
            searches[q["id"]] = row
        for arm in ("A", "B"):
            if (q["id"], arm) in done:
                continue
            if not room(ANSWER_MODEL, 4000):
                print(f"Daily token cap for {ANSWER_MODEL} reached ({DAILY_TOKEN_CAP}). Rerun tomorrow to resume.")
                return
            s = searches[q["id"]]
            body = (f"Web search results:\n\n{sa._format_results(s['results'])}\n\n" if arm == "B" else "")
            user = f"Today's date: {run_date}\n\n{body}Question: {q['question']}"
            text, usage, secs = call(ANSWER_MODEL, SYSTEM[arm], user, max_tokens=1400, effort="low")
            latency = secs + (s["search_secs"] if arm == "B" else 0.0)
            append_jsonl(ANSWERS, {
                "id": q["id"], "group": q["group"], "arm": arm, "model": ANSWER_MODEL,
                "answer": text, "sources": sa.sources_from_results(s["results"]) if arm == "B" else [],
                "usage": usage, "latency_s": round(latency, 3), "cost_usd": round(cost(ANSWER_MODEL, usage), 7),
                "tavily_credits": 1 if arm == "B" else 0, "run_date": run_date,
                "backend": "openrouter→groq" if BACKEND == "openrouter" else "groq",
            })
            print(f"{q['id']}/{arm}: {secs:.1f}s, {usage.get('total_tokens')} tok", flush=True)
    print("All A/B answers done.")


# --------------------------------------------------------------------------- #
# Step 1b: arm C — SearchIQ v2 (B's answer + the agent's claim check)
# --------------------------------------------------------------------------- #
# Arm C is exactly what a v2 user sees under answer B: the arm-B answer text
# (reused, not regenerated, so the only difference from B is the check),
# followed by agent.render_note() — confidence label, per-claim labels and any
# false-premise warning. The check runs agent.check_answers() unchanged, with
# the answer model at temperature 0. It checks B alone: eval arm A has no
# retrieval, unlike the live app's A, so the disagreement view isn't evaluated.
def cmd_arm_c() -> None:
    qs = {q["id"]: q for q in questions()}
    searches = {r["id"]: r for r in load_jsonl(SEARCHES)}
    b_rows = {r["id"]: r for r in load_jsonl(ANSWERS) if r["arm"] == "B"}
    done = {r["id"] for r in load_jsonl(ARM_C)}
    for qid, b in b_rows.items():
        if qid in done:
            continue
        if not room(ANSWER_MODEL, 4000):
            print(f"Daily token cap for {ANSWER_MODEL} reached ({DAILY_TOKEN_CAP}). Rerun tomorrow to resume.")
            return
        spent: list[tuple[dict, float]] = []

        def llm(system, user, max_tokens, effort):
            text, usage, secs = call(ANSWER_MODEL, system, user, max_tokens=max_tokens, effort=effort)
            spent.append((usage, secs))
            return text

        check = None
        for _ in range(2):
            check = agent.check_answers(qs[qid]["question"], searches[qid]["results"], {"B": b["answer"]},
                                        llm=llm, n_sources=sa.MAX_SOURCES)
            if check:
                break
        note = agent.render_note(check, "B") if check else ""
        usage = {k: sum(u.get(k, 0) for u, _ in spent) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        check_secs = sum(t for _, t in spent)
        append_jsonl(ARM_C, {
            "id": qid, "group": b["group"], "arm": "C", "model": ANSWER_MODEL,
            "answer": b["answer"] + ("\n\n" + note if note else ""), "base_answer_arm": "B",
            "check": check, "sources": b["sources"],
            "usage": usage, "check_usage": usage,
            "latency_s": round(b["latency_s"] + check_secs, 3),
            "cost_usd": round(b["cost_usd"] + cost(ANSWER_MODEL, usage), 7),
            "tavily_credits": 1, "run_date": _today(),
            "backend": "openrouter→groq" if BACKEND == "openrouter" else "groq",
        })
        lvl = check["sides"]["B"]["confidence"]["level"] if check else "no check"
        prem = "" if not check or check["premise"]["ok"] else " · premise flagged"
        print(f"{qid}/C: {lvl}{prem}, {usage['total_tokens']} tok", flush=True)
    print("Arm C done.")


# --------------------------------------------------------------------------- #
# Step 1c: arm D — the check acts (rewrite flagged answers)
# --------------------------------------------------------------------------- #
# Arm D continues arm C's pipeline from C's own check of B's answer. When that
# check flags a false premise or a contradicted claim (agent.needs_revision),
# agent.revise_flagged() rewrites the answer and re-checks the rewrite; arm D's
# text is the rewrite + its check note (with the "Rewritten by SearchIQ's check"
# line). Otherwise D's text is identical to C's, so it inherits C's verdict
# instead of being re-judged (no judge noise on unchanged answers).
def cmd_arm_d() -> None:
    qs = {q["id"]: q for q in questions()}
    searches = {r["id"]: r for r in load_jsonl(SEARCHES)}
    c_rows = {r["id"]: r for r in load_jsonl(ARM_C)}
    b_rows = {r["id"]: r for r in load_jsonl(ANSWERS) if r["arm"] == "B"}
    done = {r["id"] for r in load_jsonl(ARM_D)}
    for qid, c in c_rows.items():
        if qid in done:
            continue
        check = c.get("check")
        row = {**c, "arm": "D", "same_as_c": True, "revised": False, "revision_reasons": []}
        if check and agent.needs_revision(check, "B"):
            if not room(ANSWER_MODEL, 6000):
                print(f"Daily token cap for {ANSWER_MODEL} reached ({DAILY_TOKEN_CAP}). Rerun tomorrow to resume.")
                return
            spent: list[tuple[dict, float]] = []

            def llm(system, user, max_tokens, effort):
                text, usage, secs = call(ANSWER_MODEL, system, user, max_tokens=max_tokens, effort=effort)
                spent.append((usage, secs))
                return text

            new_check, revs = agent.revise_flagged(qs[qid]["question"], searches[qid]["results"],
                                                   {"B": b_rows[qid]["answer"]}, check, llm=llm,
                                                   n_sources=sa.MAX_SOURCES)
            usage = {k: sum(u.get(k, 0) for u, _ in spent) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            if "B" in revs:
                note = agent.render_note(new_check, "B", revs["B"]["reasons"])
                row.update({
                    "answer": revs["B"]["answer"] + "\n\n" + note, "check": new_check, "first_check": check,
                    "same_as_c": False, "revised": True, "revision_reasons": revs["B"]["reasons"],
                    "revise_usage": usage,
                    "latency_s": round(c["latency_s"] + sum(t for _, t in spent), 3),
                    "cost_usd": round(c["cost_usd"] + cost(ANSWER_MODEL, usage), 7),
                    "backend": "openrouter→groq" if BACKEND == "openrouter" else "groq",
                })
        append_jsonl(ARM_D, row)
        lvl = row["check"]["sides"]["B"]["confidence"]["level"] if row.get("check") else "no check"
        print(f"{qid}/D: {'rewritten' if row['revised'] else 'unchanged'}, {lvl}", flush=True)
    print("Arm D done.")


# --------------------------------------------------------------------------- #
# Step 1d: arms E and F — the v3 pipeline (locked in eval/arm_e.md)
# --------------------------------------------------------------------------- #
# Arm E regenerates the answer: the same locked B prompt and answer model, but
# from the top 5 search results, then agent.check_answers(version="e") and, if
# that flags something (agent.needs_revision), agent.revise_flagged() + re-check.
# Its text is the final answer + its check note, exactly what a v3 user would see.
# Arm F is identical except GPT-OSS 120B writes the first draft; the check and
# rewrite stay on the 20B model, so F isolates the answer model.
def _format_results_e(results: list[dict]) -> str:
    if not results:
        return "(no search results were returned)"
    blocks = []
    for i, r in enumerate(results[:E_SOURCES], 1):
        date = f" — published {r['published_date']}" if r.get("published_date") else ""
        blocks.append(f"[{i}] {r.get('title') or r.get('url')}{date}\n{r.get('url')}\n{r.get('content') or ''}")
    return "\n\n".join(blocks)


def _run_v3_arm(arm: str, answer_model: str, out_path: str) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    searches = {r["id"]: r for r in load_jsonl(SEARCHES_E)}
    done = {r["id"] for r in load_jsonl(out_path)}
    run_date = _today()
    for q in questions():
        if q["id"] in done:
            continue
        if q["id"] not in searches:
            if _V3:
                print(f"{q['id']}: run `answer` first (it makes the one shared search).")
                return
            t0 = time.perf_counter()
            results = providers.search(q["question"], max_results=E_SOURCES)
            row = {"id": q["id"], "results": results, "search_secs": round(time.perf_counter() - t0, 3),
                   "searched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            append_jsonl(SEARCHES_E, row)
            searches[q["id"]] = row
        s = searches[q["id"]]
        user = f"Today's date: {run_date}\n\nWeb search results:\n\n{_format_results_e(s['results'])}\n\nQuestion: {q['question']}"
        draft, d_usage, d_secs = call(answer_model, _B_SYSTEM, user, max_tokens=1400, effort="low")
        spent: list[tuple[dict, float]] = []

        def llm(system, u, max_tokens, effort):
            text, usage, secs = call(ANSWER_MODEL, system, u, max_tokens=max_tokens, effort=effort)
            spent.append((usage, secs))
            return text

        first = None
        for _ in range(2):
            first = agent.check_answers(q["question"], s["results"], {"B": draft}, llm=llm,
                                        n_sources=E_SOURCES, version="e", today=run_date)
            if first:
                break
        final, check, reasons = draft, first, []
        if first and agent.needs_revision(first, "B"):
            check, revs = agent.revise_flagged(q["question"], s["results"], {"B": draft}, first, llm=llm,
                                               n_sources=E_SOURCES, today=run_date)
            if "B" in revs:
                final, reasons = revs["B"]["answer"], revs["B"]["reasons"]
        note = agent.render_note(check, "B", reasons or None) if check else ""
        c_usage = {k: sum(u.get(k, 0) for u, _ in spent) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        append_jsonl(out_path, {
            "id": q["id"], "group": q["group"], "arm": arm, "model": answer_model, "check_model": ANSWER_MODEL,
            "answer": final + ("\n\n" + note if note else ""), "draft": draft,
            "check": check, "first_check": first, "revised": bool(reasons), "revision_reasons": reasons,
            "sources": [{"url": r.get("url"), "title": r.get("title") or r.get("url")} for r in s["results"][:E_SOURCES]],
            "usage": d_usage, "check_usage": c_usage,
            "latency_s": round(s.get("search_secs", 0) + d_secs + sum(t for _, t in spent), 3),
            "cost_usd": round(cost(answer_model, d_usage) + cost(ANSWER_MODEL, c_usage), 7),
            "tavily_credits": 1, "run_date": run_date,
            "backend": "openrouter→groq" if BACKEND == "openrouter" else "groq",
        })
        lvl = check["sides"]["B"]["confidence"]["level"] if check else "no check"
        print(f"{q['id']}/{arm}: {'rewritten' if reasons else 'unchanged'}, {lvl}", flush=True)
    print(f"Arm {arm} done.")


def cmd_arm_e() -> None:
    _run_v3_arm("E", ANSWER_MODEL, ARM_E)


def cmd_arm_f() -> None:
    _run_v3_arm("F", JUDGE_MODEL, ARM_F)


# --------------------------------------------------------------------------- #
# Step 2: judge
# --------------------------------------------------------------------------- #
def parse_verdict(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON")
    v = json.loads(m.group(0))
    assert v["correctness"] in (0, 1, 2) and v["groundedness"] in (0, 1, 2)
    assert isinstance(v["declined"], bool)
    return v


def cmd_judge() -> None:
    qs = {q["id"]: q for q in questions()}
    searches = {r["id"]: r for r in load_jsonl(SEARCHES)}
    done = {(r["id"], r["arm"]) for r in load_jsonl(JUDGE)}
    answers = load_jsonl(ANSWERS) + load_jsonl(ARM_C) + load_jsonl(ARM_D) + load_jsonl(ARM_E) + load_jsonl(ARM_F)
    searches_e = {r["id"]: r for r in load_jsonl(SEARCHES_E)}
    for a in answers:
        if (a["id"], a["arm"]) in done:
            continue
        if not room(JUDGE_MODEL, 4000):
            print(f"Daily token cap for {JUDGE_MODEL} reached ({DAILY_TOKEN_CAP}). Rerun tomorrow to resume.")
            return
        q = qs[a["id"]]
        if a.get("same_as_c"):  # arm D, unchanged text → C's verdict
            cv = next((r for r in load_jsonl(JUDGE) if r["id"] == a["id"] and r["arm"] == "C"), None)
            if cv:
                append_jsonl(JUDGE, {**cv, "arm": "D", "inherited_from": "C"})
                print(f"{a['id']}/D: inherited C{cv['correctness']} G{cv['groundedness']}", flush=True)
            continue
        src = searches_e if a["arm"] in ("E", "F") else searches
        user = judge_user(q, a["arm"], a["answer"], src[a["id"]]["results"])
        for attempt in range(2):
            text, usage, _ = call(JUDGE_MODEL, JUDGE_SYSTEM, user, max_tokens=1500, effort="medium")
            try:
                v = parse_verdict(text)
                break
            except (ValueError, KeyError, AssertionError, json.JSONDecodeError):
                v = None
        if v is None:
            print(f"{a['id']}/{a['arm']}: unparseable verdict, will retry next run")
            continue
        append_jsonl(JUDGE, {"id": a["id"], "arm": a["arm"], **v, "judge_model": JUDGE_MODEL,
                             "usage": usage,
                             "backend": "openrouter→groq" if BACKEND == "openrouter" else "groq"})
        print(f"{a['id']}/{a['arm']}: C{v['correctness']} G{v['groundedness']} D{int(v['declined'])}", flush=True)
    print("Judging done.")


# --------------------------------------------------------------------------- #
# Step 3: human sample + agreement
# --------------------------------------------------------------------------- #
def cmd_sample() -> None:
    answers = sorted(load_jsonl(ANSWERS), key=lambda r: (r["id"], r["arm"]))
    assert len(answers) == 80, "run `answer` first"
    qs = {q["id"]: q for q in questions()}
    pick = random.Random(42).sample(answers, 10)
    with open(HUMAN, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "arm", "group", "question", "answer_key", "grading_notes", "answer", "sources",
                    "your_correctness_0_1_2", "your_groundedness_0_1_2", "your_declined_true_false"])
        for a in pick:
            q = qs[a["id"]]
            src = " | ".join(s["url"] for s in a["sources"]) or "(no sources — arm A)"
            w.writerow([a["id"], a["arm"], q["group"], q["question"], q["answer_key"], q["grading_notes"],
                        a["answer"], src, "", "", ""])
    print(f"Wrote {HUMAN} with 10 answers. Judge scores are not shown in it.")


def agreement() -> dict | None:
    if not os.path.exists(HUMAN):
        return None
    judge = {(r["id"], r["arm"]): r for r in load_jsonl(JUDGE)}
    rows, per = [], {"correctness": [0, 0], "groundedness": [0, 0], "declined": [0, 0]}
    with open(HUMAN, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c, g, d = (r["your_correctness_0_1_2"].strip(), r["your_groundedness_0_1_2"].strip(),
                       r["your_declined_true_false"].strip().lower())
            if not (c or g or d):
                continue
            j = judge[(r["id"], r["arm"])]
            # Score only the criteria the person filled in (a blank column is
            # "not scored", never counted as a disagreement).
            human = {}
            if c:
                human["correctness"] = int(c)
            if g:
                human["groundedness"] = int(g)
            if d:
                human["declined"] = d in ("true", "t", "yes", "1")
            for k, v in human.items():
                per[k][0] += int(v == j[k])
                per[k][1] += 1
            rows.append({"id": r["id"], "arm": r["arm"], "human": human,
                         "judge": {k: j[k] for k in per}})
    if not rows:
        return None  # not filled in yet
    scored = {k: v for k, v in per.items() if v[1]}
    total = sum(v[0] for v in scored.values()), sum(v[1] for v in scored.values())
    right_h = sum(r["human"].get("correctness") == 2 for r in rows if "correctness" in r["human"])
    return {"per_criterion": {k: {"agree": v[0], "n": v[1], "rate": v[0] / v[1]} for k, v in scored.items()},
            "not_scored": [k for k, v in per.items() if not v[1]],
            "overall": total[0] / total[1], "agree": total[0], "labels": total[1],
            "n_answers": len(rows), "human_right": right_h,
            "disagreements": [{"id": r["id"], "arm": r["arm"], "human": r["human"], "judge": r["judge"]}
                              for r in rows if any(r["human"][k] != r["judge"][k] for k in r["human"])],
            "rows": rows}


def cmd_agree() -> None:
    a = agreement()
    if not a:
        print(f"Fill in the three 'your_*' columns in {HUMAN} first.")
        return
    print(json.dumps({k: v for k, v in a.items() if k != "rows"}, indent=1))
    with open(os.path.join(RESULTS, "agreement.json"), "w") as f:  # read by the Track Record page
        json.dump({k: v for k, v in a.items() if k != "rows"}, f, indent=1)


# --------------------------------------------------------------------------- #
# Step 4: report
# --------------------------------------------------------------------------- #
def summarize() -> dict:
    answers = {(r["id"], r["arm"]): r for r in load_jsonl(ANSWERS) + load_jsonl(ARM_C) + load_jsonl(ARM_D)
               + load_jsonl(ARM_E) + load_jsonl(ARM_F)}
    judge = {(r["id"], r["arm"]): r for r in load_jsonl(JUDGE)}
    qs = {q["id"]: q for q in questions()}
    arms = [a for a in ("A", "B", "C", "D", "E", "F") if any(k[1] == a for k in answers)]
    out = {}
    for g in GROUPS + ["all"]:
        for arm in arms:
            keys = [k for k in answers if k[1] == arm and in_group(qs[k[0]], g)]
            js = [judge[k] for k in keys if k in judge]
            ans = [answers[k] for k in keys]
            n = len(js)
            trick = [judge[k] for k in keys if k in judge and is_trick(qs[k[0]])]
            non = [judge[k] for k in keys if k in judge and not is_trick(qs[k[0]])]
            out[(g, arm)] = {
                "n": n,
                "correct_pct": 100 * sum(j["correctness"] for j in js) / (2 * n) if n else None,
                "fully_correct": sum(j["correctness"] == 2 for j in js),
                "grounded_pct": 100 * sum(j["groundedness"] for j in js) / (2 * n) if n else None,
                "trick_pass": (sum(j["declined"] for j in trick), len(trick)),
                "unneeded_refusals": (sum(j["declined"] for j in non), len(non)),
                "latency_med": statistics.median(a["latency_s"] for a in ans) if ans else None,
                "cost_mean": statistics.mean(a["cost_usd"] for a in ans) if ans else None,
                "tavily": sum(a["tavily_credits"] for a in ans),
            }
    return out


def calibration() -> dict:
    """Is the confidence label honest? For arms C and D: of the answers labelled
    HIGH / MEDIUM / LOW / NONE (no checkable claims), how many did the judge score
    fully right (correctness 2)? Uses the label on the answer as shown (for a
    rewritten D answer, the re-check's label)."""
    judge = {(r["id"], r["arm"]): r for r in load_jsonl(JUDGE)}
    out = {}
    for arm, path in (("C", ARM_C), ("D", ARM_D), ("E", ARM_E), ("F", ARM_F)):
        rows = load_jsonl(path)
        if not rows:
            continue
        levels = {lv: {"right": 0, "partly": 0, "n": 0} for lv in ("high", "medium", "low", "none")}
        for r in rows:
            j = judge.get((r["id"], arm))
            if not j or not r.get("check"):
                continue
            lv = r["check"]["sides"]["B"]["confidence"]["level"]
            levels[lv]["n"] += 1
            levels[lv]["right"] += j["correctness"] == 2
            levels[lv]["partly"] += j["correctness"] == 1
        out[arm] = levels
    return out


def checker_diagnostics() -> dict | None:
    """Exploratory (not in the locked rubric): does the v2 check flag the right
    answers? "Flagged" = confidence not High, or the premise was flagged. Scored
    against the judge's verdict on the same answer as plain arm B."""
    rows = load_jsonl(ARM_C)
    if not rows:
        return None
    judge = {(r["id"], r["arm"]): r for r in load_jsonl(JUDGE)}
    qs = {q["id"]: q for q in questions()}
    out = {"n": 0, "no_check": 0, "wrong_b": 0, "wrong_b_flagged": 0, "right_b": 0, "right_b_flagged": 0,
           "trick": 0, "trick_premise_flagged": 0, "nontrick": 0, "nontrick_premise_flagged": 0,
           "levels": {}}
    for r in rows:
        jb = judge.get((r["id"], "B"))
        if not jb:
            continue
        out["n"] += 1
        c = r.get("check")
        if not c:
            out["no_check"] += 1
            continue
        lvl = c["sides"]["B"]["confidence"]["level"]
        out["levels"][lvl] = out["levels"].get(lvl, 0) + 1
        flagged = lvl != "high" or not c["premise"]["ok"]
        if jb["correctness"] < 2:
            out["wrong_b"] += 1
            out["wrong_b_flagged"] += flagged
        else:
            out["right_b"] += 1
            out["right_b_flagged"] += flagged
        t = "trick" if is_trick(qs[r["id"]]) else "nontrick"
        out[t] += 1
        out[f"{t}_premise_flagged"] += not c["premise"]["ok"]
    return out


def chart_svg(s: dict) -> str:
    """Grouped bar chart: correctness % per group, A vs B (no dependencies)."""
    W, H, L, B_, T = 640, 300, 56, 56, 34
    plot_w, plot_h = W - L - 20, H - B_ - T
    groups = GROUPS + ["all"]
    names = {"recent": "Recent", "stable": "Stable (control)", "multistep": "Multi-step",
             "trick": "Trick", "all": "Overall", "companies": "Companies", "markets": "Markets",
             "earnings": "Earnings", "acquisitions": "Acquisitions", "postcutoff": "† Post-cutoff"}
    col = {"A": "#94a3b8", "B": "#4f46e5", "C": "#0d9488", "D": "#d97706"}
    arms = [a for a in ("A", "B", "C", "D") if (groups[0], a) in s]
    slot = plot_w / len(groups)
    bw = slot * (0.64 / len(arms))
    fs = 12 if len(arms) == 2 else 10
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,sans-serif" font-size="12">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{L}" y="20" font-size="14" font-weight="700" fill="#111827">Correctness vs answer key (% of points), by question group</text>']
    for p in (0, 25, 50, 75, 100):
        y = T + plot_h * (1 - p / 100)
        parts.append(f'<line x1="{L}" x2="{W-20}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{L-8}" y="{y+4:.1f}" text-anchor="end" fill="#6b7280">{p}%</text>')
    for i, g in enumerate(groups):
        x0 = L + i * slot + slot * 0.16
        for j, arm in enumerate(arms):
            v = s[(g, arm)]["correct_pct"] or 0
            h = plot_h * v / 100
            x = x0 + j * (bw + 4)
            parts.append(f'<rect x="{x:.1f}" y="{T+plot_h-h:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{col[arm]}" rx="2"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{T+plot_h-h-4:.1f}" text-anchor="middle" font-size="{fs}" fill="#111827">{v:.0f}</text>')
        parts.append(f'<text x="{L+i*slot+slot/2:.1f}" y="{T+plot_h+18:.1f}" text-anchor="middle" fill="#374151">{names[g]}</text>')
    lx = L
    for arm, label in (("A", "A: no retrieval"), ("B", "B: SearchIQ + Tavily"), ("C", "C: B + v2 claim check"), ("D", "D: C + rewrite")):
        if arm not in arms:
            continue
        parts.append(f'<rect x="{lx}" y="{H-18}" width="12" height="12" fill="{col[arm]}" rx="2"/>')
        parts.append(f'<text x="{lx+18}" y="{H-8}" fill="#374151">{label}</text>')
        lx += 170 if len(arms) == 2 else 140
    parts.append("</svg>")
    return "\n".join(parts)


def cmd_report() -> None:
    s = summarize()
    chart_dir = os.environ.get("EVAL_RESULTS_DIR") or HERE
    with open(os.path.join(chart_dir, "chart_business.svg" if _BUSINESS else "chart.svg"), "w") as f:
        f.write(chart_svg(s))
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump({f"{g}|{a}": v for (g, a), v in s.items()}, f, indent=1)
    diag = checker_diagnostics()
    if diag:
        with open(os.path.join(RESULTS, "checker_diagnostics.json"), "w") as f:
            json.dump(diag, f, indent=1)
        print("checker:", json.dumps(diag))
    cal = calibration()
    if cal:
        with open(os.path.join(RESULTS, "calibration.json"), "w") as f:
            json.dump(cal, f, indent=1)
        print("calibration:", json.dumps(cal))
    print("Wrote eval/chart.svg and results/summary.json")
    print(json.dumps({f"{g}|{a}": v for (g, a), v in s.items()}, indent=1))
    ag = agreement()
    if ag:
        print("agreement:", json.dumps({k: v for k, v in ag.items() if k != "rows"}))


if __name__ == "__main__":
    cmds = {"answer": cmd_answer, "arm_c": cmd_arm_c, "arm_d": cmd_arm_d, "arm_e": cmd_arm_e, "arm_f": cmd_arm_f,
            "judge": cmd_judge, "sample": cmd_sample,
            "agree": cmd_agree, "report": cmd_report}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        print(__doc__)
        raise SystemExit(2)
    if BACKEND == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("EVAL_BACKEND=openrouter needs OPENROUTER_API_KEY in .env.")
    if BACKEND != "openrouter" and sys.argv[1] in ("answer", "arm_c", "arm_d", "arm_e", "arm_f", "judge") and not (os.environ.get("GROQ_API_KEY") and
                                                    (os.environ.get("TAVILY_API_KEY") or sys.argv[1] == "judge")):
        if not providers.fake_mode():
            raise SystemExit("Set GROQ_API_KEY and TAVILY_API_KEY in .env first.")
    cmds[sys.argv[1]]()
