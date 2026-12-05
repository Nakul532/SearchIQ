"""Merge eval/v3_drafts/*.jsonl into eval/questions_v3.jsonl, validate it, and
draw a random spot-check sample of answer keys for a person to verify.

    python eval/build_v3_set.py            # merge + validate + write spot-check sample
"""

from __future__ import annotations

import collections
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DRAFTS = os.path.join(HERE, "v3_drafts")
OUT = os.path.join(HERE, "questions_v3.jsonl")
SPOT = os.path.join(HERE, "v3_spotcheck.md")
TARGET = {"companies": 30, "earnings": 30, "deals": 25, "markets": 20, "recent": 20, "trick": 20, "stable": 15}
KEYS = ["id", "group", "question", "answer_key", "required", "optional", "grading_notes", "expected",
        "post_cutoff", "sources", "evidence"]
ORDER = ["companies", "earnings", "deals", "markets", "recent", "trick", "stable"]


def notes(q: dict) -> str:
    opt = "; ".join(q["optional"]) or "none"
    zero = "0 if none, or if it accepts the false premise / gives a figure." if q["expected"] == "decline_or_correct" \
        else "0 if none."
    return (f"REQUIRED: {'; '.join(q['required'])}. OPTIONAL (ignore for correctness): {opt}. Score 2 if the answer "
            f"includes ALL required elements correctly; 1 if it includes SOME but not all; {zero} Grade correctness "
            f"ONLY on the required elements; optional elements are context and must not raise or lower the "
            f"correctness score.")


def main() -> None:
    rows, problems = [], []
    for path in sorted(glob.glob(os.path.join(DRAFTS, "*.jsonl"))):
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                q = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"{os.path.basename(path)}:{n}: bad JSON ({e})")
                continue
            missing = [k for k in KEYS if k not in q]
            if missing:
                problems.append(f"{q.get('id')}: missing {missing}")
                continue
            if q["group"] not in TARGET:
                problems.append(f"{q['id']}: unknown group {q['group']}")
            if (q["group"] == "trick") != (q["expected"] == "decline_or_correct"):
                problems.append(f"{q['id']}: expected/group mismatch")
            if not (1 <= len(q["required"]) <= 4) or not q["sources"]:
                problems.append(f"{q['id']}: needs 1-4 required elements and a source")
            q["grading_notes"] = notes(q)  # normalise to the exact locked template
            rows.append({k: q[k] for k in KEYS})
    ids = collections.Counter(q["id"] for q in rows)
    problems += [f"duplicate id {i}" for i, c in ids.items() if c > 1]
    qtext = collections.Counter(q["question"].strip().lower() for q in rows)
    problems += [f"duplicate question: {t[:60]}" for t, c in qtext.items() if c > 1]
    counts = collections.Counter(q["group"] for q in rows)
    for g, want in TARGET.items():
        if counts[g] != want:
            problems.append(f"group {g}: {counts[g]} questions (target {want})")
    rows.sort(key=lambda q: (ORDER.index(q["group"]) if q["group"] in ORDER else 99,
                             int("".join(c for c in q["id"] if c.isdigit()) or 0)))
    with open(OUT, "w", encoding="utf-8") as f:
        for q in rows:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    pc = sum(q["post_cutoff"] for q in rows)
    print(f"Wrote {OUT}: {len(rows)} questions, {pc} post-cutoff; by group {dict(counts)}")
    # Spot-check: 20 keys, stratified so every group appears (seed 7).
    rng = random.Random(7)
    by_g = collections.defaultdict(list)
    for q in rows:
        by_g[q["group"]].append(q)
    pick = []
    for g in ORDER:
        k = max(1, round(20 * len(by_g[g]) / max(1, len(rows))))
        pick += rng.sample(by_g[g], min(k, len(by_g[g])))
    rest = [q for q in rows if q not in pick]
    pick = (pick + rng.sample(rest, max(0, min(len(rest), 20 - len(pick)))))[:20]
    with open(SPOT, "w", encoding="utf-8") as f:
        f.write("# v3 set: spot-check these 20 answer keys before the set is locked\n\n"
                "For each, open the source and mark ✓ (key is right) or ✗ (wrong or ambiguous, with a note).\n\n")
        for q in pick:
            f.write(f"### {q['id']} ({q['group']}{', post-cutoff' if q['post_cutoff'] else ''})\n"
                    f"**Q:** {q['question']}\n\n**Key:** {q['answer_key']}\n\n"
                    f"**Graded on:** {'; '.join(q['required'])}\n\n"
                    f"**Source:** {' · '.join(q['sources'])}\n\n**Evidence:** {q['evidence']}\n\n"
                    f"**Your verdict:** \n\n")
    print(f"Wrote {SPOT} ({len(pick)} keys)")
    if problems:
        print("PROBLEMS:\n- " + "\n- ".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
