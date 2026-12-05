"""Arm E (v3 check) rules: forecasts/premise handling, missing details, MEDIUM."""
import json

import agent

RES = [{"title": f"r{i}", "url": f"https://e.com/{i}", "content": "x"} for i in range(5)]


def fake(raw):
    return lambda system, user, mt, eff: json.dumps(raw) if "fact checker" in system else "REWRITTEN"


def check(raw, answer="X"):
    return agent.check_answers("q", RES, {"B": answer}, llm=fake(raw), n_sources=5, version="e", today="2026-12-05")


def test_future_value_already_declined_is_not_rewritten():
    c = check({"premise": {"ok": False, "note": "Can't be known yet.", "addressed_by": ["B"]}, "claims": [], "missing": []})
    assert not agent.needs_revision(c, "B")
    assert "premise" not in agent.render_note(c, "B").lower()


def test_false_premise_not_addressed_is_rewritten():
    c = check({"premise": {"ok": False, "note": "No second Nobel.", "addressed_by": []},
               "claims": [{"side": "B", "text": "a", "status": "backed", "sources": [1]}]})
    assert agent.needs_revision(c, "B") and c["sides"]["B"]["confidence"]["level"] == "low"


def test_missing_part_caps_high_at_medium_and_triggers_rewrite():
    c = check({"premise": {"ok": True}, "claims": [{"side": "B", "text": "a", "status": "backed", "sources": [1]}],
               "missing": [{"side": "B", "part": "founding year", "in_sources": True, "sources": [2]}]})
    assert c["sides"]["B"]["confidence"]["level"] == "medium"
    assert agent.needs_revision(c, "B")
    new, revs = agent.revise_flagged("q", RES, {"B": "X"}, c, llm=fake({"premise": {"ok": True}, "claims": []}), n_sources=5)
    assert revs["B"]["answer"] == "REWRITTEN" and new["version"] == "e"
    assert any("missing detail" in r for r in revs["B"]["reasons"])


def test_missing_part_not_in_sources_is_noted_not_rewritten():
    c = check({"premise": {"ok": True}, "claims": [{"side": "B", "text": "a", "status": "backed", "sources": [1]}],
               "missing": [{"side": "B", "part": "CFO name", "in_sources": False, "sources": []}]})
    assert not agent.needs_revision(c, "B")
    assert "Not answered: CFO name" in agent.render_note(c, "B")


def test_arm_d_unchanged():
    c = agent.check_answers("q", RES, {"B": "X"}, llm=fake({"premise": {"ok": True},
                            "claims": [{"side": "B", "text": "a", "status": "backed", "sources": [1]}]}))
    assert "version" not in c and "missing" not in c["sides"]["B"]
    assert c["sides"]["B"]["confidence"]["level"] == "high"
