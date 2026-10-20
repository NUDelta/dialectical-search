"""
Tests for value_search.py (v3). Run:  pytest -q

They cover the pure helpers, the level spread, the ordering (centering, concreteness removal, mixing),
the rules on queued changes and on closing a moment, and the whole lifecycle on the mock backend.
No model needed.
"""
import json
from pathlib import Path

import pytest

import value_search as vs


# ---- helpers ----------------------------------------------------------------------------
def test_fill_only_replaces_known_names():
    out = vs.fill('x={a} json={"name": "k"} keep={b}', a="1")
    assert out == 'x=1 json={"name": "k"} keep={b}'


def test_parse_json_repairs_small_model_slips():
    # a doubled quote before a key (qwen3:8b did this in the invitations step); empty strings survive
    assert vs.parse_json('[{"value": "A", "near": ""}, {""value": "B", "near": ""}]') == [
        {"value": "A", "near": ""}, {"value": "B", "near": ""}]
    assert vs.parse_json('{"a"": 1, "b": [1, 2,],}') == {"a": 1, "b": [1, 2]}


def test_parse_json_keeps_the_items_that_parse():
    assert vs.parse_json('[{"value": "A"}, {"value": B}, {"value": "C"}]') == [{"value": "A"}, {"value": "C"}]
    assert vs.parse_json('[{"value": "A"}, {"value": "B", "invitation": "cut off he') == [{"value": "A"}]
    with pytest.raises(ValueError):
        vs.parse_json('{"value": B}')


def test_parse_json_skips_thinking_and_prose():
    assert vs.parse_json("<think>hmm</think>Sure: {\"a\": 1} trailing") == {"a": 1}
    assert vs.parse_json("here you go\n[1, 2]\n") == [1, 2]
    with pytest.raises(ValueError):
        vs.parse_json("no json here")


def test_tag_tolerates_missing_close():
    assert vs.tag("<message>hi</message>", "message") == "hi"
    assert vs.tag("<message>cut off", "message") == "cut off"
    assert vs.tag("nothing", "message") is None


@pytest.mark.parametrize("name,vague", [
    ("Joy and fun", True), ("Fun", True), ("Love of the game", True), ("Growth mindset", True),
    ("Creative play", False), ("Flow", False), ("Footwork", False), ("Game sense", False), ("", False),
])
def test_is_vague(name, vague):
    assert vs.is_vague(name) is vague


def test_plain_strips_category_labels():
    assert vs.plain("constraint: for one game, only pass.") == "For one game, only pass."
    assert vs.plain("**Attention** — keep an eye on the rim.") == "Keep an eye on the rim."
    assert vs.plain("Next time, try this.") == "Next time, try this."


def test_match_name_and_repair_order():
    names = ["Grip strength", "Footwork", "Flow"]
    assert vs.match_name("grip strenght", names) == "Grip strength"
    assert vs.match_name("", names) is None
    assert vs.repair_order(["Flow", "flow", "nonsense", "Footwork"], names) == ["Flow", "Footwork", "Grip strength"]


def test_hops_neighbours_and_kinds():
    order = ["a", "b", "c", "d", "e", "f", "g", "h"]
    assert vs.hops_from(order, "a") == {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 3, "g": 2, "h": 1}
    assert vs.neighbours(order, "a") == ("h", "b")
    assert vs.suggested_kind(order, "a", "a") == "inversion"
    assert vs.suggested_kind(order, "a", "b") == "constraint"
    assert vs.suggested_kind(order, "a", "h") == "attention"
    assert vs.suggested_kind(order, "a", "e") == "stance"


# ---- levels and the spread -----------------------------------------------------------------
def _vals(levels, names=None):
    return [{"name": names[i] if names else f"v{i}", "description": "d", "relation": "r", "level": lv, "inside": f"inside {i}"}
            for i, lv in enumerate(levels)]


def test_spread_ok():
    assert vs.spread_problems(_vals([1, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5])) == []


def test_spread_reports_each_problem():
    probs = vs.spread_problems(_vals([3] * 10))
    assert any("level 1-2" in p for p in probs) and any("level 4-5" in p for p in probs) and any("level 3" in p for p in probs)
    probs = vs.spread_problems(_vals([1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 5]))
    assert any("4 values at level 1-2" in p for p in probs)
    probs = vs.spread_problems(_vals([1, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5]), aspect="v4")
    assert any("must be level 1-2" in p for p in probs)
    assert any("in total" in p for p in vs.spread_problems(_vals([1, 2, 3, 3, 3, 3, 3, 4])))


def test_level_of_is_robust():
    assert vs.level_of({"level": "4"}) == 4
    assert vs.level_of({"level": 9}) == 5
    assert vs.level_of({"level": None}) == 3
    assert vs.level_of({}) == 3


# ---- ordering ---------------------------------------------------------------------------
def test_best_cycle_recovers_a_ring():
    import math
    import numpy as np

    n = 8
    pts = [(math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)) for k in range(n)]
    S = np.array([[math.cos(math.atan2(*reversed(p)) - math.atan2(*reversed(q))) for q in pts] for p in pts])
    cyc, score = vs.best_cycle(S)
    steps = {(cyc[(i + 1) % n] - cyc[i]) % n for i in range(n)}
    assert steps in ({1}, {n - 1})
    assert score == pytest.approx(n * math.cos(2 * math.pi / n))


def test_two_opt_improves_a_bad_tour():
    import numpy as np

    S = np.array([[1.0, 0.9, 0.1, 0.9], [0.9, 1.0, 0.9, 0.1], [0.1, 0.9, 1.0, 0.9], [0.9, 0.1, 0.9, 1.0]])
    bad = [0, 2, 1, 3]
    assert vs.cycle_score(vs.two_opt(bad, S), S) == pytest.approx(3.6)


def test_similarity_matrix_centers_and_removes_concreteness():
    import numpy as np

    # four vectors: a shared component (col 0), a "concreteness" axis (col 1), and the real signal (cols 2-3)
    vecs = [[5, 1, 1, 0], [5, 1, 0, 1], [5, -1, 1, 0], [5, -1, 0, 1]]
    levels = [1, 2, 5, 4]
    S = vs.similarity_matrix(vecs, levels)
    # after centering and projecting out concreteness, v0 is like v2 (both "col 2") and unlike v1
    assert S[0, 2] > S[0, 1]
    assert np.allclose(np.diag(S), 1)


def test_mixing_penalty_keeps_concrete_values_apart():
    # three concrete values that are near-identical in the embedding; without the penalty they'd cluster
    names = ["skill A", "skill B", "skill C", "open X", "open Y"] + [f"mid{i}" for i in range(6)]
    levels = [1, 1, 2, 5, 4] + [3] * 6
    vals = _vals(levels, names)
    for v in vals:
        v["inside"] = "technique drills reps" if v["name"].startswith("skill") else f"something about {v['name']}"
    order, _, _ = vs.order_by_embeddings(vals, vs.MockBackend(), "sport")
    assert sorted(order) == sorted(names)
    assert vs.adjacent_same_band(order, vals) == []


def test_embed_text_uses_prefix_activity_and_inside():
    t = vs.embed_text("basketball", {"name": "Passing", "inside": "seeing where everyone is"})
    assert t.startswith("clustering: In basketball: seeing where everyone is")
    t = vs.embed_text("basketball", {"name": "Passing", "description": "d", "relation": "r"})
    assert "d r" in t  # falls back when inside is missing


# ---- prompt 2 backstops ------------------------------------------------------------------
class ReplayBackend:
    def __init__(self, *replies):
        self.replies, self.prompts, self.model = list(replies), [], "replay"

    def complete(self, prompt, step="", max_tokens=0):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def _good_levels():
    return [1, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5]


def test_prompt_2_retries_on_catch_all_and_bad_spread():
    bad = _vals([3] * 9 + [3], names=[f"Value {i}" for i in range(9)] + ["Joy and fun"])
    good = _vals(_good_levels(), names=[f"Value {i}" for i in range(11)])
    b = ReplayBackend(json.dumps(bad), json.dumps(good))
    values, _ = vs.run_prompt_2(b, "bouldering", "Value 0")
    assert [v["name"] for v in values] == [f"Value {i}" for i in range(11)]
    assert "catch-all" in b.prompts[1] and "level" in b.prompts[1]


def test_prompt_2_keeps_the_better_list_when_retry_is_worse():
    first = _vals([1, 1, 1, 3, 3, 3, 3, 3, 3, 4, 5], names=[f"V{i}" for i in range(11)])  # one problem
    worse = _vals([3] * 11, names=[f"W{i}" for i in range(11)])                           # three problems
    b = ReplayBackend(json.dumps(first), json.dumps(worse))
    values, _ = vs.run_prompt_2(b, "bouldering", "V0")
    assert [v["name"] for v in values] == [f"V{i}" for i in range(11)]


# ---- the whole lifecycle on the mock -------------------------------------------------------
@pytest.fixture
def journal(tmp_path):
    llm = vs.MockBackend()
    j = vs.open_journal("mock", llm, llm, "I'm getting into bouldering and want stronger fingers",
                        "bouldering", "grip strength", out=str(tmp_path))
    return j, llm


def test_open_journal_builds_a_complete_state(journal):
    j, _ = journal
    names = [v["name"] for v in j["values"]]
    assert 10 <= len(names) <= 12 and sorted(j["order"]) == sorted(names)
    assert j["current_vertex"] == "Grip strength" and j["order_mode"] == "embed"
    assert vs.spread_problems(j["values"], j["aspect"]) == []
    assert vs.adjacent_same_band(j["order"], j["values"]) == []
    assert all(v.get("invitations") and v.get("find") for v in j["values"])
    assert not any(vs.KIND_WORDS.search(i["invitation"]) for v in j["values"] for i in v["invitations"])
    m = vs.current_moment(j)
    assert m and m["number"] == 1 and m["cards"] == vs.moment_cards(j) and m["cards"][0] == "Grip strength"
    assert set(m["cards"]) <= set(j["explored"])
    d = Path(j["dir"])
    assert (d / "polygon.png").exists() and (d / "journal.md").exists() and (d / "journal.json").exists()
    assert vs.list_journals(d.parent)[0]["state"].startswith("Moment 1 · open")


def test_reflections_gate_closing(journal):
    j, llm = journal
    m = vs.current_moment(j)
    assert vs.can_close(j) == (False, vs.can_close(j)[1]) and not vs.can_close(j)[0]
    with pytest.raises(ValueError):
        vs.close_moment(j, llm)
    with pytest.raises(ValueError):
        vs.set_reflection(j, "Facing fear", "not a card")
    vs.set_reflection(j, m["cards"][0], "noticed my fingers")
    assert not vs.can_close(j)[0]
    vs.set_reflection(j, m["cards"][1], "liked it")
    ok, msg = vs.can_close(j)
    assert ok and "2 of 3" in msg
    vs.set_reflection(j, m["cards"][2], "x")
    assert vs.can_close(j) == (True, "")
    vs.set_reflection(j, m["cards"][2], "   ")  # clearing one takes it back to two
    assert "2 of 3" in vs.can_close(j)[1]


def test_chat_queues_and_never_applies(journal):
    j, llm = journal
    before = (list(j["values"]), list(j["starred"]), j["current_vertex"])
    reply, queued = vs.chat_turn(j, llm, "the best part was teaching someone the heel hook")
    assert "<polygon_update>" not in reply and len(queued) == 1 and queued[0]["type"] == "add"
    assert queued[0]["status"] == "pending" and queued[0]["reason"]
    reply, queued = vs.chat_turn(j, llm, "the beta trading really resonates")
    assert queued[0]["type"] == "star" and queued[0]["value"] == "Community and shared beta"
    assert (list(j["values"]), list(j["starred"]), j["current_vertex"]) == before  # nothing applied
    # the same proposal isn't queued twice
    _, again = vs.chat_turn(j, llm, "the beta trading really resonates")
    assert again == []


def test_keep_deny_and_focus_now(journal):
    j, llm = journal
    _, (q_add,) = vs.chat_turn(j, llm, "teaching someone the heel hook was great")
    _, (q_star,) = vs.chat_turn(j, llm, "the beta trading resonates")
    _, (q_focus,) = vs.chat_turn(j, llm, "I want to focus on route reading")
    vs.decide_queued(j, q_add["id"], True)
    vs.decide_queued(j, q_star["id"], False)
    assert q_add["status"] == "kept" and q_star["status"] == "denied"
    assert j["denied"][0]["value"] == "Community and shared beta"
    assert j["current_vertex"] == "Grip strength"
    vs.decide_queued(j, q_focus["id"], True)
    assert q_focus["status"] == "applied" and j["current_vertex"] == "Route reading"
    assert vs.current_moment(j)["moved_by_user"] is True
    # a denied change isn't re-queued this moment
    _, again = vs.chat_turn(j, llm, "the beta trading resonates")
    assert again == []
    # the prompt tells the model what's queued and what was denied
    p = vs.build_chat_prompt(j)
    assert "add Teaching a move" in p and "mark Community and shared beta" in p


def test_close_applies_kept_changes_and_the_reflections(journal):
    j, llm = journal
    m = vs.current_moment(j)
    _, (q_add,) = vs.chat_turn(j, llm, "teaching someone the heel hook was great")
    _, (q_ren,) = vs.chat_turn(j, llm, "I call it the hang")
    vs.decide_queued(j, q_add["id"], True)
    vs.decide_queued(j, q_ren["id"], True)
    vs.set_reflection(j, m["cards"][0], "fingers deciding before feet")
    vs.set_reflection(j, m["cards"][1], "I loved this and want more of it, honestly the best part of the week")
    vs.set_reflection(j, m["cards"][2], "didn't get there")
    closed = vs.close_moment(j, llm)
    assert closed["closed"] and closed["number"] == 1
    kinds = [(a["type"], a["from"]) for a in closed["applied"]]
    assert ("add", "chat") in kinds and ("rename", "chat") in kinds and ("star", "reflections") in kinds
    assert ("focus", "reflections") in kinds  # the person didn't move, so the model's suggestion stands
    assert closed["changed"] and closed["note"]
    names = [v["name"] for v in j["values"]]
    assert "Teaching a move" in names and "Connection to place" not in names and len(names) == 12
    assert next(v for v in j["values"] if v["name"] == "Teaching a move")["invitations"]
    assert next(v for v in j["values"] if v["name"] == "Community and shared beta")["user_name"] == "the hang"
    assert m["cards"][1] in j["starred"]
    assert vs.adjacent_same_band(j["order"], j["values"]) == []
    m2 = vs.current_moment(j)
    assert m2["number"] == 2 and m2["cards"][0] == j["current_vertex"] == closed["applied"][-1]["value"]
    assert q_add["status"] == "applied"


def test_person_move_wins_over_model_at_close(journal):
    j, llm = journal
    m = vs.current_moment(j)
    vs.move_focus(j, "Facing fear")
    for n in m["cards"]:
        vs.set_reflection(j, n, "I loved every bit of this and want more of it for sure")
    vs.close_moment(j, llm)
    assert j["current_vertex"] == "Facing fear"
    assert vs.current_moment(j)["cards"][0] == "Facing fear"


def test_slot_limit_and_rollover(journal):
    j, llm = journal
    m = vs.current_moment(j)
    # three kept adds: only two may apply per moment; the third rolls over as pending
    for i in range(3):
        m["queued"].append({"id": f"q{i+1}", "type": "add", "name": f"New {i}", "status": "kept", "replaces": None,
                            "reason": "", "time": vs.now(),
                            "new": {"name": f"New {i}", "description": "d", "relation": "r", "level": 3, "inside": "x"}})
    for n in m["cards"]:
        vs.set_reflection(j, n, "fine")
    closed = vs.close_moment(j, llm)
    adds = [a for a in closed["applied"] if a["type"] == "add"]
    assert len(adds) == vs.MAX_SLOT_CHANGES and len(j["values"]) == 12
    m2 = vs.current_moment(j)
    assert [q["name"] for q in m2["queued"]] == ["New 2"] and m2["queued"][0]["status"] == "pending"


def test_protected_values_are_never_replaced(journal):
    j, llm = journal
    j["starred"].append("Flow")
    protected = {j["current_vertex"], "Flow"}
    rep = vs._apply_add(j, {"name": "Brand new", "description": "d", "relation": "r", "level": 3, "inside": "x"},
                        "Flow", protected)
    assert rep not in protected and rep is not None
    assert "Flow" in [v["name"] for v in j["values"]] and j["current_vertex"] in [v["name"] for v in j["values"]]
    assert vs._apply_add(j, {"name": "Joy and fun", "description": "d", "relation": "r"}, None, protected) is None
    assert vs._apply_add(j, {"name": "footwork", "description": "d", "relation": "r"}, None, protected) is None


def test_reload_and_list(journal):
    j, llm = journal
    vs.chat_turn(j, llm, "hello")
    vs.set_reflection(j, vs.current_moment(j)["cards"][0], "a note")
    again = vs.load_journal(Path(j["dir"]) / "journal.json")
    assert again["chat"] == j["chat"] and again["moments"] == j["moments"]
    found = vs.list_journals(Path(j["dir"]).parent)
    assert found[0]["dir"] == j["dir"] and "1 of 3" in found[0]["state"]


def test_second_journal_for_the_same_activity_gets_its_own_folder(tmp_path):
    llm = vs.MockBackend()
    a = vs.open_journal("mock", llm, llm, "x", "bouldering", "grip strength", out=str(tmp_path))
    b = vs.open_journal("mock", llm, llm, "x", "bouldering", "grip strength", out=str(tmp_path))
    assert a["dir"] != b["dir"] and Path(b["dir"]).exists()


def test_reorder_by_model_when_embeddings_are_off(journal):
    j, llm = journal
    j["order_mode"] = "model"
    j["order"] = list(reversed(j["order"]))
    vs.reorder(j, llm)
    assert sorted(j["order"]) == sorted(v["name"] for v in j["values"])
    assert j["order_model"] == j["order"]
