"""
Tests for value_search.py. Run:  pytest -q

They cover the pure helpers, the rules the code enforces on the model's replies, and the
whole flow on the mock backend (search -> deepen -> chat -> swap -> rename). No model needed.
"""
import json
from pathlib import Path

import pytest

import value_search as vs


# ---- helpers ----------------------------------------------------------------------------
def test_fill_only_replaces_known_names():
    out = vs.fill('x={a} json={"name": "k"} keep={b}', a="1")
    assert out == 'x=1 json={"name": "k"} keep={b}'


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
    ("The journey", True), ("Pure enjoyment", True),
    ("Creative play", False), ("Flow", False), ("Footwork", False), ("Community and shared beta", False),
    ("Game sense", False), ("", False),
])
def test_is_vague(name, vague):
    assert vs.is_vague(name) is vague


def test_match_name_and_repair_order():
    names = ["Grip strength", "Footwork", "Flow"]
    assert vs.match_name("grip strenght", names) == "Grip strength"
    assert vs.match_name("", names) is None
    assert vs.repair_order(["Flow", "flow", "nonsense", "Footwork"], names) == ["Flow", "Footwork", "Grip strength"]


def test_hops_and_neighbours():
    order = ["a", "b", "c", "d", "e"]
    assert vs.hops_from(order, "a") == {"a": 0, "b": 1, "c": 2, "d": 2, "e": 1}
    assert vs.neighbours(order, "a") == ("e", "b")
    assert vs.neighbours(order, "c") == ("b", "d")


def test_suggested_kind_by_distance():
    order = ["a", "b", "c", "d", "e", "f", "g", "h"]
    assert vs.suggested_kind(order, "a", "a") == "inversion"
    assert vs.suggested_kind(order, "a", "b") == "constraint"   # clockwise side
    assert vs.suggested_kind(order, "a", "h") == "attention"    # the other side
    assert vs.suggested_kind(order, "a", "e") == "stance"       # far side


# ---- ordering ---------------------------------------------------------------------------
def test_best_cycle_recovers_a_ring():
    """Points on a circle: the best cycle visits them in circular order."""
    import math
    import numpy as np

    n = 8
    pts = [(math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)) for k in range(n)]
    S = np.array([[math.cos(math.atan2(*reversed(p)) - math.atan2(*reversed(q))) for q in pts] for p in pts])
    cyc, score = vs.best_cycle(S)
    # successive vertices differ by exactly one step around the circle
    steps = {(cyc[(i + 1) % n] - cyc[i]) % n for i in range(n)}
    assert steps in ({1}, {n - 1})
    assert score == pytest.approx(n * math.cos(2 * math.pi / n))


def test_two_opt_improves_a_bad_tour():
    import numpy as np

    S = np.array([[1.0, 0.9, 0.1, 0.9], [0.9, 1.0, 0.9, 0.1], [0.1, 0.9, 1.0, 0.9], [0.9, 0.1, 0.9, 1.0]])
    bad = [0, 2, 1, 3]  # crosses the square
    assert vs.cycle_score(vs.two_opt(bad, S), S) == pytest.approx(3.6)


def test_order_by_embeddings_with_mock():
    values = [{"name": f"v{i}", "description": f"word{i} shared", "relation": ""} for i in range(5)]
    order, score, S = vs.order_by_embeddings(values, vs.MockBackend())
    assert sorted(order) == [v["name"] for v in values]
    assert S.shape == (5, 5)


# ---- prompt 2 backstop ------------------------------------------------------------------
class ReplayBackend:
    """Returns the given replies in turn, whatever the prompt."""

    def __init__(self, *replies):
        self.replies, self.prompts, self.model = list(replies), [], "replay"

    def complete(self, prompt, step="", max_tokens=0):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def _values(names):
    return json.dumps([{"name": n, "description": "d", "relation": "r"} for n in names])


def test_prompt_2_retries_once_on_catch_all_values():
    clean = [f"Value {i}" for i in range(10)]
    b = ReplayBackend(_values(clean[:9] + ["Joy and fun"]), _values(clean))
    values, _ = vs.run_prompt_2(b, "bouldering", "grip strength")
    assert [v["name"] for v in values] == clean
    assert "Joy and fun" in b.prompts[1] and "catch-all" in b.prompts[1]


def test_prompt_2_drops_leftover_catch_alls_when_enough_remain():
    clean = [f"Value {i}" for i in range(10)]
    b = ReplayBackend(_values(clean + ["Fun"]), _values(clean + ["Fun"]))
    values, _ = vs.run_prompt_2(b, "bouldering", "grip strength")
    assert "Fun" not in [v["name"] for v in values] and len(values) == 10


# ---- the whole flow on the mock backend --------------------------------------------------
@pytest.fixture
def run(tmp_path):
    llm = vs.MockBackend()
    r = vs.run_search("mock", llm, llm, "I'm getting into bouldering and want stronger fingers",
                      "bouldering", "grip strength", out=str(tmp_path))
    return r, llm


def test_search_builds_a_complete_run(run):
    r, _ = run
    names = [v["name"] for v in r["values"]]
    assert 10 <= len(names) <= 12
    assert sorted(r["order"]) == sorted(names)
    assert r["current_vertex"] == "Grip strength"
    assert r["order_mode"] == "embed" and r["order_model"] and r["order_embed"]
    assert set(r["similarity"]) == {"embed_order", "model_order"}
    assert all(v.get("invitations") and v.get("find") for v in r["values"])
    hops = vs.hops_from(r["order"], r["current_vertex"])
    assert all(bool(v.get("near")) == (hops[v["name"]] in (1, 2)) for v in r["values"])
    focus = next(v for v in r["values"] if v["name"] == "Grip strength")
    assert focus["invitations"][0]["kind"] == "inversion"
    d = Path(r["run_dir"])
    assert (d / "polygon.png").exists() and (d / "message.md").exists()
    assert json.loads((d / "session.json").read_text())["turns"][0]["type"] == "search"


def test_deepen_moves_focus_and_keeps_the_order(run):
    r, llm = run
    before = list(r["order"])
    left, _ = vs.neighbours(r["order"], r["current_vertex"])
    msg = vs.deepen(r, llm, left)
    assert r["current_vertex"] == left and r["explored"] == [left]
    assert r["order"] == before
    assert len(next(v for v in r["values"] if v["name"] == left)["invitations"]) >= 2
    assert msg and r["focused"][-1]["value"] == left
    assert r["turns"][-1]["type"] == "deepen"


def test_chat_applies_star_swap_and_rename_within_the_rules(run):
    r, llm = run
    reply, applied = vs.chat_turn(r, llm, "I like hanging out at the gym")
    assert reply and applied == {}
    reply, applied = vs.chat_turn(r, llm, "yeah the beta trading resonates")
    assert "<polygon_update>" not in reply
    assert applied["star"] == ["Community and shared beta"]
    assert applied["add"] == [{"name": "Teaching a move", "replaces": "Connection to place"}]
    assert applied["rename"] == {"Community and shared beta": "the hang"}
    names = [v["name"] for v in r["values"]]
    assert "Teaching a move" in names and "Connection to place" not in names and len(names) == 12
    assert sorted(r["order"]) == sorted(names)
    new = next(v for v in r["values"] if v["name"] == "Teaching a move")
    assert new["invitations"]  # the swapped-in value got an invitation
    assert [t["type"] for t in r["turns"]] == ["search", "chat", "swap", "chat"]


def test_update_rules_protect_focus_starred_and_renamed(run):
    r, llm = run
    r["starred"].append("Flow")
    vs.rename_value(r, "Footwork", "quiet feet")
    update = {"add": [
        {"name": "New one", "description": "d", "relation": "r", "replaces": "Grip strength"},  # the focus
        {"name": "New two", "description": "d", "relation": "r", "replaces": "Flow"},          # starred
        {"name": "New three", "description": "d", "relation": "r", "replaces": "Footwork"},    # renamed
    ], "star": ["nonsense value"], "current_vertex": "Flow"}
    applied = vs.apply_polygon_update(r, update, llm)
    # at most 2 adds per turn; none may replace a protected value; the polygon is full, so they're dropped
    assert applied["add"] == [] and set(applied["dropped"]) == {"New one", "New two"}
    assert applied["star"] == []
    assert applied["current_vertex"] == "Flow" and "Flow" in r["explored"]
    assert len(r["values"]) == 12


def test_update_appends_when_the_polygon_has_room(run):
    r, llm = run
    r["values"] = r["values"][:10]
    r["order"] = [n for n in r["order"] if n in {v["name"] for v in r["values"]}]
    applied = vs.apply_polygon_update(r, {"add": [{"name": "Spotting well", "description": "d", "relation": "r"}]}, llm)
    assert applied["add"] == [{"name": "Spotting well", "replaces": None}]
    assert len(r["values"]) == 11 and "Spotting well" in r["order"]


def test_update_rejects_catch_all_and_duplicate_values(run):
    r, llm = run
    applied = vs.apply_polygon_update(r, {"add": [
        {"name": "Joy and fun", "description": "d", "relation": "r", "replaces": "Flow"},
        {"name": "footwork", "description": "d", "relation": "r", "replaces": "Flow"},
    ]}, llm)
    assert applied["add"] == [] and set(applied["dropped"]) == {"Joy and fun", "footwork"}


def test_rename_and_reload(run):
    r, _ = run
    vs.rename_value(r, "Footwork", "quiet feet")
    assert vs.display_name(next(v for v in r["values"] if v["name"] == "Footwork")) == "quiet feet"
    vs.rename_value(r, "Footwork", "")
    assert "user_name" not in next(v for v in r["values"] if v["name"] == "Footwork")
    again = vs.load_run(Path(r["run_dir"]) / "session.json")
    assert again["values"] == r["values"] and again["turns"][-1]["type"] == "rename"
    assert vs.list_runs(Path(r["run_dir"]).parent)[0] == Path(r["run_dir"])


def test_reorder_by_model_when_embeddings_are_off(run):
    r, llm = run
    r["order_mode"] = "model"
    r["order"] = list(reversed(r["order"]))
    vs.reorder(r, llm)
    assert sorted(r["order"]) == sorted(v["name"] for v in r["values"])
    assert r["order_model"] == r["order"]
