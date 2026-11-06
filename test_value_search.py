"""
Tests for value_search.py (v4). Run:  pytest -q

They cover the pure helpers, the move rule's tripwires (is_drill, is_promise) and move_problems, the
clustering (centering, agglomeration, the cycle over centroids), PROMPT MOVES' retry, PROMPT NAME in both
modes, the rules on queued changes and on closing a moment, and the whole lifecycle on the mock backend.
No model needed. The move-rule tests (and the rest, by convention) name no activity that has a ground-truth file.
"""
import hashlib
import json
import math
from pathlib import Path

import re

import numpy as np
import pytest

import value_search as vs

# Most tests below exercise v4's moment (the focus and its two neighbours), which v4 journals and per_value=False still
# use. New journals default to one value per moment (v5); the tests at the end pass per_value=True for that.
vs.PER_VALUE = False


# ---- helpers ----------------------------------------------------------------------------
def test_fill_only_replaces_known_names():
    out = vs.fill('x={a} json={"name": "k"} keep={b}', a="1")
    assert out == 'x=1 json={"name": "k"} keep={b}'


def test_parse_json_repairs_small_model_slips():
    assert vs.parse_json('[{"value": "A", "near": ""}, {""value": "B", "near": ""}]') == [
        {"value": "A", "near": ""}, {"value": "B", "near": ""}]
    assert vs.parse_json('{"a"": 1, "b": [1, 2,],}') == {"a": 1, "b": [1, 2]}


def test_parse_json_keeps_the_items_that_parse():
    assert vs.parse_json('[{"value": "A"}, {"value": B}, {"value": "C"}]') == [{"value": "A"}, {"value": "C"}]
    assert vs.parse_json('[{"value": "A"}, {"value": "B", "try": "cut off he') == [{"value": "A"}]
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


def test_plain_strips_tag_labels_but_not_verbs():
    assert vs.plain("constraint: for one game, only pass.") == "For one game, only pass."
    assert vs.plain("**Attention** — keep an eye on the door.") == "Keep an eye on the door."
    assert vs.plain("[condition] Only go when someone is behind you.") == "Only go when someone is behind you."
    assert vs.plain("(loosen) You don't have to call every one.") == "You don't have to call every one."
    assert vs.plain("Kind: notice — watch where the sound comes from.") == "Watch where the sound comes from."
    assert vs.plain("Notice where the others are looking.") == "Notice where the others are looking."
    assert vs.plain("Pair up with whoever is nearest.") == "Pair up with whoever is nearest."
    assert vs.plain("Next time, try this.") == "Next time, try this."
    assert vs.has_label("substitute: less of this") and not vs.has_label("Substitute the long pass for the short one")


def test_match_name_and_repair_order():
    names = ["Grip strength", "Footwork", "Flow"]
    assert vs.match_name("grip strenght", names) == "Grip strength"
    assert vs.match_name("", names) is None
    assert vs.repair_order(["Flow", "flow", "nonsense", "Footwork"], names) == ["Flow", "Footwork", "Grip strength"]


def test_hops_and_neighbours():
    order = ["a", "b", "c", "d", "e", "f", "g", "h"]
    assert vs.hops_from(order, "a") == {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 3, "g": 2, "h": 1}
    assert vs.neighbours(order, "a") == ("h", "b")


# ---- the move rule: tripwires and move_problems ---------------------------------------------
def test_is_drill_catches_counts_and_practice_verbs():
    assert vs.is_drill("Do 50 reps of this before you start.")
    assert vs.is_drill("Practise the change 20 times.")
    assert vs.is_drill("practise the change until it is clean")
    assert vs.is_drill("Spend ten minutes of warm-up on it, then go.")
    assert vs.is_drill("You should drill it on your own first")
    assert vs.is_drill("Keep practicing your release between turns.")
    assert vs.is_drill("Spend some time practising it at home.")
    assert vs.is_drill("Try drilling the opening until it sticks.")
    assert not vs.is_drill("When the pace drops, call it out so the others hear you.")
    assert not vs.is_drill("The next time someone sets up beside you, say their name before you move.")
    assert not vs.is_drill("Most of the time the opening passes before anyone speaks.")
    assert not vs.is_drill("A practice set apart from the thing itself is what we are avoiding.")


def test_is_promise_catches_payoffs_not_what_happens():
    assert vs.is_promise("This will improve your timing", "timing")
    assert vs.is_promise("this will make you a stronger player")
    assert vs.is_promise("It helps you with your timing", "timing")
    assert vs.is_promise("you'll get better at it")
    assert not vs.is_promise("If you wait, the gap opens on its own and the others expect you to take it.", "timing")
    assert not vs.is_promise("People who do this say the first pass is for looking, the second is for doing.", "timing")
    assert not vs.is_promise("It helps the group settle before the next part.", "timing")


def _mv(mid, **kw):
    if "try_" in kw:  # `try` is a keyword
        kw["try"] = kw.pop("try_")
    base = {"id": mid, "when": f"When the {mid} situation comes up", "try": f"Try the {mid} thing, out loud.",
            "why": f"Because that is what happens when {mid} is done.", "kind": "do", "who": "solo",
            "phase": "the middle", "op": "extend", "targets": None, "after": None, "to": None, "rank": None,
            "state": "unchecked"}
    base.update(kw)
    return base


def _good_list(n=22):
    moves = [_mv(f"m{i:02d}") for i in range(1, n + 1)]
    moves[0].update(op="condition", targets="aspect")
    moves[1].update(op="loosen", targets="aspect")
    moves[2].update(op="substitute", targets="aspect", to="the setup")
    moves[3].update(after="m05")
    return moves


def test_move_problems_passes_a_good_list_and_names_each_problem():
    moves = _good_list()
    assert vs.move_problems(moves, ["m01", "m02", "m03"], ["the start", "the middle", "the end"], "timing") == []
    bad = _good_list()
    bad[5]["try"] = "Do 50 reps of this."
    bad[6]["why"] = "This will improve your timing."
    bad[7]["op"] = "condition"                     # a condition with no target
    bad[8].update(op="loosen", targets="m09")       # targets a move they haven't said they do
    bad[9]["kind"] = "think"
    bad[10]["when"] = ""
    bad[11].update(after="m13")
    bad[12].update(after="m12")                     # a circle
    bad[13].update(targets="aspect")                # an extend carrying a target
    bad[14]["phase"] = ""
    bad[16]["try"] = "  " + bad[1]["try"].upper() + " "   # the same move again, differently spaced and cased
    probs = vs.move_problems(bad, ["m01", "m01", "zzz"], ["the start", "the middle", "the end"], "timing")
    text = " ".join(probs)
    assert "m17 repeats m02 word for word" in text
    assert 'm06 ("Do 50 reps of this.") is a drill' in text and 'm07\'s "why" ("This will improve your timing.") promises' in text
    assert "m08 is a condition and needs" in text and "m09 targets m09" in text
    assert '"kind" must be' in text and 'm11 has no "when"' in text
    assert '"first" must name' in text and "circle" in text
    assert "m14 has \"op\": \"extend\" and shouldn't carry targets" in text and 'm15: "phase" must be' in text
    assert "moves about something they already do" not in text  # four targets: aspect (m01-m03, m14) is inside 3-5
    few = vs.move_problems(_good_list(10), ["m01", "m02", "m03"], ["a", "b", "c"], "timing")
    assert any("10 moves (I want 20-30)" in p for p in few)
    phases = ["the start", "the middle", "the end"]
    none = vs.move_problems([_mv(f"m{i:02d}") for i in range(1, 23)], ["m01", "m02", "m03"], phases, "timing")
    assert none == ['0 moves about something they already do, with "targets" (I want 3-6)']
    seven = _good_list()
    for i in (3, 4, 5, 6):
        seven[i].update(op="condition", targets="aspect", after=None)
    assert vs.move_problems(seven, ["m01", "m02", "m03"], phases, "timing") == ['7 moves about something they already do, with "targets" (I want 3-6)']
    five = _good_list()
    for i in (3, 4):
        five[i].update(op="condition", targets="aspect", after=None)
    assert vs.move_problems(five, ["m01", "m02", "m03"], phases, "timing") == []


def test_repair_moves_drops_repeats_and_points_references_at_the_kept_move():
    moves = _good_list()
    moves[20]["try"] = moves[6]["try"] + "."                  # m21 repeats m07
    moves[21].update(after="m21")                              # m22 comes after the repeat
    moves[19].update(op="substitute", targets="m21")           # a target that points at the repeat
    phases = ["the start", "the middle", "the end"]
    assert "m21 repeats m07 word for word" in " ".join(vs.move_problems(moves, ["m01", "m02", "m21"], phases, "timing"))
    out, first = vs.repair_moves(moves, ["m01", "m02", "m21"], phases, "timing")
    ids = [m["id"] for m in out]
    assert "m21" not in ids and "m07" in ids and len(ids) == 21
    assert first == ["m01", "m02", "m07"]
    assert next(m for m in out if m["id"] == "m22")["after"] == "m07"
    assert next(m for m in out if m["id"] == "m20")["targets"] is None  # a substitute may only target the aspect
    assert vs.move_problems(out, first, phases, "timing") == []
    # a run whose first reply is one move nine times over: the re-ask is told, and the kept list has it once
    nine = _good_list()
    for i in range(12, 21):
        nine[i]["try"] = nine[6]["try"]
    b = ReplayBackend(_moves_reply(nine), _moves_reply(nine))
    _, kept, fst, _, raws = vs.run_prompt_moves(b, "the activity", "timing", "x")
    assert "m13 repeats m07 word for word" in b.prompts[1] and len(raws) == 2
    assert [m["id"] for m in kept] == [f"m{i:02d}" for i in range(1, 13)] + ["m22"]
    assert len({vs.move_key(m) for m in kept}) == len(kept)


# sha256 of Travis's prompt text at the v3 baseline (commit 728bf39). These stay byte-identical; regenerate them
# only if Travis himself rewrites a prompt.
V3_PROMPT_DIGESTS = {
    "PROMPT_1_EXAMPLE": "ef8c98ea0d7447ba559763d84163234377724d4ea479eb2906bb259e168f0c95",
    "PROMPT_1_FORMAT": "e1c4ad4642e5b9496151bee44ab1810502cf50fa3b88e2ddfa74ebf1ddd74a5a",
    "PROMPT_2_VALUES": "bf0b3c8c2f8dd1335c5682ae48f75c4ed39fec053894bdb05cfce710208cc281",
    "PROMPT_3_POLYGON": "bda5be4b6181e38d1333ff50333bfb139e502f22579da2e38aa72e531c81acda",
    "OPENING_QUESTION": "8c6f3eae2e5096cead12ee4b0c10d69cd7f33acbb77fea569fcebc10b6b48f85",
}


def test_travis_prompts_are_byte_identical_to_v3():
    for name, digest in V3_PROMPT_DIGESTS.items():
        assert hashlib.sha256(getattr(vs, name).encode("utf-8")).hexdigest() == digest, name


def test_tripwires_read_typographic_apostrophes_and_the_check_has_three_answers():
    assert vs.is_promise("you\u2019ll get better at it") and vs.is_promise("it\u2019ll make you a stronger player")
    assert vs.norm_state("yes") is None and vs.norm_state("no") is None and vs.norm_state("have") == "known"


def test_fallback_name_skips_generic_words_and_stays_unique():
    moves = [_mv("m01", try_="Use a crossover to change your direction."), _mv("m02", try_="Use a step-back to make room.")]
    assert vs.fallback_name(moves, []) == "Crossover"            # "use" is the most common word but names nothing
    assert vs.fallback_name(moves, ["Crossover"]) == "Change"
    assert vs.fallback_name([_mv("m03", try_="Use it, then use it again.")], []) == "Use"   # only generic words left
    assert vs.fallback_name([_mv("m04", try_="")], ["Group 1"]) == "Group 2"


def test_op_problems_follows_the_targets_rule():
    moves = _good_list()
    done = _mv("m30", state="done")
    assert vs.op_problems(_mv("x", op="pair", targets="m30"), moves + [done], vs.MODIFY_OPS) == []
    assert vs.op_problems(_mv("x", op="condition", targets="m04"), moves, vs.MODIFY_OPS)      # m04 isn't done
    assert vs.op_problems(_mv("x", op="pair", targets="aspect"), moves, vs.MODIFY_OPS) == []   # the aspect counts as done
    assert vs.op_problems(_mv("x", op="substitute", targets="aspect"), moves) == []
    assert vs.op_problems(_mv("x", op="extend", targets="aspect"), moves)                       # extend never carries targets
    assert vs.op_problems(_mv("x", op="pair", targets="aspect"), moves, vs.MOVES_OPS)           # pair isn't PROMPT MOVES' to use


def test_clean_move_normalises_tags_targets_and_labels():
    mv = vs._clean_move({"id": "m01", "when": "[condition] When it starts", "try": "Kind: notice — watch the others",
                         "why": "Because.", "kind": "Notice", "who": "The Group", "phase": "middle", "op": "Extend",
                         "targets": "aspect", "to": "the setup"}, "m99", ["the start", "the middle"])
    assert mv["when"] == "When it starts" and mv["try"] == "Watch the others"
    assert mv["kind"] == "notice" and mv["who"] == "the group" and mv["op"] == "extend" and mv["phase"] == "the middle"
    assert mv["targets"] == "aspect" and mv["to"] is None and mv["state"] == "unchecked"   # kept, so the re-ask can name it
    sub = vs._clean_move({"when": "w", "try": "t", "why": "y", "op": "substitute", "targets": "Aspect", "to": "the setup"}, "m07")
    assert sub["id"] == "m07" and sub["targets"] == "aspect" and sub["to"] == "the setup"
    assert vs._clean_move({"kind": "do"}, "m01") is None
    phases, moves, first = vs._clean_moves({"phases": ["a", "b", "c"], "moves": [{"when": "w", "try": "t", "why": "y"},
                                                                                 {"id": "m01", "when": "w2", "try": "t2", "why": "y2"}],
                                            "first": ["m01"]})
    assert [m["id"] for m in moves] == ["m02", "m01"] and first == ["m01"]  # the explicit id wins; the fallback never collides
    assert vs.move_by_id({"moves": moves}, "m01")["try"] == "T2"          # plain() capitalises
    # the model's own spelling of ids is canonicalised and `first` / `after` / `targets` follow
    phases, moves, first = vs._clean_moves({"phases": ["a", "b", "c"], "first": ["M03", "M1", "M02"],
                                            "moves": [{"id": "M1", "when": "w", "try": "t", "why": "y"},
                                                      {"id": "M02", "when": "w", "try": "t", "why": "y", "after": "M1"},
                                                      {"id": "M03", "when": "w", "try": "t", "why": "y", "op": "pair", "targets": "M02"},
                                                      {"id": "M02", "when": "dup", "try": "t", "why": "y"}]})
    assert [m["id"] for m in moves] == ["m01", "m02", "m03", "m04"] and first == ["m03", "m01", "m02"]
    assert moves[1]["after"] == "m01" and moves[2]["targets"] == "m02"


def test_ranks_and_within_cluster_order():
    moves = _good_list(6)
    vs.assign_ranks(moves, ["m05", "m02", "m06"])
    assert [m["rank"] for m in moves] == [3, 1, 5, 6, 0, 2]
    moves[4]["after"] = "m03"  # m05 (rank 0) only makes sense after m03
    assert vs.order_cluster_moves(moves) == ["m02", "m06", "m01", "m03", "m05", "m04"]


# ---- clustering and ordering -------------------------------------------------------------
def test_cluster_count_formula():
    assert [vs.cluster_count(n) for n in (20, 22, 25, 30)] == [8, 9, 10, 12]
    assert vs.cluster_count(5) == 5 and vs.cluster_count(100) == 12


def test_agglomerate_recovers_planted_groups_and_lets_an_outlier_sit_alone():
    rng = np.random.default_rng(0)
    vecs = []
    for g in range(3):
        for _ in range(8):
            v = np.zeros(10)
            v[g] = 3
            v[3:] = rng.random(7) * 0.3
            vecs.append(v)
    X = vs.center_unit(vecs)
    assert sorted(vs.agglomerate(X, 3)) == [list(range(0, 8)), list(range(8, 16)), list(range(16, 24))]
    out = np.zeros(10)
    out[9] = 9.0
    groups = vs.agglomerate(vs.center_unit(vecs + [out]), 4)
    assert [24] in groups
    assert np.allclose(np.diag(vs.centroids(X, [[0, 1], [2]]) @ vs.centroids(X, [[0, 1], [2]]).T), 1)


def test_center_unit_removes_the_shared_component():
    vecs = [[5, 1, 0], [5, 0, 1], [5, -1, 0], [5, 0, -1]]
    X = vs.center_unit(vecs)
    assert np.allclose(X[:, 0], 0) and np.allclose(np.linalg.norm(X, axis=1), 1)
    Y = vs.center_unit(vecs + [[5, 1, 0]], n_center=4)  # a query row doesn't shift the mean
    assert np.allclose(Y[4], X[0])


def test_best_cycle_recovers_a_ring():
    n = 8
    pts = [(math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)) for k in range(n)]
    S = np.array([[math.cos(math.atan2(*reversed(p)) - math.atan2(*reversed(q))) for q in pts] for p in pts])
    cyc, score = vs.best_cycle(S)
    steps = {(cyc[(i + 1) % n] - cyc[i]) % n for i in range(n)}
    assert steps in ({1}, {n - 1})
    assert score == pytest.approx(n * math.cos(2 * math.pi / n))


def test_two_opt_improves_a_bad_tour():
    S = np.array([[1.0, 0.9, 0.1, 0.9], [0.9, 1.0, 0.9, 0.1], [0.1, 0.9, 1.0, 0.9], [0.9, 0.1, 0.9, 1.0]])
    assert vs.cycle_score(vs.two_opt([0, 2, 1, 3], S), S) == pytest.approx(3.6)


def test_move_text_uses_prefix_activity_when_and_try():
    t = vs.move_text("the activity", {"when": "When it starts.", "try": "Say so."})
    assert t == "clustering: In the activity: When it starts. Say so."
    assert vs.aspect_text("the activity", "timing") == "clustering: In the activity: timing"


def test_bow_embed_is_only_comparable_within_one_call():
    a = vs.bow_embed(["one two three", "two three four"])
    b = vs.bow_embed(["one two three"])
    assert len(a[0]) != len(b[0])
    assert np.allclose(np.linalg.norm(a, axis=1), 1)


def test_cluster_by_embeddings_on_the_mock_moves():
    data = json.loads(vs._mock_moves(vs.fill(vs.PROMPT_MOVES, activity="the activity", aspect="timing", answer="x")))
    _, moves, _ = vs._clean_moves(data)
    res = vs.cluster_by_embeddings(moves, vs.MockBackend(), "the activity", "timing")
    assert vs.CLUSTERS_RANGE[0] <= len(res["groups"]) <= vs.CLUSTERS_RANGE[1]
    assert sorted(i for g in res["groups"] for i in g) == list(range(len(moves)))
    focus_ids = {moves[i]["id"] for i in res["groups"][res["focus"]]}
    assert len(focus_ids & {"m01", "m02", "m03"}) >= 2
    assert sorted(res["order"]) == list(range(len(res["groups"])))
    assert vs.cluster_by_embeddings(moves, ReplayBackend(), "the activity", "timing") is None  # no embed()


# ---- PROMPT MOVES and PROMPT NAME with a replay backend ---------------------------------------
class ReplayBackend:
    def __init__(self, *replies):
        self.replies, self.prompts, self.model = list(replies), [], "replay"

    def complete(self, prompt, step="", max_tokens=0):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def _moves_reply(moves, first=("m01", "m02", "m03"), phases=("the start", "the middle", "the end")):
    return json.dumps({"phases": list(phases), "moves": moves, "first": list(first)})


def test_prompt_moves_retries_once_naming_the_problems():
    bad = _good_list(19)
    bad[5]["try"] = "Do 50 reps of this."
    b = ReplayBackend(_moves_reply(bad, first=["m01", "m02", "zzz"]), _moves_reply(_good_list()))
    phases, moves, first, prompt, raws = vs.run_prompt_moves(b, "the activity", "timing", "I want to get better at timing")
    assert len(moves) == 22 and first == ["m01", "m02", "m03"] and len(raws) == 2
    assert "19 moves" in b.prompts[1] and '("Do 50 reps of this.") is a drill' in b.prompts[1] and '"first"' in b.prompts[1]
    assert "A previous attempt" in b.prompts[1] and "keep everything else" not in b.prompts[1]   # a stateless call can't
    assert "In their own words" in prompt and vs.EXAMPLE_ACTIVITIES[0] in prompt.lower()
    assert [m["rank"] for m in moves[:4]] == [0, 1, 2, 6]


def test_prompt_moves_keeps_the_better_list_and_repairs_it():
    first = _good_list()
    first[4]["try"] = "Practise the change 20 times."          # one problem
    worse = _good_list(8)                                        # count, and no aspect moves
    for m in worse:
        m["op"], m["targets"], m["to"] = "extend", None, None
    b = ReplayBackend(_moves_reply(first), _moves_reply(worse))
    phases, moves, fst, _, _ = vs.run_prompt_moves(b, "the activity", "timing", "x")
    ids = [m["id"] for m in moves]
    assert "m05" not in ids and len(ids) == 21                   # the drill was dropped, the rest kept
    assert vs.move_problems(moves, fst, phases, "timing") == [] or all("moves about" in p or "moves (I want" in p for p in vs.move_problems(moves, fst, phases, "timing"))


def test_prompt_moves_keeps_the_list_that_repairs_better():
    first = _good_list(25)
    first[4]["try"] = "Practise the change 20 times."          # one drill in a full list
    retry = _good_list(10)                                       # a clean but short list: one complaint, but it can't be repaired
    b = ReplayBackend(_moves_reply(first), _moves_reply(retry))
    _, moves, _, _, _ = vs.run_prompt_moves(b, "the activity", "timing", "x")
    ids = [m["id"] for m in moves]
    assert len(ids) == 24 and "m05" not in ids                   # the drill went; the rest of the long list stayed


def test_prompt_name_names_groups_and_keeps_existing_names():
    moves = _good_list(6)
    groups = [["m01", "m02"], ["m03", "m04"], ["m05", "m06"]]
    reply = "<polygon>" + json.dumps({"values": [{"group": 1, "name": "Timing", "inside": "i1", "find": "f1"},
                                                 {"group": 2, "name": "Joy and fun", "inside": "i2", "find": "f2"},
                                                 {"group": 3, "name": "Kept", "inside": "i3", "find": "f3"}],
                                      "order": [2, 1, 3], "current_vertex": 1}) + "</polygon>\n<message>\nhello\n</message>"
    b = ReplayBackend(reply)
    res = vs.run_prompt_name(b, "the activity", "timing", "For example.", moves, groups, names=[None, None, "Old name"], aspect_group=0)
    names = [v["name"] for v in res["values"]]
    assert names[0] == "Timing" and names[2] == "Old name" and names[1] not in ("Joy and fun", "")
    assert res["order"] == [1, 0, 2] and res["current_vertex"] == 0 and res["message"] == "hello"
    assert "GROUP 1 (name this group; it is about timing)" in b.prompts[0] and 'GROUP 3: "Old name"' in b.prompts[0]
    assert "I have a friend who wants to get better at timing in the activity" in b.prompts[0]


def test_prompt_name_groups_the_flat_list_when_asked_to():
    moves = _good_list(21)
    ids = [m["id"] for m in moves]
    groups = [ids[i:i + 3] for i in range(0, 21, 3)]
    values = [{"name": f"Name {i}", "inside": "i", "find": "f", "moves": g} for i, g in enumerate(groups)]
    values[0]["moves"] = values[0]["moves"][:2]                  # one move left out: it gets placed anyway
    reply = "<polygon>" + json.dumps({"values": values, "order": list(range(7, 0, -1)), "current_vertex": 2}) + "</polygon>"
    res = vs.run_prompt_name(ReplayBackend(reply), "the activity", "timing", "For example.", moves, None, with_message=False)
    assert sorted(i for v in res["values"] for i in v["moves"]) == ids
    assert len(res["values"]) == 8                                  # seven groups for 21 moves: the largest is split
    assert res["order"] == [6, 7, 5, 4, 3, 2, 1, 0] and res["current_vertex"] == 1   # the split halves stay neighbours
    assert "to be grouped into" in res["prompt"] and "<message>" not in res["prompt"]


def _flat_name_reply(groups, order, cv, names=None):
    values = [{"name": (names or [f"Name {i + 1}" for i in range(len(groups))])[i], "inside": "i", "find": "f", "moves": g}
              for i, g in enumerate(groups)]
    return "<polygon>" + json.dumps({"values": values, "order": order, "current_vertex": cv}) + "</polygon>"


def test_prompt_name_model_order_and_focus_survive_the_group_repair():
    # nine groups, the second empty: positions shift by one after the empty one is dropped
    moves = _good_list(24)
    ids = [m["id"] for m in moves]
    groups = [ids[0:3], []] + [ids[i:i + 3] for i in range(3, 24, 3)]
    res = vs.run_prompt_name(ReplayBackend(_flat_name_reply(groups, [3, 1, 9, 4, 8, 5, 7, 6, 2], 3)), "the activity", "timing",
                             "For example.", moves, None, with_message=False)
    names = [v["name"] for v in res["values"]]
    assert [names[i] for i in res["order"]] == ["Name 3", "Name 1", "Name 9", "Name 4", "Name 8", "Name 5", "Name 7", "Name 6"]
    assert names[res["current_vertex"]] == "Name 3"
    # seven groups with the largest in the middle: the split's halves stay neighbours and nothing else shifts
    moves = _good_list(22)
    ids = [m["id"] for m in moves]
    sizes = [3, 3, 4, 3, 3, 3, 3]
    groups, k = [], 0
    for s in sizes:
        groups.append(ids[k:k + s])
        k += s
    res = vs.run_prompt_name(ReplayBackend(_flat_name_reply(groups, [2, 5, 1, 7, 3, 6, 4], 4)), "the activity", "timing",
                             "For example.", moves, None, with_message=False)
    names = [v["name"] for v in res["values"]]
    walk = [names[i] for i in res["order"]]
    assert walk[:5] == ["Name 2", "Name 5", "Name 1", "Name 7", "Name 3"] and walk[6:] == ["Name 6", "Name 4"]
    assert names[res["current_vertex"]] == "Name 4" and len(names) == 8
    # thirteen groups: the smallest merges into its neighbour, and a focus on the merged-away group follows its moves
    moves = _good_list(26)
    ids = [m["id"] for m in moves]
    groups = [ids[i:i + 2] for i in range(0, 26, 2)]
    res = vs.run_prompt_name(ReplayBackend(_flat_name_reply(groups, list(range(1, 14)), 1)), "the activity", "timing",
                             "For example.", moves, None, with_message=False)
    names = [v["name"] for v in res["values"]]
    assert len(names) == vs.MAX_CLUSTERS and names[res["current_vertex"]] == "Name 2"
    assert set(res["values"][res["current_vertex"]]["moves"]) >= set(ids[:4])


def test_prompt_name_grouping_is_held_to_the_vertex_range():
    moves = _good_list(22)
    ids = [m["id"] for m in moves]
    few = [{"name": f"Name {i}", "inside": "i", "find": "f", "moves": ids[i * 6:(i + 1) * 6]} for i in range(4)]
    reply = "<polygon>" + json.dumps({"values": few, "order": [1, 2, 3, 4], "current_vertex": 1}) + "</polygon>"
    res = vs.run_prompt_name(ReplayBackend(reply), "the activity", "timing", "For example.", moves, None, with_message=False)
    assert vs.CLUSTERS_RANGE[0] <= len(res["values"]) <= vs.CLUSTERS_RANGE[1]
    assert sorted(i for v in res["values"] for i in v["moves"]) == ids
    assert len({v["name"] for v in res["values"]}) == len(res["values"])
    many = [{"name": f"N{i}", "inside": "i", "find": "f", "moves": [mid]} for i, mid in enumerate(ids)]
    reply = "<polygon>" + json.dumps({"values": many, "order": list(range(1, 23)), "current_vertex": 1}) + "</polygon>"
    res = vs.run_prompt_name(ReplayBackend(reply), "the activity", "timing", "For example.", moves, None, with_message=False)
    assert len(res["values"]) == vs.MAX_CLUSTERS and sorted(i for v in res["values"] for i in v["moves"]) == ids


# ---- the whole lifecycle on the mock -------------------------------------------------------
@pytest.fixture
def journal(tmp_path):
    llm = vs.MockBackend()
    j = vs.open_journal("mock", llm, llm, "I'm getting into bouldering and want stronger fingers",
                        "bouldering", "grip strength", out=str(tmp_path))
    return j, llm


def _check_cards(j, answer="haven't"):
    """Answer the check on every card of the open moment (the reflection box needs it)."""
    m = vs.current_moment(j)
    for n in m["cards"]:
        mv = vs.card_move(j, n)
        if not (j["checks"].get(mv["id"]) or {}).get("state"):
            vs.check_move(j, mv["id"], answer)


def _reflect_all(j, text="fine"):
    _check_cards(j)
    for n in vs.current_moment(j)["cards"]:
        vs.set_reflection(j, n, text)


def test_open_journal_builds_a_complete_state(journal):
    j, llm = journal
    names = [c["name"] for c in j["clusters"]]
    assert vs.CLUSTERS_RANGE[0] <= len(names) <= vs.CLUSTERS_RANGE[1] and sorted(j["order"]) == sorted(names)
    assert j["version"] == 5 and j["order_mode"] == "embed" and 20 <= len(vs.polygon_moves(j)) <= 30
    assert j["aspect_cluster"] == "Grip strength"   # the aspect cluster carries the person's word
    # v5: the first focus is the cluster holding the first "say this first" move that isn't about the aspect
    lead = next(f for f in j["first"] if vs.move_by_id(j, f)["targets"] != "aspect")
    assert lead in vs.cluster_by_name(j, j["current_vertex"])["moves"] and j["current_vertex"] != j["aspect_cluster"]
    assert 3 <= sum(1 for m in j["moves"] if m["targets"] == "aspect") <= 5
    assert all(c["moves"] and c["current"] in c["moves"] and c["inside"] and c["find"] for c in j["clusters"])
    assert sorted(mid for c in j["clusters"] for mid in c["moves"]) == sorted(m["id"] for m in vs.polygon_moves(j))
    assert all(m["kind"] in vs.KINDS and m["who"] in vs.WHO and m["op"] in vs.OPS and m["state"] == "unchecked" for m in vs.polygon_moves(j))
    assert not any(vs.TAG_WORDS.search(m[k]) for m in vs.polygon_moves(j) for k in ("when", "try", "why"))
    known = vs.known_moves(j)   # what they said they do (p1), then what the activity makes them do anyway (p2)
    assert [k["id"] for k in known] == ["p1", "p2"] and all(k["state"] == "done" for k in known) and known[1]["default"]
    assert len(j["phases"]) == 4 and len(j["first"]) == 3 and j["message"].startswith("## Your goal")
    m = vs.current_moment(j)
    assert m and m["number"] == 1 and m["cards"] == vs.moment_cards(j) and m["cards"][0] == j["current_vertex"]
    assert set(m["cards"]) <= set(j["explored"]) and m["shown"][:3] == [m["card_moves"][n] for n in m["cards"]]
    hops = vs.hops_from(j["order"], j["current_vertex"])
    assert m["shown"][3:] == [vs.cluster_by_name(j, n)["current"] for n in j["order"] if hops[n] == 2]   # the fold is shown too
    for n in m["cards"]:
        mv = vs.card_move(j, n)
        assert mv and mv["when"] and mv["try"] and mv["why"] and mv["id"] in vs.cluster_by_name(j, n)["moves"]
    assert not m["queued"]                                                  # no "get better at" in the answer: no reframe
    assert j["similarity"]["k"] == len(names) and j["raw"]["moves"] and j["prompts"]["name"]
    d = Path(j["dir"])
    assert (d / "polygon.png").exists() and (d / "journal.md").exists() and (d / "journal.json").exists()
    assert vs.list_journals(d.parent)[0]["state"].startswith("Moment 1 · open")
    md = vs.cards_markdown(j)
    assert "**When**" in md and "**Try**" in md and "**Why**" in md and "Further around" in md
    assert not vs.TAG_WORDS.search(md)
    assert llm.calls == {"person": 1, "example": 1, "moves": 1, "name": 1}


class _ModelPointsElsewhere(vs.MockBackend):
    """The mock's PROMPT NAME reply with its order rotated and current_vertex pointing at another group: the
    code's rule (the group holding the moves about the aspect), not the model, picks the first focus."""

    def complete(self, prompt, step="", max_tokens=0):
        raw = super().complete(prompt, step=step, max_tokens=max_tokens)
        if step != "name":
            return raw
        m = re.search(r"<polygon>(.*)</polygon>", raw, re.S)
        d = json.loads(m.group(1))
        d["order"] = d["order"][1:] + d["order"][:1]
        d["current_vertex"] = d["order"][0]
        return raw[:m.start()] + "<polygon>" + json.dumps(d) + "</polygon>" + raw[m.end():]


def test_open_journal_with_the_models_own_grouping(tmp_path):
    llm = _ModelPointsElsewhere()
    j = vs.open_journal("mock", llm, llm, "x", "the activity", "timing", out=str(tmp_path), order_mode="model")
    assert j["order_mode"] == "model" and vs.CLUSTERS_RANGE[0] <= len(j["clusters"]) <= vs.CLUSTERS_RANGE[1]
    assert sorted(mid for c in j["clusters"] for mid in c["moves"]) == sorted(m["id"] for m in vs.polygon_moves(j))
    aspect_moves = {m["id"] for m in j["moves"] if m["targets"] == "aspect"}
    aspect_c = vs.cluster_by_name(j, j["aspect_cluster"])
    assert aspect_moves & set(aspect_c["moves"]) and j["aspect_history"][0]["how"] == "targets"
    assert j["aspect_cluster"] == "Timing" and j["current_vertex"] == vs.first_focus(j)
    assert "to be grouped into" in j["prompts"]["name"][0] and llm.calls["name"] == 1


def test_reflections_gate_closing(journal):
    j, llm = journal
    m = vs.current_moment(j)
    assert not vs.can_close(j)[0]
    with pytest.raises(ValueError):
        vs.close_moment(j, llm)
    with pytest.raises(ValueError):
        vs.set_reflection(j, "zzzz not a card at all", "no")
    with pytest.raises(ValueError, match="thought of this before"):   # the check comes first
        vs.set_reflection(j, m["cards"][0], "noticed something")
    _check_cards(j)
    vs.set_reflection(j, m["cards"][0], "noticed something")
    assert not vs.can_close(j)[0]
    vs.set_reflection(j, m["cards"][1], "liked it")
    ok, msg = vs.can_close(j)
    assert ok and "2 of 3" in msg
    vs.set_reflection(j, m["cards"][2], "x")
    assert vs.can_close(j) == (True, "")
    vs.set_reflection(j, m["cards"][2], "   ")  # clearing one takes it back to two
    assert "2 of 3" in vs.can_close(j)[1]
    vs.set_transfer(j, m["cards"][2], False)    # "nothing came up" with an empty box still counts
    assert vs.can_close(j) == (True, "") and vs.reflected_cards(m) == m["cards"]
    vs.set_transfer(j, m["cards"][2], True)     # a yes with nothing written doesn't
    assert "2 of 3" in vs.can_close(j)[1]
    assert "1 of 3" not in vs.list_journals(Path(j["dir"]).parent)[0]["state"]


def test_chat_queues_a_move_and_never_applies(journal):
    j, llm = journal
    before = (json.dumps(j["clusters"]), list(j["starred"]), j["current_vertex"], len(j["moves"]))
    reply, queued = vs.chat_turn(j, llm, "the best part was teaching someone")
    assert "<polygon_update>" not in reply and len(queued) == 1 and queued[0]["type"] == "add"
    mv = queued[0]["move"]
    assert mv["when"] and mv["try"] and mv["why"] and mv["op"] in vs.CHAT_OPS and mv["kind"] in vs.KINDS
    assert queued[0]["status"] == "pending" and queued[0]["reason"] and queued[0]["from"] == "chat"
    reply, queued = vs.chat_turn(j, llm, "that really resonates")
    assert queued[0]["type"] == "star" and queued[0]["value"] in [c["name"] for c in j["clusters"]]
    assert (json.dumps(j["clusters"]), list(j["starred"]), j["current_vertex"], len(j["moves"])) == before
    _, again = vs.chat_turn(j, llm, "that really resonates")
    assert again == []                                     # the same proposal isn't queued twice
    _, again = vs.chat_turn(j, llm, "teaching someone again was great")
    assert again == []                                     # nor the same move
    p = vs.build_chat_prompt(j)
    assert "on its card: when" in p and f"Their focus right now is {j['current_vertex']}." in p


def test_chat_add_must_pass_the_move_rule(journal):
    j, llm = journal
    m = vs.current_moment(j)
    assert vs.queue_from_update(j, {"add": [{"when": "w", "try": "Do 50 reps of it.", "why": "y", "kind": "do", "who": "solo", "op": "extend"}]}) == []
    assert vs.queue_from_update(j, {"add": [{"when": "w", "try": "t", "why": "It will improve your grip strength.", "kind": "do", "who": "solo", "op": "extend"}]}) == []
    q = vs.queue_from_update(j, {"add": [{"when": "When it's quiet", "try": "Say the next thing early.", "why": "Then it lands.",
                                          "kind": "say", "who": "the group", "op": "pair", "targets": "m01"}]})
    assert len(q) == 1 and q[0]["move"]["op"] == "extend" and q[0]["move"]["targets"] is None   # chat can't modify; coerced
    assert m["queued"][-1] is q[0]


def test_keep_deny_and_focus_now(journal):
    j, llm = journal
    start = j["current_vertex"]
    _, (q_add,) = vs.chat_turn(j, llm, "teaching someone was great")
    _, (q_star,) = vs.chat_turn(j, llm, "it resonates")
    _, (q_focus,) = vs.chat_turn(j, llm, "I want to focus on something else")
    vs.decide_queued(j, q_add["id"], True)
    vs.decide_queued(j, q_star["id"], False)
    assert q_add["status"] == "kept" and q_star["status"] == "denied"
    assert j["denied"][0]["value"] == q_star["value"]
    assert j["current_vertex"] == start
    vs.decide_queued(j, q_focus["id"], True)
    assert q_focus["status"] == "applied" and j["current_vertex"] == q_focus["value"] != start
    assert vs.current_moment(j)["moved_by_user"] is True
    _, again = vs.chat_turn(j, llm, "it resonates")
    assert again == []                                     # a denied change isn't re-queued this moment
    p = vs.build_chat_prompt(j)
    assert "add a thing to try" in p and f"mark {q_star['value']} as resonating" in p


def test_close_applies_kept_changes_and_the_reflections(journal):
    j, llm = journal
    m = vs.current_moment(j)
    _, (q_add,) = vs.chat_turn(j, llm, "teaching someone was great")
    _, (q_ren,) = vs.chat_turn(j, llm, "I call it the quiet part")
    vs.decide_queued(j, q_add["id"], True)
    vs.decide_queued(j, q_ren["id"], True)
    n_before = len(j["clusters"])
    _check_cards(j, "have")
    vs.set_reflection(j, m["cards"][0], "fingers deciding before feet")
    vs.set_reflection(j, m["cards"][1], "I loved this and want more of it, honestly the best part of the week")
    vs.set_reflection(j, m["cards"][2], "didn't get there")
    closed = vs.close_moment(j, llm)
    assert closed["closed"] and closed["number"] == 1
    kinds = [(a["type"], a["from"]) for a in closed["applied"]]
    assert ("add", "chat") in kinds and ("rename", "chat") in kinds and ("star", "reflections") in kinds
    assert ("focus", "reflections") in kinds  # the person didn't move, so the model's suggestion stands
    assert closed["changed"] and closed["note"] and "FOCUS: " in closed["prompt"] and "On the card: when" in closed["prompt"]
    added = next(a for a in closed["applied"] if a["type"] == "add")
    assert added["vertex"] and added["replaces"] is None and len(j["clusters"]) == n_before + 1
    new = vs.cluster_by_name(j, added["vertex"])
    assert new and len(new["moves"]) == 1 and new["current"] == new["moves"][0] and new["inside"] and new["find"]
    assert vs.move_by_id(j, new["moves"][0])["from"] == "chat" and added["vertex"] in j["order"]
    assert vs.cluster_by_name(j, q_ren["value"])["user_name"] == "the quiet part"
    assert m["cards"][1] in j["starred"]
    focus = next(a for a in closed["applied"] if a["type"] == "focus")
    m2 = vs.current_moment(j)
    assert m2["number"] == 2 and m2["cards"][0] == j["current_vertex"] == focus["value"]
    assert q_add["status"] == "applied" and llm.calls["name"] == 2 and sorted(j["order"]) == sorted(c["name"] for c in j["clusters"])


def test_card_move_persists_across_moments(journal):
    j, llm = journal
    m1 = vs.current_moment(j)
    _reflect_all(j, "I loved every bit of this and want more of it for sure")
    vs.close_moment(j, llm)
    m2 = vs.current_moment(j)
    common = set(m1["cards"]) & set(m2["cards"])
    assert common
    for n in common:
        assert m2["card_moves"][n] == m1["card_moves"][n]      # the same move sits on the card again


def test_person_move_wins_over_model_at_close(journal):
    j, llm = journal
    far = vs.far_side(j)[0]
    other = j["aspect_cluster"]              # the opening focus: far from `far`, never a "comes after" cluster

    class Pushy(vs.MockBackend):             # a model that names another cluster at close anyway
        def complete(self, p, step="", max_tokens=0):
            r = super().complete(p, step, max_tokens)
            return json.dumps({**json.loads(r), "next_focus": other}) if step == "close" else r

    vs.move_focus(j, far)
    _reflect_all(j, "I loved every bit of this and want more of it for sure")
    closed = vs.close_moment(j, Pushy())
    assert "that stands" in closed["prompt"] and json.loads(closed["raw"])["next_focus"] == other
    assert not [a for a in closed["applied"] if a["type"] == "focus"]
    assert j["current_vertex"] == far and vs.current_moment(j)["cards"][0] == far


def test_the_fold_never_repeats_a_card_and_is_recorded_as_shown(journal):
    j, _ = journal
    m = vs.current_moment(j)
    assert [vs.cluster_by_name(j, n)["current"] for n in vs.moment_fold(j, m)] == m["shown"][3:]
    vs.move_focus(j, m["cards"][1])
    fold = vs.moment_fold(j, m)
    assert len(fold) == 2 and not set(fold) & set(m["cards"])
    md = vs.cards_markdown(j)
    titles = [line for line in md.splitlines() if line.startswith(("**Your focus", "**Next to you", "**Further around"))]
    assert len(titles) == 5 and len({t.split(" · ", 1)[1] for t in titles}) == 5           # no cluster twice
    assert all(vs.cluster_by_name(j, n)["current"] in m["shown"] for n in fold)             # what the fold shows now is shown


def test_slot_limit_and_rollover(journal):
    j, llm = journal
    m = vs.current_moment(j)
    for i in range(3):  # three kept adds: only two may become vertices per moment; the third rolls over
        m["queued"].append({"id": f"q{i+1}", "type": "add", "name": f"New {i}", "status": "kept", "from": "chat", "reason": "",
                            "time": vs.now(), "move": _mv(f"x{i}", when=f"When the {i} thing happens on its own",
                                                           try_=f"Say the {i} word out loud to whoever is nearest.",
                                                           why=f"Then the {i} part settles.", phase="")})
    before = len(j["clusters"])
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    adds = [a for a in closed["applied"] if a["type"] == "add"]
    assert len(adds) == vs.MAX_SLOT_CHANGES and len(j["clusters"]) == before + vs.MAX_SLOT_CHANGES
    m2 = vs.current_moment(j)
    assert [q["name"] for q in m2["queued"]] == ["New 2"] and m2["queued"][0]["status"] == "pending" and m2["queued"][0]["from"] == "rolled"
    md = vs.journal_markdown(j)
    assert vs.queued_markdown(j) and "Say the 2 word" in md


def _pad_to_full(j, llm):
    while len(j["clusters"]) < vs.MAX_CLUSTERS:
        k = len(j["clusters"])
        res = vs._apply_add(j, llm, {"move": _mv(f"p{k}", when=f"When pad {k} comes", try_=f"Pad {k} it.", why="Padding.")},
                            set(), decision=(None, 0.0))
        assert res and res["vertex"]


class _NoReorder(vs.MockBackend):
    def complete(self, prompt, step="", max_tokens=0):
        if step == "reorder":
            raise RuntimeError("reorder: claude command failed")
        return super().complete(prompt, step, max_tokens)


def test_close_finishes_when_the_reorder_call_fails(journal):
    j, _ = journal
    llm = _NoReorder()
    j["order_mode"] = "model"
    m = vs.current_moment(j)
    m["queued"].append({"id": "q1", "type": "add", "name": "Shield", "status": "kept", "from": "chat", "reason": "", "time": vs.now(),
                        "move": _mv("z1", when="When the lantern flickers", try_="Shield the wick with your palm.", why="Then the flame steadies.", phase="")})
    order0 = list(j["order"])
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    assert closed["closed"] and len(j["moments"]) == 2 and any(a.get("vertex") for a in closed["applied"])
    assert j["order"][:len(order0)] == order0 and len(j["order"]) == len(order0) + 1   # the order it had, the new vertex at the end


def test_close_never_replaces_what_it_has_just_starred_or_joined(journal):
    j, llm = journal
    _pad_to_full(j, llm)
    m = vs.current_moment(j)
    x = vs.far_side(j)[0]
    m["queued"].append({"id": "q1", "type": "add", "name": "Brand new", "status": "kept", "from": "chat", "reason": "", "time": vs.now(),
                        "move": _mv("z1", when="When the lantern flickers", try_="Shield the wick with your palm.", why="Then the flame steadies.", phase="")})
    m["queued"].append({"id": "q2", "type": "star", "value": x, "status": "kept", "from": "chat", "reason": "", "time": vs.now()})
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    add = next(a for a in closed["applied"] if a["type"] == "add")
    assert add["vertex"] and add["replaces"] != x and x in j["order"] and x in j["starred"]
    assert all(n in j["order"] for n in j["starred"])


def test_an_add_that_joins_a_cluster_is_not_held_by_the_vertex_limit(journal):
    j, llm = journal
    m = vs.current_moment(j)
    near = dict(vs.card_move(j, m["cards"][0]))
    near_try = near["try"].replace(".", "") + " again, every time."       # the same words: it joins, it isn't a duplicate
    for i in range(2):
        m["queued"].append({"id": f"q{i+1}", "type": "add", "name": f"New {i}", "status": "kept", "from": "chat", "reason": "", "time": vs.now(),
                            "move": _mv(f"x{i}", when=f"When the {i} thing happens on its own", try_=f"Say the {i} word out loud to whoever is nearest.",
                                        why=f"Then the {i} part settles.", phase="")})
    m["queued"].append({"id": "q3", "type": "add", "name": "Near", "status": "kept", "from": "chat", "reason": "", "time": vs.now(),
                        "move": _mv("x3", when=near["when"], try_=near_try, why=near["why"], phase="")})
    before = len(j["clusters"])
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    adds = [a for a in closed["applied"] if a["type"] == "add"]
    assert sum(1 for a in adds if a.get("vertex")) == vs.MAX_SLOT_CHANGES and len(j["clusters"]) == before + vs.MAX_SLOT_CHANGES
    joined = [a for a in adds if a.get("joined")]
    assert len(joined) == 1 and joined[0]["joined"] == m["cards"][0] and m["queued"][2]["status"] == "applied"
    assert vs.current_moment(j)["queued"] == []                             # nothing rolled over


def test_close_adds_share_the_two_vertex_limit_with_kept_adds(journal, monkeypatch):
    j, llm = journal
    m = vs.current_moment(j)
    m["queued"].append({"id": "q1", "type": "add", "name": "Kept", "status": "kept", "from": "chat", "reason": "", "time": vs.now(),
                        "move": _mv("k1", when="When the kettle clicks off", try_="Pour slowly over the rim.", why="Then the grounds settle evenly.", phase="")})
    model_adds = [
        {"when": "When the lantern flickers", "try": "Shield the wick with your palm.", "why": "Then the flame steadies.",
         "kind": "do", "who": "solo", "op": "pair", "targets": "m01", "name": "Steady flame", "inside": "Inside one.", "find": "Find one."},
        {"when": "When the tide turns", "try": "Walk the boat out before the sand shows.", "why": "Then the keel never touches.",
         "kind": "do", "who": "solo", "op": "extend", "name": "Reading the tide", "inside": "Inside two.", "find": "Find two."},
    ]
    orig = vs.MOCK_REPLIES["close"]
    monkeypatch.setitem(vs.MOCK_REPLIES, "close", lambda prompt: json.dumps({
        "next_focus": None, "star": [], "add": model_adds, "reframe": None, "changed": "Two more values.", "note": ""}))
    before = len(j["clusters"])
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    adds = [a for a in closed["applied"] if a["type"] == "add"]
    assert sum(1 for a in adds if a.get("vertex")) == vs.MAX_SLOT_CHANGES and len(j["clusters"]) == before + vs.MAX_SLOT_CHANGES
    assert {a["from"] for a in adds} == {"chat", "reflections"}             # one kept, one of the model's; the other waits
    model_vertex = next(a for a in adds if a["from"] == "reflections")
    c = vs.cluster_by_name(j, model_vertex["vertex"])
    assert c["name"] == "Steady flame" and c["inside"] == "Inside one." and c["find"] == "Find one."
    new_mv = vs.move_by_id(j, c["moves"][0])
    assert new_mv["op"] in vs.CHAT_OPS and not new_mv.get("targets")        # a close add may not modify: coerced
    vs.MOCK_REPLIES["close"] = orig


def test_full_polygon_replaces_the_least_explored_far_side_vertex(journal):
    j, llm = journal
    while len(j["clusters"]) < vs.MAX_CLUSTERS:  # pad to 12
        res = vs._apply_add(j, llm, {"move": _mv(f"p{len(j['clusters'])}", when=f"When pad {len(j['clusters'])} comes",
                                                 try_=f"Pad {len(j['clusters'])} it.", why="Padding.")}, set(), decision=(None, 0.0))
        assert res and res["vertex"]                                        # forced vertices: the join rule has its own test
    j["starred"].append(vs.far_side(j)[0])
    protected = {j["current_vertex"], j["aspect_cluster"], *j["starred"], *vs.current_moment(j)["cards"]}
    res = vs._apply_add(j, llm, {"move": _mv("z1", when="When the last thing comes", try_="Do the last thing.", why="Last."),
                                 "name": "Brand new"}, protected, decision=(None, 0.0))
    assert res["vertex"] == "Brand new" and res["replaces"] and res["replaces"] not in protected
    assert vs.hops_from(j["order"], j["current_vertex"])[res["vertex"]] >= 2
    assert len(j["clusters"]) == vs.MAX_CLUSTERS and j["retired"][0]["name"] == res["replaces"]
    assert j["aspect_cluster"] in j["order"] and j["starred"][0] in j["order"]
    dup = vs._apply_add(j, llm, {"move": _mv("z2", try_="Do the last thing.")}, protected, decision=(None, 0.0))   # the same try line twice
    assert dup == {"dropped": "duplicate"}
    assert vs._apply_add(j, llm, {"move": _mv("z3", try_="Nothing fits.")}, set(j["order"]), decision=(None, 0.0)) == {"dropped": "full"}


class _Renamer(vs.MockBackend):
    """A model whose close-time PROMPT NAME gives the new vertex a two-word name, as a real model would."""

    def complete(self, prompt, step="", max_tokens=0):
        raw = super().complete(prompt, step=step, max_tokens=max_tokens)
        if step == "name" and "(name this group)" in prompt and 'GROUP 1: "' in prompt:
            raw = raw.replace('"name": "Walk"', '"name": "Passing it on"')
        return raw


def test_a_vertex_named_at_close_is_renamed_everywhere(journal):
    j, _ = journal
    llm = _Renamer()
    _, (q_add,) = vs.chat_turn(j, llm, "teaching someone was great")
    vs.decide_queued(j, q_add["id"], True)
    far = vs.far_side(j)[0]
    (q_focus,) = vs.queue_from_update(j, {"focus": {"value": far, "reason": "later"}})   # left undecided: it rolls over
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    added = next(a for a in closed["applied"] if a["type"] == "add")
    new = vs.cluster_by_name(j, "Passing it on")
    assert added["vertex"] == "Passing it on" and added["vertex"] in j["order"] and new and new["named"] is True
    assert added["cluster"] == new["id"] and new["inside"] and new["find"]
    assert "Passing it on is a new value" in closed["changed"] and "Walk is a new value" not in closed["changed"]
    assert vs.cluster_by_name(j, "Walk") is None and q_focus["status"] == "rolled"
    m2 = vs.current_moment(j)
    assert [q["type"] for q in m2["queued"]] == ["focus"] and m2["queued"][0]["value"] == far and m2["queued"][0]["from"] == "rolled"
    assert vs.cluster_by_name(j, far) and far in j["order"]           # an open decision is never replaced


def test_a_kept_add_that_cannot_be_placed_is_not_marked_applied(journal):
    j, llm = journal
    m = vs.current_moment(j)
    twin = vs.card_move(j, m["cards"][1])
    q = {"id": "q9", "type": "add", "name": "twin", "status": "kept", "from": "chat", "reason": "", "time": vs.now(),
         "move": {**{k: twin[k] for k in ("when", "try", "why", "kind", "who", "op")}, "targets": None, "phase": "", "to": None}}
    m["queued"].append(q)
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    assert q["status"] == "dropped" and q["why"] == "already on the polygon"
    assert "is already on the polygon" in closed["changed"] and len(j["clusters"]) == 9
    # the polygon full and everything on it protected: a kept add rolls over instead of vanishing
    while len(j["clusters"]) < vs.MAX_CLUSTERS:
        vs._apply_add(j, llm, {"move": _mv(f"p{len(j['clusters'])}", when=f"When pad {len(j['clusters'])} comes",
                                           try_=f"Pad {len(j['clusters'])} it.", why="Padding.")}, set(), decision=(None, 0.0))
    j["starred"] = [c["name"] for c in j["clusters"]]
    _, (q_add,) = vs.chat_turn(j, llm, "teaching someone was great")
    vs.decide_queued(j, q_add["id"], True)
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    assert q_add["status"] == "rolled" and "protected" in q_add["why"] and len(j["clusters"]) == vs.MAX_CLUSTERS
    m3 = vs.current_moment(j)
    assert [(q["type"], q["from"]) for q in m3["queued"]] == [("add", "rolled")] and m3["queued"][0]["status"] == "pending"


def test_look_closer_reveals_the_next_move_and_generates_when_exhausted(journal):
    j, llm = journal
    m = vs.current_moment(j)
    focus = j["current_vertex"]
    c = vs.cluster_by_name(j, focus)
    n_moves = len(c["moves"])
    seen = {m["card_moves"][focus]}
    for _ in range(n_moves - 1):
        mv = vs.look_closer(j, llm)
        assert mv["id"] in c["moves"] and mv["id"] not in seen
        seen.add(mv["id"])
    assert "more" not in llm.calls
    mv = vs.look_closer(j, llm)                     # exhausted: one MORE call makes a new move in the cluster
    assert llm.calls["more"] == 1 and mv["id"] in c["moves"] and len(c["moves"]) == n_moves + 1
    assert mv["from"] == "more" and mv["op"] in vs.MORE_OPS and vs.move_by_id(j, mv["id"]) is mv
    assert m["looked"][focus][-1] == mv["id"] and m["shown"][-1] == mv["id"] and m["card_moves"][focus] == c["current"]
    assert "*Look closer:*" in vs.cards_markdown(j)


def test_reload_and_list(journal):
    j, llm = journal
    vs.chat_turn(j, llm, "hello")
    _check_cards(j)
    vs.set_reflection(j, vs.current_moment(j)["cards"][0], "a note")
    again = vs.load_journal(Path(j["dir"]) / "journal.json")
    assert again["chat"] == j["chat"] and again["moments"] == j["moments"] and again["clusters"] == j["clusters"]
    found = vs.list_journals(Path(j["dir"]).parent)
    assert found[0]["dir"] == j["dir"] and "1 of 3" in found[0]["state"] and found[0]["version"] == 5


def test_v3_journals_are_listed_but_flagged(tmp_path):
    d = tmp_path / "old"
    d.mkdir()
    (d / "journal.json").write_text(json.dumps({"version": 3, "activity": "old", "values": [], "updated": "2026-01-01",
                                                "moments": [{"number": 1, "opened": "2026-01-01", "closed": None,
                                                             "cards": ["a", "b", "c"], "reflections": {}}]}))
    found = vs.list_journals(tmp_path)
    assert found[0]["version"] == 3 and "v3" in found[0]["state"]
    j = vs.load_journal(d)
    assert vs.journal_version(j) == 3 and j["clusters"] == []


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
    assert j["order"] == [c["name"] for c in j["clusters"]]          # the mock returns the names as listed
    assert j["order_model"] == j["order"] and llm.calls["reorder"] == 1


def test_reorder_by_embeddings_runs_on_centroids(journal):
    j, llm = journal
    old = list(j["order"])
    vs.reorder(j, llm)
    assert j["order"] == vs.order_clusters(j, llm)[0] and sorted(j["order"]) == sorted(old)
    assert j["order_embed"] == j["order"] and "reorder" not in llm.calls


# ---- the check, the reflect-now box, PROMPT MODIFY, the transfer question (stage 2) ------------
def test_check_is_one_tap_and_gates_the_reflection(journal):
    j, llm = journal
    m = vs.current_moment(j)
    focus = m["cards"][0]
    mv = vs.card_move(j, focus)
    assert not vs.card_ready(j, focus)
    with pytest.raises(ValueError):
        vs.set_transfer(j, focus, True)
    ck = vs.check_move(j, mv["id"], "Haven't")
    assert ck["state"] == "new" and ck["moment"] == 1 and mv["state"] == "new" and vs.card_ready(j, focus)
    assert vs.check_move(j, mv["id"], "new") is ck                 # the same answer again is a no-op
    with pytest.raises(ValueError, match="answered already"):
        vs.check_move(j, mv["id"], "do")
    with pytest.raises(ValueError):
        vs.check_move(j, mv["id"] + "zz", "new")
    with pytest.raises(ValueError):
        vs.check_move(j, vs.card_move(j, m["cards"][1])["id"], "maybe")
    assert vs.norm_state("Have, but don't really do it") == "known" and vs.norm_state("Do it") == "done"
    vs.check_move(j, vs.card_move(j, m["cards"][1])["id"], "have")
    assert vs.card_ready(j, m["cards"][1]) and m["card_moves"][focus] == mv["id"]   # the card stays as it is
    again = vs.load_journal(j["dir"])
    assert vs.move_by_id(again, mv["id"])["state"] == "new" and again["checks"][mv["id"]]["state"] == "new"
    p = vs.build_chat_prompt(j)
    assert "hadn't thought of what's on the card" in p and "don't really do it" in p


def test_modify_that_restates_the_done_move_is_re_asked_then_dropped(journal):
    j, _ = journal
    m = vs.current_moment(j)
    focus = m["cards"][0]
    done = vs.card_move(j, focus)
    vs.check_move(j, done["id"], "Do it")
    same = json.dumps({"when": "Whenever it comes up", "try": "  " + done["try"].upper(), "why": "Because that is what happens.",
                       "kind": "do", "who": "solo", "phase": j["phases"][0], "op": "condition"})
    b = ReplayBackend(same, same)
    assert vs.set_reflection_prior(j, done["id"], "I do it every time", b) is None
    assert len(b.prompts) == 2 and "restates the move they already do" in b.prompts[1]
    assert vs.card_move(j, focus) is done and "modified_by" not in j["checks"][done["id"]]
    assert j["checks"][done["id"]]["modify"]["raw"] == [same, same] and j["checks"][done["id"]]["modify"]["failed"] is True
    assert vs.card_ready(j, focus)                                   # nothing to swap in: they reflect on what they already do
    vs.set_reflection(j, focus, "it came up and I did it", transfer=True)
    assert focus in vs.reflected_cards(m)


class _Prose(vs.MockBackend):
    """A small model that answers the one-move prompts with prose, never JSON."""

    def complete(self, prompt, step="", max_tokens=0):
        if step in ("modify", "more"):
            self.calls[step] = self.calls.get(step, 0) + 1
            return "I can't help with that."
        return super().complete(prompt, step, max_tokens)


def test_failed_modify_leaves_the_card_reflectable_and_never_raises(journal):
    j, _ = journal
    llm = _Prose()
    m = vs.current_moment(j)
    focus = m["cards"][0]
    done = vs.card_move(j, focus)
    vs.check_move(j, done["id"], "Do it")
    assert vs.gate_message(j, focus).startswith('save "') and not vs.card_ready(j, focus)   # the box first
    with pytest.raises(ValueError, match="save"):
        vs.set_transfer(j, focus, True)
    assert vs.set_reflection_prior(j, done["id"], "always", llm) is None and llm.calls["modify"] == 4   # two tries of two calls, no traceback
    ck = j["checks"][done["id"]]
    assert ck["modify"]["failed"] is True and len(ck["modify"]["raw"]) == 2 and "modified_by" not in ck
    assert vs.card_ready(j, focus) and vs.card_move(j, focus) is done                       # they reflect on what they already do
    vs.set_reflection(j, focus, "it came up", transfer=True)
    assert focus in vs.reflected_cards(m)
    assert "already do it" in vs.close_cards_text(j, m) and "then showed this instead" not in vs.close_cards_text(j, m)
    # look closer and a close-time advance on the same model, with the cluster exhausted: no exception, the pointer stays
    c = vs.cluster_by_name(j, m["cards"][1])
    m["shown"].extend(c["moves"])
    with pytest.raises(ValueError, match="nothing more came"):
        vs.look_closer(j, llm, m["cards"][1])          # a ValueError the page shows, not a RuntimeError
    for mid in c["moves"]:
        vs.move_by_id(j, mid)["state"] = "new"
    assert vs.advance_card(j, llm, {"value": c["name"], "from_move": c["current"], "misses": 2}) is None
    assert llm.calls["more"] >= 2
    # a Try again that succeeds: the transfer answer given under the done move's question doesn't carry over; the reflection does
    good = vs.MockBackend()
    new = vs.set_reflection_prior(j, done["id"], "always, really", good)
    assert new and vs.card_move(j, focus) is new and focus not in m["transfer"] and m["reflections"][focus] == "it came up"
    assert m["swaps"][-1]["transfer_before"] is True and len(j["checks"][done["id"]]["modify"]["raw"]) == 3   # the failed tries are kept


def test_do_it_shows_the_box_now_and_swaps_in_a_modifying_move(journal):
    j, llm = journal
    m = vs.current_moment(j)
    focus = m["cards"][0]
    done = vs.card_move(j, focus)
    c = vs.cluster_by_name(j, focus)
    n_moves = len(j["moves"])
    vs.check_move(j, done["id"], "Do it")
    assert done["state"] == "done" and not vs.card_ready(j, focus)      # the box, not the reflection, comes now
    assert focus in vs.done_clusters(j)
    with pytest.raises(ValueError):
        vs.set_reflection(j, focus, "too early")
    new = vs.set_reflection_prior(j, done["id"], "I do this every time without thinking", llm)
    assert new and llm.calls["modify"] == 1 and len(j["moves"]) == n_moves + 1
    assert new["op"] in vs.MODIFY_OPS and new["targets"] == done["id"] and new["state"] == "new" and new["from"] == "modify"
    assert vs.op_problems(new, j["moves"], vs.MODIFY_OPS) == []
    assert c["moves"][c["moves"].index(done["id"]) + 1] == new["id"] and c["current"] == new["id"]
    assert m["card_moves"][focus] == new["id"] and vs.card_move(j, focus) is new and vs.card_ready(j, focus)
    assert set(m["swaps"][0]) >= {"card", "from", "to", "time"} and m["swaps"][0]["from"] == done["id"] and new["id"] in m["shown"]
    ck = j["checks"][done["id"]]
    assert ck["reflection_prior"] == "I do this every time without thinking" and ck["modified_by"] == new["id"]
    assert ck["modify"]["prompt"] and "I do this every time" in ck["modify"]["prompt"] and ck["modify"]["raw"]
    assert j["checks"][new["id"]]["from"] == "modify" and done["id"] in vs.cluster_by_name(j, focus)["moves"]
    assert vs.set_reflection_prior(j, done["id"], "again", llm) is None and llm.calls["modify"] == 1   # once
    md = vs.cards_markdown(j)
    assert "You already do" in md and new["try"] in md and "Do it" in md
    assert "already do" in vs.checks_summary(j) and not vs.TAG_WORDS.search(md)
    # a modifying move whose target isn't done is rejected by the rule
    assert vs.op_problems({"id": "x", "op": "pair", "targets": vs.card_move(j, m["cards"][1])["id"]}, j["moves"], vs.MODIFY_OPS)


def test_list_journals_skips_files_that_are_not_journals(journal, tmp_path):
    j, _ = journal
    root = Path(j["dir"]).parent
    for name, body in (("a", "null"), ("b", "[]"), ("c", json.dumps({"version": 4, "moments": [{"closed": None}]})), ("d", "{not json"),
                       ("e", json.dumps({"version": 4, "moments": [], "updated": None})), ("f", json.dumps({"version": 4, "updated": 7}))):
        (root / name).mkdir()
        (root / name / "journal.json").write_text(body)
    found = vs.list_journals(root)
    assert [f["slug"] for f in found] == [Path(j["dir"]).name]


def test_a_rename_cannot_borrow_another_vertexs_label(journal):
    j, llm = journal
    m = vs.current_moment(j)
    a, b = m["cards"][1], m["cards"][2]
    assert vs.queue_from_update(j, {"rename": [{"value": a, "word": b, "reason": "r"}]}) == []        # another cluster's name
    (q,) = vs.queue_from_update(j, {"rename": [{"value": a, "word": "My word", "reason": "r"}]})
    assert q["type"] == "rename" and vs._apply_rename(j, a, "My word")
    assert vs.queue_from_update(j, {"rename": [{"value": b, "word": "my word", "reason": "r"}]}) == []  # the person's word for a
    assert not vs._apply_rename(j, b, "My Word") and vs.name_taken(j, "my word", except_cluster=b)
    assert vs._apply_rename(j, a, "My word")                                                           # its own word again is fine


def test_transfer_question_follows_kind_and_reaches_the_close_prompt(journal):
    j, llm = journal
    m = vs.current_moment(j)
    by_kind = {vs.card_move(j, n)["kind"]: n for n in m["cards"]}
    for kind, q in vs.TRANSFER_QUESTIONS.items():
        assert vs.transfer_question({"kind": kind}) == q
    assert vs.transfer_question(None) == vs.TRANSFER_QUESTIONS["do"]
    _check_cards(j)
    vs.set_reflection(j, m["cards"][0], "it came up twice", transfer=True)
    vs.set_transfer(j, m["cards"][1], False)
    vs.set_reflection(j, m["cards"][2], "", transfer=False)
    assert m["transfer"] == {m["cards"][0]: True, m["cards"][1]: False, m["cards"][2]: False}
    assert vs.reflected_cards(m) == m["cards"]
    closed = vs.close_moment(j, llm)
    p = closed["prompt"]
    for n in m["cards"]:
        q = vs.transfer_question(vs.move_by_id(j, m["card_moves"][n]))
        assert f"{q} {'yes' if m['transfer'][n] else 'no'}" in p
    assert "Had they thought of this before? hadn't thought of it" in p
    assert "a moment came up: no" in vs.moments_markdown(j)


def test_check_on_a_looked_move_swaps_that_slot_only(journal):
    j, llm = journal
    m = vs.current_moment(j)
    focus = m["cards"][0]
    card_mv = vs.card_move(j, focus)
    more = vs.look_closer(j, llm)
    vs.check_move(j, more["id"], "do")
    new = vs.set_reflection_prior(j, more["id"], "yes, always", llm)
    assert new and m["looked"][focus] == [new["id"]] and m["card_moves"][focus] == card_mv["id"]
    assert any(sw.get("slot") == "looked" and sw["to"] == new["id"] for sw in m["swaps"])
    vs.check_move(j, card_mv["id"], "Haven't")
    assert "so the card now shows" not in vs.checks_summary(j) and "hadn't thought of what's on the card" in vs.checks_summary(j)
    focus_block = vs.close_cards_text(j, m).split("NEXT TO IT")[0]
    assert "then showed this instead" not in focus_block and "hadn't thought of it" in focus_block


def test_a_do_it_card_carries_the_persons_answer_to_the_page_and_the_prompts(journal):
    j, llm = journal
    m = vs.current_moment(j)
    focus = m["cards"][0]
    done = vs.card_move(j, focus)
    vs.check_move(j, done["id"], "Do it")
    new = vs.set_reflection_prior(j, done["id"], "PRIOR-MARKER every time", llm)
    assert new and vs.card_move(j, focus) is new
    md = vs.card_markdown(j, focus, "Your focus")
    assert f"*Thought of this before?* {vs.CHECK_LABELS['done']}" in md and "What it's been like:* PRIOR-MARKER" in md and vs.CHECK_LABELS['new'] not in md
    assert f"You already do:* {done['try']}" in md
    summary = vs.checks_summary(j)
    assert "hadn't thought of what's on the card" not in summary and "PRIOR-MARKER" in summary and "a way to do it differently" in summary
    focus_block = vs.close_cards_text(j, m).split("NEXT TO IT")[0]
    assert 'already do it (what it\'s been like: "PRIOR-MARKER every time")' in focus_block
    assert "the card then showed this instead" in focus_block and "hadn't thought of it" not in focus_block
    assert f"On the card: when {new['when']}" in focus_block
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    assert "PRIOR-MARKER" in closed["prompt"]
    # the next moment still shows whose answer it was, with no swaps list to lean on
    md2 = vs.card_markdown(j, focus, "x") if focus in vs.current_moment(j)["cards"] else vs.card_markdown(j, focus, "x", with_reflection=False)
    assert f"*Thought of this before?* {vs.CHECK_LABELS['done']}" in md2


# ---- reframe: a queued change on the goal (stage 3) -----------------------------------------
@pytest.fixture
def goal_journal(tmp_path):
    llm = vs.MockBackend()
    j = vs.open_journal("mock", llm, llm, "I've started doing this and I want to get better at timing",
                        "the activity", "timing", out=str(tmp_path))
    return j, llm


def test_moment1_reframe_is_queued_from_a_first_substitute(goal_journal):
    j, llm = goal_journal
    m = vs.current_moment(j)
    sub = next(mv for mv in j["moves"] if mv["op"] == "substitute" and mv["targets"] == "aspect")
    assert sub["id"] in j["first"] and sub["to"]
    (q,) = m["queued"]
    assert q["type"] == "reframe" and q["status"] == "pending" and q["from"] == "open" and q["move_id"] == sub["id"]
    assert q["to"] == sub["to"] and q["from_aspect"] == "timing" and q["reason"] == sub["why"]
    assert q["text"] == vs.REFRAME_TEXT.format(to=sub["to"], aspect="timing")
    assert "for now" in q["text"] and "timing stays on the polygon" in q["text"]
    assert not vs.REFRAME_BANNED.search(q["text"])
    assert j["reframes"][0]["status"] == "pending" and j["reframes"][0]["qid"] == q["id"] and j["reframes"][0]["text"] == q["text"]
    assert vs.reframe_allowed(j) == (False, "one is already pending")
    assert vs.queue_reframe(j, "something else", "r", "close") is None and j["reframes"][-1]["status"] == "skipped"
    assert q["id"] in vs.queued_markdown(j) and q["text"] in vs.journal_markdown(j)
    assert "work on" in vs.describe_change(q)


def test_keeping_a_reframe_changes_the_goal_now(goal_journal, monkeypatch):
    j, llm = goal_journal
    m = vs.current_moment(j)
    (q,) = m["queued"]
    old_cluster, cards, beside = j["aspect_cluster"], list(m["cards"]), m["cards"][1]
    monkeypatch.setattr(vs, "nearest_cluster", lambda j, b, t: (beside, 0.9, "embed"))   # the new aspect lands one vertex over
    vs.decide_queued(j, q["id"], True, llm)
    assert q["status"] == "applied" and j["aspect"] == q["to"] and j["reframes"][0]["status"] == "kept"
    assert len(j["aspect_history"]) == 2 and j["aspect_history"][1]["aspect"] == q["to"] and j["aspect_history"][1]["from"] == "reframe"
    assert j["aspect_cluster"] == j["current_vertex"] == q["applied"]["focus_to"] == beside and m["moved_by_user"] is True
    assert m["cards"] == cards                                               # the moment's cards stay
    old = vs.cluster_by_name(j, old_cluster)
    assert old["later"] is True and q["applied"]["later"] == old_cluster     # defer at the polygon level
    assert "comes after" in vs.clusters_text(j) and "comes after" in vs.cards_markdown(j)
    assert "(for now)" in vs.journal_markdown(j)
    assert "(for now; they came in wanting to get better at timing)" in vs.build_chat_prompt(j)
    # reframing back: the cluster the goal lands on can't "come after" any more; the other one now does
    q2 = vs.queue_reframe(j, "timing", "they came back to it", "close")
    assert q2 and q2["status"] == "pending"
    monkeypatch.setattr(vs, "nearest_cluster", lambda j, b, t: (old_cluster, 0.9, "embed"))
    vs.decide_queued(j, q2["id"], True, llm)
    assert j["aspect_cluster"] == j["current_vertex"] == old_cluster and old["later"] is False and "later_since" not in old
    assert vs.cluster_by_name(j, beside)["later"] is True and q2["applied"]["undeferred"] == old_cluster
    assert "comes after" not in vs.card_markdown(j, old_cluster, "Focus")
    assert vs.aspect_note(j) == ""                                           # back on the goal they came with: no "for now"
    _reflect_all(j, "I noticed it")
    vs.close_moment(j, llm)
    assert j["aspect"] == "timing" and len(j["aspect_history"]) == 3
    assert old_cluster in j["order"] and j["aspect_cluster"] in j["order"]   # the old goal is never removed


def test_a_later_cluster_is_protected_and_never_the_models_next_focus(goal_journal):
    j, llm = goal_journal
    m = vs.current_moment(j)
    later = m["cards"][1]
    vs.cluster_by_name(j, later)["later"] = True
    _check_cards(j)
    vs.set_reflection(j, m["cards"][0], "short")
    vs.set_reflection(j, later, "I loved every bit of this and want more of it, honestly the longest reflection by far")
    vs.set_reflection(j, m["cards"][2], "x")
    vs.decide_queued(j, m["queued"][0]["id"], False, llm)
    closed = vs.close_moment(j, llm)
    assert json.loads(closed["raw"])["next_focus"] == later                   # the mock suggested it
    assert j["current_vertex"] == m["cards"][0] and not any(a["type"] == "focus" for a in closed["applied"])


def test_denying_a_reframe_logs_it_and_blocks_proposals_for_three_moments(goal_journal):
    j, llm = goal_journal
    m = vs.current_moment(j)
    (q,) = m["queued"]
    vs.decide_queued(j, q["id"], False, llm)
    assert q["status"] == "denied" and j["aspect"] == "timing" and j["reframes"][0]["status"] == "denied"
    assert j["denied"][-1] == {"type": "reframe", "value": q["to"], "moment": 1}
    ok, why = vs.reframe_allowed(j)
    assert not ok and "denied in moment 1" in why
    assert vs.queue_reframe(j, "the setup", "why", "close") is None and j["reframes"][-1]["status"] == "skipped"
    for n in (2, 3, 4):
        _reflect_all(j, "fine")
        vs.close_moment(j, llm)
        assert vs.current_moment(j)["number"] == n
        assert vs.reframe_allowed(j)[0] is (n >= 5)
    _reflect_all(j, "fine")
    vs.close_moment(j, llm)
    assert vs.current_moment(j)["number"] == 5 and vs.reframe_allowed(j) == (True, "")
    q2 = vs.queue_reframe(j, "the setup", "why", "close")
    assert q2 and q2["status"] == "pending" and q2["moment"] == 5


def test_close_can_propose_a_reframe_into_the_next_moment(journal):
    j, llm = journal
    m = vs.current_moment(j)
    assert not m["queued"]
    _check_cards(j)
    vs.set_reflection(j, m["cards"][0], "I'd rather work on the quiet part for now, honestly")
    vs.set_reflection(j, m["cards"][1], "fine")
    vs.set_reflection(j, m["cards"][2], "fine")
    vs.close_moment(j, llm)
    m2 = vs.current_moment(j)
    (q,) = [q for q in m2["queued"] if q["type"] == "reframe"]
    assert q["from"] == "close" and q["to"] == "the quiet part" and q["status"] == "pending" and q["moment"] == 2
    assert j["reframes"][-1]["source"] == "close"
    vs.decide_queued(j, q["id"], True, llm)
    assert j["aspect"] == "the quiet part" and j["aspect_history"][-1]["moment"] == 2


def test_reframe_wording_rules(journal):
    j, llm = journal
    assert vs.reframe_problems("", "timing") == ["to: empty"]
    assert vs.reframe_problems("timing", "timing") == ["to: the same as the aspect"]
    assert vs.reframe_problems("having fun", "timing") == ["to: a catch-all"]
    assert "to: reads as a correction" in vs.reframe_problems("not timing but setup", "timing")
    assert vs.reframe_problems("the setup", "timing", "it's actually the setup") == ["reason: reads as a correction"]
    assert vs.reframe_problems("the setup", "timing", "you said the setup matters") == []
    assert vs.reframe_problems("one two three four five six seven", "timing") == ["to: too long for a goal"]
    q = vs.queue_reframe(j, "the setup", "it's really the setup, not timing", "close")
    assert q and "really" not in q["reason"] and "not" not in q["reason"].split() and q["text"].startswith("Want to make the setup")
    assert vs.queue_reframe(j, "instead of timing", "r", "close") is None and j["reframes"][-1]["status"] == "skipped"


def test_a_first_substitute_without_to_proposes_nothing(tmp_path, monkeypatch):
    llm = vs.MockBackend()
    original = vs._mock_moves

    def no_to(prompt):
        data = json.loads(original(prompt))
        for mv in data["moves"]:
            mv.pop("to", None)
        return json.dumps(data)

    monkeypatch.setitem(vs.MOCK_REPLIES, "moves", no_to)
    j = vs.open_journal("mock", llm, llm, "I want to get better at timing", "the activity", "timing", out=str(tmp_path))
    assert not vs.current_moment(j)["queued"]
    assert j["reframes"] and j["reframes"][-1]["status"] == "skipped" and "nothing to work on" in j["reframes"][-1]["why"]


# ---- the join threshold and advance-on-two-misses (stage 4) ---------------------------------
def test_kept_add_joins_the_nearest_cluster_or_becomes_a_vertex(journal):
    j, llm = journal
    m = vs.current_moment(j)
    twin_of = vs.card_move(j, m["cards"][1])                               # a near-copy of a move on the polygon
    twin = {"when": twin_of["when"], "try": twin_of["try"].replace("you", "one"), "why": "Same reason.",
            "kind": twin_of["kind"], "who": twin_of["who"], "op": "extend"}
    q1 = vs.queue_from_update(j, {"add": [twin]})[0]
    _, (q2,) = vs.chat_turn(j, llm, "teaching someone was great")        # distinct vocabulary: a new vertex
    name, cos = vs.join_or_new(j, llm, q1["move"])
    assert name == m["cards"][1] and cos >= vs.JOIN_THRESHOLD
    name2, cos2 = vs.join_or_new(j, llm, q2["move"])
    assert name2 is None and cos2 < vs.JOIN_THRESHOLD
    vs.decide_queued(j, q1["id"], True)
    vs.decide_queued(j, q2["id"], True)
    before = len(j["clusters"])
    _reflect_all(j)
    closed = vs.close_moment(j, llm)
    adds = [a for a in closed["applied"] if a["type"] == "add"]
    joined = next(a for a in adds if a.get("joined"))
    vertex = next(a for a in adds if a.get("vertex"))
    assert joined["joined"] == m["cards"][1] and joined["move"] in vs.cluster_by_name(j, m["cards"][1])["moves"]
    assert len(j["clusters"]) == before + 1 and vertex["vertex"] in j["order"]
    assert "joins" in closed["changed"] and "new value" in closed["changed"]
    assert "join" in closed["prompt"].lower() or "kept" in closed["prompt"]


def test_without_embeddings_every_kept_add_becomes_a_vertex(journal, monkeypatch):
    j, llm = journal
    monkeypatch.setattr(llm, "embed", lambda texts: None)
    j["order_mode"] = "model"
    mv = vs.card_move(j, vs.current_moment(j)["cards"][1])
    assert vs.join_or_new(j, llm, dict(mv)) == (None, 0.0)


def test_two_misses_advance_the_card_not_the_polygon(journal):
    j, llm = journal
    m1 = vs.current_moment(j)
    focus = m1["cards"][0]
    first_move = m1["card_moves"][focus]
    _check_cards(j)
    for n in m1["cards"]:                                                   # equal-length reflections keep the focus
        vs.set_reflection(j, n, "nothing came up", transfer=False)
    assert vs.consecutive_misses(j, m1, focus) == 1 and vs.cards_to_advance(j, m1) == []
    closed1 = vs.close_moment(j, llm)
    assert not any(a["type"] == "advance" for a in closed1["applied"])
    m2 = vs.current_moment(j)
    assert m2["cards"][0] == focus and m2["card_moves"][focus] == first_move  # the same move, again
    n_clusters = len(j["clusters"])
    for n in m2["cards"]:
        vs.set_reflection(j, n, "still nothing", transfer=False)
    assert vs.consecutive_misses(j, m2, focus) == 2
    closed2 = vs.close_moment(j, llm)
    adv = [a for a in closed2["applied"] if a["type"] == "advance"]
    assert adv and adv[0]["value"] == focus and adv[0]["from_move"] == first_move and adv[0]["to_move"] != first_move
    assert "didn't come up 2 moments running" in closed2["prompt"]
    assert "different thing to try" in closed2["changed"] and not vs.TAG_WORDS.search(closed2["changed"])
    assert len(j["clusters"]) == n_clusters                                 # a card change, not a vertex change
    m3 = vs.current_moment(j)
    assert m3["card_moves"][focus] == adv[0]["to_move"] == vs.cluster_by_name(j, focus)["current"]
    assert vs.move_by_id(j, first_move)["state"] == "new"                   # the old move stays, checked


def test_advance_generates_when_the_cluster_is_exhausted(journal):
    j, llm = journal
    m1 = vs.current_moment(j)
    focus = m1["cards"][0]
    c = vs.cluster_by_name(j, focus)
    for mid in c["moves"]:                                                  # every other door is already checked
        if mid != m1["card_moves"][focus]:
            vs.check_move(j, mid, "known")
    _check_cards(j)
    for _ in range(2):
        for n in vs.current_moment(j)["cards"]:
            vs.set_reflection(j, n, "nothing came up", transfer=False)
        closed = vs.close_moment(j, llm)
    adv = next(a for a in closed["applied"] if a["type"] == "advance" and a["value"] == focus)
    assert adv["generated"] is True and llm.calls["more"] >= 1 and adv["to_move"] in c["moves"]   # a one-move neighbour may generate too
    assert vs.move_by_id(j, adv["to_move"])["from"] == "more"


# ---- the eval and the activity-neutral rule (stage 5; spec v4 §9-10) --------------------------
import importlib.util
import io
import re
import tokenize


def _code_text(path: str) -> str:
    """The file's source with comments removed; strings and docstrings count as code."""
    src = Path(path).read_text(encoding="utf-8")
    return " ".join(tok.string for tok in tokenize.generate_tokens(io.StringIO(src).readline) if tok.type != tokenize.COMMENT)


def _ground_truth_activities() -> list[str]:
    out = []
    for f in sorted(Path("evals/ground_truth").glob("*.md")):
        m = re.search(r"^activity:\s*(.+)$", f.read_text(encoding="utf-8"), flags=re.M)
        assert m, f"{f} has no activity line"
        out.append(m.group(1).strip().strip('"'))
    return out


def test_no_activity_leak():
    """Spec v4 §10: no ground-truth activity is named in the app outside a comment; the app never reads evals/;
    the worked examples' activities never get a ground-truth file."""
    activities = _ground_truth_activities()
    assert activities
    for path in ("value_search.py", "app.py"):
        code = _code_text(path)
        for a in activities:
            words = [a] + [w for w in re.findall(r"[a-z]+", a.lower()) if len(w) > 3]
            for w in words:
                assert not re.search(rf"\b{re.escape(w)}\b", code, flags=re.I), f"{path} names {w!r} outside a comment"
        assert not re.search(r"(?:import|from|open\(|Path\(|glob\(|read_text\()[^\n]*\bevals\b", code), f"{path} reads evals/"
    assert len(vs.EXAMPLE_ACTIVITIES) <= 2
    for ex in vs.EXAMPLE_ACTIVITIES:
        ex_words = {w for w in re.findall(r"[a-z]+", ex.lower()) if len(w) > 3 and w not in vs.STOP_WORDS}
        for a in activities:
            a_words = {w for w in re.findall(r"[a-z]+", a.lower()) if len(w) > 3}
            assert a.lower() not in ex.lower() and ex.lower() not in a.lower() and not (ex_words & a_words), \
                f"{ex!r} has a ground-truth file ({a!r}); pick another worked example"
    prompt = vs.fill(vs.PROMPT_MOVES_FORMAT, activity="x", aspect="y", example_solo=vs.EXAMPLE_ACTIVITIES[0].capitalize(),
                     example_group=vs.EXAMPLE_ACTIVITIES[1].capitalize())
    assert all(ex in prompt.lower() for ex in vs.EXAMPLE_ACTIVITIES)


def _load_eval():
    spec = importlib.util.spec_from_file_location("run_coverage", Path("evals/run_coverage.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.vs is vs
    return mod


def test_ground_truth_parser_pinned_to_the_first_file():
    rc = _load_eval()
    gt = rc.parse_ground_truth(Path("evals/ground_truth/basketball.md"))
    assert gt["front"]["activity"] == "basketball" and gt["front"]["aspect"] == "shooting" and gt["front"]["reframe"] == "layups"
    assert gt["front"]["answer"].startswith("I've started") and "get better at" in gt["front"]["answer"]
    assert len(gt["items"]) == 21 and gt["items"][0]["id"] == "g01" and gt["items"][-1]["id"] == "d03"
    d02 = next(it for it in gt["items"] if it["id"] == "d02")
    assert d02["op"] == "pair" and d02["of"] == "g06" and d02["marks"] == ["played"]
    assert {it["op"] for it in gt["items"]} <= set(vs.OPS) and {it["kind"] for it in gt["items"]} <= set(vs.KINDS)
    assert {it["who"] for it in gt["items"]} <= set(vs.WHO)
    assert sum(1 for it in gt["items"] if "pivotal" in it["marks"]) == 1 and len(gt["negatives"]) == 1


def test_run_coverage_runs_with_the_mock_and_writes_a_report(tmp_path):
    rc = _load_eval()
    md, js = rc.main(["--activity", "basketball", "--backend", "mock", "--results-dir", str(tmp_path / "results"),
                      "--out", str(tmp_path / "journals")])
    assert md.exists() and js.exists() and md.parent == tmp_path / "results"
    text = md.read_text()
    for needle in ("## Summary", "## Items", "## Moment-1 cards", "- coverage:", "- situated rate:", "- first-ring hits:",
                   "- reframe:", "- rule checks:", "| hand check |", "## Negatives"):
        assert needle in text
    rep = json.loads(js.read_text())
    assert rep["n_items"] == 21 and 20 <= rep["n_moves"] <= 30 and rep["judge"].startswith("string overlap")
    assert rep["situated_rate"].endswith("= 1.00") and rep["reframe"][0]["proposed"] is True and rep["reframe"][0]["to"]
    assert rep["reframe"][0]["ground_truth"] == "layups" and rep["reframe"][0]["matches"] in (True, False)
    assert all(it["hand_check"] is None for it in rep["items"]) and len(rep["first_ring"]["cards"]) == 3
    assert rep["rule_checks"][0]["raw_replies"] >= 1 and rep["coverage"]["subsets"]["first"] == "n/a"
    assert (tmp_path / "journals").exists() and not (Path("journals") / "basketball").exists()
    assert not rep["transfer"]


def test_run_coverage_scores_existing_journals_v4_and_v3(tmp_path, journal):
    rc = _load_eval()
    j, llm = journal
    m = vs.current_moment(j)
    _check_cards(j)
    vs.set_reflection(j, m["cards"][0], "it came up", transfer=True)
    vs.set_reflection(j, m["cards"][1], "fine", transfer=False)
    vs.set_reflection(j, m["cards"][2], "fine")
    vs.close_moment(j, llm)
    md, js = rc.main(["--activity", "basketball", "--backend", "mock", "--journal", j["dir"], "--results-dir", str(tmp_path / "r")])
    rep = json.loads(js.read_text())
    assert rep["transfer"] == [{"run": 1, "transfer_rate": "1/3 = 0.33"}] and rep["runs_detail"][0]["clusters"]
    assert rep["n_moves"] == len({mid for mm in j["moments"] for mid in mm["shown"]})
    old = {"version": 3, "activity": "basketball", "updated": "x",
           "values": [{"name": "A", "invitations": [{"invitation": "Keep an eye on where the gap opens."}], "find": "f"},
                      {"name": "B", "invitations": [{"invitation": "For one game, only pass."}]},
                      {"name": "C", "invitations": [{"invitation": "Never shown."}]}],
           "moments": [{"number": 1, "cards": ["A", "B", "A"], "order": ["A", "B", "C"], "current_vertex": "A",
                        "reflections": {"A": "it came up", "B": "fine"}, "closed": "x", "opened": "x"}]}
    d = tmp_path / "old"
    d.mkdir()
    (d / "journal.json").write_text(json.dumps(old))
    md, js = rc.main(["--activity", "basketball", "--backend", "mock", "--journal", str(d), "--results-dir", str(tmp_path / "r")])
    rep = json.loads(js.read_text())
    assert rep["n_moves"] == 2 and rep["runs_detail"][0]["clusters"] == [] and len(rep["first_ring"]["cards"]) == 3   # C was never shown
    assert rep["situated_rate"] == "2/2 = 1.00"
    assert rep["transfer"] == [{"run": 1, "transfer_rate": "n/a"}]          # v3 never asked the transfer question
    assert rep["first_ring"]["first"] == "n/a"                              # no item in basketball.md carries `first`


class _Canned:
    model = "canned"

    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, prompt, step="", max_tokens=0):
        return self.replies.pop(0)


def test_model_judge_reads_verdicts_from_the_front_of_the_reply():
    rc = _load_eval()
    pool = [(f"r1.m0{i}", _mv(f"m0{i}")) for i in range(1, 6)]
    judge = rc.ModelJudge(_Canned("none. r1.m05 is about the same topic but not the same move", "r1.m05 or r1.m01", "m05", "R1.M03."))
    assert judge.match("x", "item", pool) is None                             # a none that names a near miss is a none
    assert judge.match("x", "item", pool) == "r1.m05"                         # the earliest id in the reply
    assert judge.match("x", "item", pool) is None and judge.errors == 1       # neither an id nor none: unjudged, counted
    assert judge.match("x", "item", pool) == "r1.m03"
    judge = rc.ModelJudge(_Canned("Inside. It's not a practice set apart from the game.", "", "apart", "it is inside, not apart", "APART, a drill"))
    assert judge.situated("x", _mv("m01")) is True and judge.situated("x", _mv("m01")) is None
    assert judge.situated("x", _mv("m01")) is False and judge.situated("x", _mv("m01")) is None and judge.situated("x", _mv("m01")) is False


def test_mock_extract_reads_the_answer():
    p = vs.fill(vs.EXTRACT_PROMPT, question=vs.OPENING_QUESTION, answer="I've started singing in a community choir again and I want to get better at holding my part.")
    assert json.loads(vs._mock_extract(p)) == {"activity": "singing in a community choir", "aspect": "holding my part"}
    p = vs.fill(vs.EXTRACT_PROMPT, question=vs.OPENING_QUESTION, answer="I'm getting into bouldering and want stronger fingers")
    assert json.loads(vs._mock_extract(p)) == {"activity": "bouldering", "aspect": "stronger fingers"}


def test_page_renders_with_the_mock(tmp_path, monkeypatch):
    """The website, driven headlessly (v5): answer, two short questions, then three written-up things to try from one
    hidden value. No polygon, no focus bar, no value names on the page."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("JOURNALS_DIR", str(tmp_path))
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Mock (no model, for testing)").run()
    at.text_area[0].set_value("I'm getting into bouldering and want stronger fingers").run()
    at.button[0].click().run()
    at.run()
    # v5: a short answer gets one or two short questions before the journal opens
    assert [t.label for t in at.text_input if t.label.endswith("?")] and not (Path(tmp_path) / "bouldering").exists()
    qs = [t for t in at.text_input if t.label.endswith("?")]
    qs[0].set_value("a few weeks, twice a week")
    next(b for b in at.button if b.label == "Continue").click().run()
    assert not at.exception
    j = vs.load_journal(Path(tmp_path) / "bouldering")
    assert j["per_value"] and j["person"]["qa"][0]["a"] == "a few weeks, twice a week" and j["person"]["qa"][1]["a"] == ""
    assert "a few weeks, twice a week" in j["prompts"]["moves"]       # their answer reaches PROMPT MOVES
    m = vs.current_moment(j)
    body = " ".join(x.value for x in at.main.markdown)
    assert "**What to try**" in body and "**Why it works**" in body and "**The situation**" in body
    assert all(f"{i}. {vs.card_title(vs.card_move(j, n))}" in body for i, n in enumerate(m["cards"], 1))
    for c in j["clusters"]:                                     # the values stay hidden
        assert f"#### {c['name']}" not in body and f"{c['name']} ·" not in body
    assert "polygon" not in body.lower() and "focus" not in body.lower()
    assert not at.get("segmented_control") and not at.main.get("imgs")
    assert not vs.TAG_WORDS.search(body)
    assert [e.label for e in at.main.expander].count("What to experiment with") == 3
    assert vs.CHECK_QUESTION in [r.label for r in at.radio]
    assert not at.main.text_area                              # no reflection box before the check
    mid = vs.card_move(j, m["cards"][0])["id"]
    at.session_state["pending_check"] = (mid, "Haven't")
    at.run()
    assert not at.exception and len(at.main.text_area) == 1     # the first card's box opened
    assert any(vs.transfer_question(vs.move_by_id(j, mid)) == r.label for r in at.radio)
    j = vs.load_journal(Path(tmp_path) / "bouldering")
    assert j["checks"][mid]["state"] == "new"


def test_v4_page_still_renders_a_v4_journal(tmp_path, monkeypatch):
    """A journal made with the v4 moment (per_value False) still opens on the v4 page: focus bar, polygon, look closer."""
    from streamlit.testing.v1 import AppTest

    llm = vs.MockBackend()
    j = vs.open_journal("mock", llm, llm, "I'm getting into bouldering and want stronger fingers", "bouldering",
                        "stronger fingers", out=str(tmp_path), per_value=False)
    monkeypatch.setenv("JOURNALS_DIR", str(tmp_path))
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Mock (no model, for testing)").run()
    next(r for r in at.sidebar.radio if r.label == "Open").set_value(j["dir"]).run()
    assert not at.exception
    body = " ".join(x.value for x in at.markdown)
    assert "Focus ·" in body and "**When**" in body and "**Try**" in body and "**Why**" in body
    mid = vs.card_move(j, vs.current_moment(j)["cards"][0])["id"]
    at.session_state["pending_check"] = (mid, "Haven't")
    at.run()
    assert not at.exception and len(at.main.text_area) == 1
    focus = vs.current_moment(j)["cards"][0]
    at.button(key=f"look-{focus}-1").click().run()
    assert not at.exception and any(c.value == "Look closer" for c in at.caption)
    j = vs.load_journal(j["dir"])
    assert len(vs.current_moment(j)["looked"][focus]) == 1
    at.session_state["pending_focus"] = vs.far_side(j)[0]      # a focus move from outside the bar is followed by it
    at.run()
    assert not at.exception and at.session_state["focus_pick"] == vs.far_side(j)[0]


# ---- v5: the person read ------------------------------------------------------------------------
def test_person_read_asks_at_most_two_short_questions_and_never_twice():
    llm = vs.MockBackend()
    p = vs.read_person(llm, "I want to get better at timing", "the activity", "timing")
    assert 1 <= len(p["questions"]) <= vs.MAX_PERSON_QUESTIONS
    assert all(q.endswith("?") and len(q.split()) <= vs.PERSON_QUESTION_WORDS for q in p["questions"])
    p2 = vs.read_person(llm, "I want to get better at timing", "the activity", "timing",
                        [{"q": p["questions"][0], "a": "a month, weekly"}])
    assert p2["questions"] == [] and "a month, weekly" in p2["does"]
    assert vs.clean_questions(["Long " + "word " * 30 + "?", "How long?", "Where", "Who with?"]) == ["How long?", "Where?"]


def test_person_read_failure_still_opens(tmp_path):
    class Broken(vs.MockBackend):
        def complete(self, prompt, step="", max_tokens=0):
            return "not json" if step == "person" else super().complete(prompt, step, max_tokens)
    llm = Broken()
    j = vs.open_journal("mock", llm, llm, "x", "the activity", "timing", out=str(tmp_path))
    assert j["person"]["level"] == "" and not vs.known_moves(j) and vs.current_moment(j)


def test_things_they_do_are_targets_but_never_cards():
    known = vs.person_moves({"does": ["set the pace", "keep count"]})
    assert [k["id"] for k in known] == ["p1", "p2"] and all(k["state"] == "done" for k in known)
    mv = {"id": "m05", "op": "condition", "targets": "p2"}
    assert vs.op_problems(mv, [], vs.MOVES_OPS, known) == []
    assert vs.op_problems({**mv, "targets": "p9"}, [], vs.MOVES_OPS, known)
    raw = {"when": "w", "try": "t", "why": "y", "op": "loosen", "targets": "P1"}
    assert vs._clean_move(raw, "m01")["targets"] == "p1"


def test_person_reaches_moves_and_later_prompts(journal):
    j, llm = journal
    pm = j["prompts"]["moves"]
    assert "What you can tell about them so far" in pm and "p1: grip strength" in pm and "(p1, p2)" in pm
    assert "makes them do anyway" in pm and "p2: take the turn when it comes round" in pm
    assert "have nothing to do and just wait: when the turn is someone else's" in pm
    assert "don't make the first three about grip strength itself" in pm
    assert "already do: grip strength" in vs.build_chat_prompt(j)


def test_close_moves_the_level_only_when_given(journal):
    j, llm = journal
    before = j["person"]["level"]
    class Lv(vs.MockBackend):
        def complete(self, prompt, step="", max_tokens=0):
            raw = super().complete(prompt, step, max_tokens)
            if step != "close":
                return raw
            d = json.loads(raw); d["level"] = "a few weeks in, comfortable off the ball"
            return json.dumps(d)
    _check_cards(j)
    _reflect_all(j)
    vs.close_moment(j, Lv())
    assert j["person"]["level"] == "a few weeks in, comfortable off the ball" != before
    assert j["level_history"][-1]["from"] == "close"


def test_try_lines_reads_steps():
    assert vs.try_lines("1. Pass.\n2. Move toward the open side.") == ["Pass.", "Move toward the open side."]
    assert vs.try_lines("1. Pass. 2. Move.") == ["Pass.", "Move."]
    assert vs.try_lines("Just one thing to try.") == ["Just one thing to try."]


# ---- v5: one value per moment ---------------------------------------------------------------------
@pytest.fixture
def pv(tmp_path):
    llm = vs.MockBackend()
    j = vs.open_journal("mock", llm, llm, "I'm getting into bouldering and want stronger fingers", "bouldering",
                        "grip strength", out=str(tmp_path), per_value=True)
    return j, llm


def test_values_come_from_the_model_with_their_specifics(pv):
    j, llm = pv
    names = [c["name"] for c in j["clusters"]]
    assert len(names) == 8 and "Space" in names and all(len(c["moves"]) >= 3 for c in j["clusters"])
    assert all(m.get("title") for m in vs.polygon_moves(j))
    assert '"values": [{"name"' in j["prompts"]["moves"] and "a value, not a thing to try" in j["prompts"]["moves"]
    assert llm.calls["name"] == 1 and "GROUP 1:" in j["prompts"]["name"][0]   # PROMPT NAME keeps the model's names


def test_moment_one_is_the_three_for_the_idle_moment_and_later_moments_are_one_value(pv):
    j, llm = pv
    m = vs.current_moment(j)
    assert m["value"] == "when the turn is someone else's"          # the moment they have nothing to do in, from the person read
    assert m["cards"] == ["1", "2", "3"] and list(m["card_moves"].values()) == j["first"] == ["m05", "m07", "m08"]
    assert j["first_from_moves"] == ["m05", "m07", "m10"] and j["first_why"] and "first" in j["prompts"] and llm.calls["first"] == 1
    assert {vs.move_by_id(j, x)["for_them"] for x in j["first"]} <= {"gap", "other"}
    assert j["current_vertex"] == vs.cluster_of_move(j, "m05")["name"] == "Space" != j["aspect_cluster"]
    assert vs.moment_fold(j, m) == [] and m["shown"] == list(m["card_moves"].values())
    for n in m["cards"]:
        vs.check_move(j, vs.card_move(j, n)["id"], "new")
        vs.set_reflection(j, n, "it came up", True)
    vs.close_moment(j, llm)
    m2 = vs.current_moment(j)
    c = vs.cluster_by_name(j, m2["value"])
    assert c and set(m2["card_moves"].values()) <= set(c["moves"]) and not set(m2["card_moves"].values()) & set(j["first"])
    m = vs.current_moment(j)
    for n in m["cards"]:
        mv = vs.card_move(j, n)
        d = mv["detail"]
        assert d["steps"] and d["why"] and d["scene"][0].startswith("Imagine") and d["normally"] and d["experiment"]
    md = vs.cards_markdown(j)
    assert "Try 1 ·" in md and "Space" not in md.split("\n")[0]
    assert all(f"· {c['name']}" not in md for c in j["clusters"])
    assert "- id m" in m["expand"][0]["prompt"]


def test_closing_moves_to_another_value_and_never_repeats(pv):
    j, llm = pv
    seen_values, seen_moves = [], set()
    for _ in range(4):
        m = vs.current_moment(j)
        seen_values.append(m["value"])
        assert not (set(m["card_moves"].values()) & seen_moves)
        seen_moves |= set(m["card_moves"].values())
        for n in m["cards"]:
            vs.check_move(j, vs.card_move(j, n)["id"], "known")
            vs.set_reflection(j, n, "it came up once", True)
        vs.close_moment(j, llm)
        closed = j["moments"][-2]
        assert "CARD 1 (value: " in closed["prompt"] and "never name one" in closed["prompt"]
        assert closed["changed"] and all(c["name"] not in closed["changed"] for c in j["clusters"])
    assert len(set(seen_values)) == 4


def test_staying_on_a_value_tops_it_up(pv):
    j, llm = pv
    class Stay(vs.MockBackend):
        def complete(self, prompt, step="", max_tokens=0):
            raw = super().complete(prompt, step, max_tokens)
            if step == "close":
                d = json.loads(raw); d["next_focus"] = None; return json.dumps(d)
            return raw
    first = vs.current_moment(j)
    value = first["value"]
    for n in first["cards"]:
        vs.check_move(j, vs.card_move(j, n)["id"], "new")
        vs.set_reflection(j, n, "more of this", True)
    vs.close_moment(j, Stay())
    m = vs.current_moment(j)
    assert m["value"] == j["current_vertex"] == vs.cluster_of_move(j, j["first"][0])["name"] and len(m["cards"]) == 3
    assert not set(m["card_moves"].values()) & set(first["card_moves"].values())   # three new ones, written by MORE


def test_do_it_swaps_in_a_written_up_card(pv):
    j, llm = pv
    m = vs.current_moment(j)
    done = vs.card_move(j, "2")
    vs.check_move(j, done["id"], "done")
    new = vs.set_reflection_prior(j, done["id"], "I do this every time", llm)
    assert new and vs.card_move(j, "2") is new and new.get("detail")
    assert vs.card_ready(j, "2")


def test_chat_queues_only_things_to_try(pv):
    j, llm = pv
    assert vs.queue_from_update(j, {"star": [{"value": "Space", "reason": "x"}], "focus": {"value": "Pace", "reason": "y"}}) == []
    q = vs.queue_from_update(j, {"add": [{"when": "When it's quiet", "try": "Say the next thing early.", "why": "Then it lands.",
                                          "kind": "say", "who": "the group", "op": "extend"}]})
    assert len(q) == 1 and q[0]["type"] == "add"
    assert "Never name a value" in vs.build_chat_prompt(j)


def test_expand_drops_value_talk_and_drills():
    d, probs = vs.clean_detail({"title": "Set it up", "steps": ["Do it ten times.", "Go."], "why": ["You'll enjoy the teamwork."]}, "x")
    assert d is None and any("drill" in p for p in probs) and any("feel or value" in p for p in probs)
    good = {"title": "Set it up when Sam is stuck", "scene": ["Imagine you're three a side.", "Sam has it.", "You're on the left."],
            "normally": "Normally, you might wait.", "steps": "1. Stand there. 2. Turn. 3. Move.",
            "why": ["The other one has to go around you."], "experiment": ["Try it on the right.", "Try it later."]}
    d, probs = vs.clean_detail(good, "x")
    assert d and d["steps"] == ["Stand there.", "Turn.", "Move."] and not probs
    d, probs = vs.clean_detail({**good, "scene": ["You're waiting."], "normally": ""}, "x")
    assert d is None and any("needs a scene" in p for p in probs) and any('"normally"' in p for p in probs)


def test_values_problems_name_what_is_wrong():
    mv = lambda i, v, t="T": {"id": f"m{i:02d}", "value": v, "title": t,
                              "when": "When the one beside you has it and the others are spread out"}
    moves = [mv(i, f"V{i // 3}") for i in range(24)]
    assert vs.values_problems(moves, "x") == []
    moves[0]["title"] = ""
    moves = moves[:-2]
    probs = " ".join(vs.values_problems(moves, "x"))
    assert "has 1 things to try" in probs and 'no "title"' in probs


def test_a_move_is_a_moment_not_a_category():
    moves = [{"id": f"m{i:02d}", "value": f"V{i // 3}", "title": "T", "when": "On defense"} for i in range(24)]
    assert any("names a category, not a moment" in p for p in vs.values_problems(moves, "x"))


def test_first_moment_skips_a_value_that_is_a_route_to_the_goal(tmp_path):
    class Goalward(vs.MockBackend):
        def complete(self, prompt, step="", max_tokens=0):
            raw = super().complete(prompt, step, max_tokens)
            if step == "moves":
                d = json.loads(raw)
                for v in d["values"]:
                    v["toward_goal"] = v["name"] == "Space"   # the mock's first pick sits in Space
                return json.dumps(d)
            return raw
    llm = Goalward()
    j = vs.open_journal("mock", llm, llm, "I'm getting into bouldering and want stronger fingers", "bouldering",
                        "grip strength", out=str(tmp_path), per_value=True)
    assert vs.move_by_id(j, "m04")["toward_goal"] and vs.cluster_of_move(j, "m04")["name"] == "Space"
    assert j["current_vertex"] not in ("Space", j["aspect_cluster"])
    assert j["current_vertex"] == vs.cluster_of_move(j, "m07")["name"]     # the first gap value with a thing to do for someone else
    assert "m05" not in j["first"] and j["first"] == ["m07", "m08", "m09"]  # nothing from the goal-ward value


def test_cards_name_the_action_once_in_plain_words(pv):
    j, llm = pv
    named = [mv for mv in vs.polygon_moves(j) if mv.get("term")]
    assert named and all(" | term " in m["expand"][0]["prompt"] for m in [vs.current_moment(j)])
    base = {"title": "Stand still beside the one blocking your friend", "scene": ["Imagine you're three a side.", "Your friend has it.", "You're on the left."],
            "normally": "Normally, you might wait.", "steps": ["a", "b", "c"], "why": ["x"],
            "experiment": ["Try it on the right.", "Try it later."]}
    d, probs = vs.clean_detail(base, "x", term="screen")
    assert d is None and any("what the action is called" in p for p in probs)
    d, probs = vs.clean_detail({**base, "called": "This is called a screen"}, "x", term="screen")
    assert d is None and any("doesn't say what it is" in p for p in probs)
    d, probs = vs.clean_detail({**base, "called": "This is called a screen: standing still beside the person blocking your friend so your friend can get past."}, "x", term="screen")
    assert d and not probs
    md = "\n".join(vs.detail_lines({"detail": d}))
    assert "This is called a screen:" in md and "What it's called" not in md and "call out" not in md
    assert vs.called_name(d["called"]) == "screen"
    d, probs = vs.clean_detail(base, "x", term="")            # no everyday name: nothing to say
    assert d and d["called"] == "" and not probs


def test_words_so_far_collects_named_terms(pv):
    j, llm = pv
    for _ in range(3):
        m = vs.current_moment(j)
        for n in m["cards"]:
            vs.check_move(j, vs.card_move(j, n)["id"], "known")
            vs.set_reflection(j, n, "ok", True)
        vs.close_moment(j, llm)
    words = vs.words_so_far(j)
    names = [w["name"] for w in words]
    assert len(names) == len(set(names)) and all(w.get("means") for w in words)


# The words of the one activity with a ground truth (and its neighbours) never appear in the app's code or prompts,
# so examples written while steering by basketball can't leak into what every activity gets. The activity's name is
# checked by test_no_activity_leak; this checks its vocabulary.
GROUND_TRUTH_VOCAB = re.compile(
    r"\b(screens?|box(?:ing)? out|rebound\w*|dribbl\w*|defenders?|layups?|rim|pump fake|fast break|cutter|big man|"
    r"basket\w*|hoops?|court|teammates?|backdoor|closeout|goal-side|paint|three-point|free throw|"
    r"pitch|wicket|serve|racket|goalkeeper|offside)\b", re.I)


def test_no_ground_truth_vocabulary_in_the_app():
    for path in ("value_search.py", "app.py"):
        code = _code_text(path)
        found = sorted({m.group(0).lower() for m in GROUND_TRUTH_VOCAB.finditer(code)})
        assert not found, f"{path} uses words from one activity outside a comment: {found}"


def test_per_value_prompts_use_only_the_worked_examples():
    """The examples inside the per-value prompts come from EXAMPLE_ACTIVITIES (an instrument, a choir) and the scene
    instructions cover activities done alone."""
    vp = vs.PROMPT_MOVES_VALUES
    assert "In a choir" in vp and "if they do it alone" in vp
    assert "if they do it alone" in vs.PROMPT_EXPAND and "never by an invented name" in vs.PROMPT_EXPAND


@pytest.mark.parametrize("text,tells", [
    ("Your heart is pounding and you feel a bit dizzy.", False),     # a sensation is a fact of the activity
    ("Try it when you feel extra wiped out.", False),
    ("You'll feel your legs loosen after a few minutes.", False),
    ("You'll feel proud when it works.", True),
    ("You'll really enjoy the long ones.", True),
    ("It gives you a sense of belonging.", True),
    ("It's deeply satisfying.", True),
])
def test_value_tell_is_a_promised_payoff_not_a_sensation(text, tells):
    assert vs.tells_value(text) is tells


def test_ordinary_english_is_not_a_label():
    d, probs = vs.clean_detail({"title": "Finish with a kick", "scene": ["Imagine you're on your last loop.", "The bench is ahead.", "Your breathing is hard."],
                                "normally": "Normally, you might jog it in.", "builds_on": "You already pay attention to how you finish.",
                                "steps": ["a", "b", "c"], "why": ["The legs have more than they say."],
                                "experiment": ["Try it on a hill.", "Try it earlier."]}, "x")
    assert d and not probs


def test_person_read_keeps_what_the_activity_forces_and_where_they_wait():
    llm = vs.MockBackend()
    p = vs.read_person(llm, "I want to get better at timing, I go twice a week with a group", "the activity", "timing")
    assert p["defaults"] == ["take the turn when it comes round"] and p["idle"] == ["when the turn is someone else's"]
    known = vs.person_moves(p)
    assert [k["try"] for k in known][-1] == "take the turn when it comes round" and known[-1]["default"]
    assert not known[0]["default"]


def test_first_moment_prefers_a_gap_over_what_they_already_do(tmp_path):
    """The model's first pick sits in a value they already take part in; the first moment opens on a gap instead."""
    class AlreadyFirst(vs.MockBackend):
        def complete(self, prompt, step="", max_tokens=0):
            raw = super().complete(prompt, step, max_tokens)
            if step == "moves":
                d = json.loads(raw)
                for v in d["values"]:
                    v["for_them"] = {"Space": "already", "The other side": "gap"}.get(v["name"], v["for_them"])
                return json.dumps(d)
            if step == "first":   # the model insists on a pick from a value they already take part in
                return json.dumps({"first": ["m04", "m13", "m18"], "why": "x"})
            return raw
    llm = AlreadyFirst()
    j = vs.open_journal("mock", llm, llm, "x", "the activity", "timing", out=str(tmp_path), per_value=True)
    assert vs.move_by_id(j, "m04")["for_them"] == "already" and vs.move_by_id(j, "m13")["for_them"] == "gap"
    assert llm.calls["first"] == 2                                            # named in the re-ask, then repaired
    assert "m04" not in j["first"] and j["first"][:2] == ["m13", "m18"]
    assert j["current_vertex"] == vs.cluster_of_move(j, "m13")["name"]


def test_first_three_rules_live_in_code():
    mv = lambda i, v, **kw: {"id": f"m{i:02d}", "value": v, "title": "T", "who": "the group", "kind": "do",
                             "for_them": "gap", "for_whom": "self",
                             "when": "When the one beside you has it and the others are spread out", **kw}
    moves = [mv(i, f"V{i // 3}") for i in range(24)]
    moves[4]["for_whom"] = "other"
    assert vs.first_problems(moves, ["m03", "m04", "m05"], "x") == []
    for i in range(3):
        moves[i]["for_them"] = "goal"
    probs = " ".join(vs.first_problems(moves, ["m00", "m04", "m05"], "x"))
    assert "m00" in probs and "their goal" in probs
    probs = " ".join(vs.first_problems(moves, ["m06", "m07", "m08"], "x"))
    assert "done for someone else" in probs
    for i in (6, 7):
        moves[i]["kind"] = "notice"
    assert any("things to do" in p for p in vs.first_problems(moves, ["m06", "m07", "m08"], "x"))
    alone = [dict(m, who="solo") for m in moves]
    assert not any("someone else" in p for p in vs.first_problems(alone, ["m06", "m07", "m08"], "x"))
    # a solo activity with a little company (a few things with others), or one done only against an opponent: no such rule
    mostly_alone = [dict(m, who="one other" if i < 4 else "solo") for i, m in enumerate(moves)]
    assert not vs.partners_involved(mostly_alone) and not any("someone else" in p for p in vs.first_problems(mostly_alone, ["m06", "m07", "m08"], "x"))
    versus = [dict(m, who="the other side") for m in moves]
    assert not vs.partners_involved(versus)
    assert vs.partners_involved(moves)
    assert vs.repair_first(moves, ["m00", "m04", "m05"]) == ["m04", "m05", "m03"]   # the goal pick goes; the first gap "do" fills in


