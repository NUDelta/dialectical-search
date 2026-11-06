"""
Score the first moment against a ground-truth goal state (evals/ground_truth/<activity>.md, the "Goal state" block).

Runs the opening (person read with the given short answers, then the polygon and moment 1) N times and reports, per run,
which of the expected first-moment items showed up on the three cards, and which appeared anywhere on the polygon.
Matching is by the keywords in the ground-truth file, against each card's title, term, when and try. The app never
reads this file or the ground truth; basketball words live only here and in evals/ground_truth/.

    python evals/run_goal_state.py --activity basketball --runs 3 --backend claude
    python evals/run_goal_state.py --activity basketball --backend mock       # the script itself
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import value_search as vs  # noqa: E402


def load_goal_state(activity: str) -> dict:
    text = (HERE / "ground_truth" / f"{activity}.md").read_text(encoding="utf-8")
    m = re.search(r"## Goal state.*?```yaml\n(.*?)```", text, flags=re.S)
    if not m:
        raise SystemExit(f"no 'Goal state' yaml block in {activity}.md")
    block = m.group(1)
    answer = re.search(r'^answer:\s*"(.*)"\s*$', block, flags=re.M).group(1)
    answers = json.loads(re.search(r"^answers:\s*(\[.*\])\s*$", block, flags=re.M).group(1))
    items = {}
    for line in block.splitlines():
        mm = re.match(r"^\s{2}([^:]+):\s*(\[.*\])\s*$", line)
        if mm:
            items[mm.group(1).strip()] = json.loads(mm.group(2))
    return {"answer": answer, "answers": answers, "first_moment": items}


def card_text(mv: dict) -> str:
    d = mv.get("detail") or {}
    return " ".join(str(x) for x in [mv.get("title"), mv.get("term"), mv.get("when"), mv.get("try"), d.get("title"),
                                     d.get("called"), *(d.get("steps") or [])] if x).lower()


def hits(text: str, keywords: list[str]) -> bool:
    return any(k.lower() in text for k in keywords)


def one_run(gs: dict, backend_kind: str, model: str | None, out: str) -> dict:
    b = vs.make_backend(backend_kind, model)
    act, asp = vs.extract(b, gs["answer"])
    act, asp = act or "the activity", asp or "getting started"
    p = vs.read_person(b, gs["answer"], act, asp)
    if p["questions"]:
        qa = [{"q": q, "a": gs["answers"][i] if i < len(gs["answers"]) else ""} for i, q in enumerate(p["questions"])]
        asked = p["questions"]
        p = vs.read_person(b, gs["answer"], act, asp, qa)
        p["questions"] = asked
    j = vs.open_journal(backend_kind, b, b, gs["answer"], act, asp, out=out, person=p, per_value=True)
    m = vs.current_moment(j)
    cards = [vs.card_move(j, c) for c in m["cards"]]
    on_cards = {name: any(hits(card_text(mv), kws) for mv in cards) for name, kws in gs["first_moment"].items()}
    on_polygon = {name: any(hits(card_text(mv), kws) for mv in vs.polygon_moves(j)) for name, kws in gs["first_moment"].items()}
    return {"journal": j["dir"], "idle": p.get("idle"), "value": m["value"],
            "cards": [vs.card_title(mv) for mv in cards], "on_cards": on_cards, "on_polygon": on_polygon}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--backend", default="claude", choices=["claude", "local", "mock"])
    ap.add_argument("--model")
    ap.add_argument("--out", default=str(HERE / "results" / "goal_state"))
    args = ap.parse_args()
    gs = load_goal_state(args.activity)
    results = []
    for i in range(args.runs):
        r = one_run(gs, args.backend, args.model, args.out)
        results.append(r)
        got = [k for k, v in r["on_cards"].items() if v]
        print(f"run {i + 1}: moment 1 = {r['cards']}\n        on the cards: {got or 'none'} "
              f"({len(got)}/{len(gs['first_moment'])}); on the polygon: {[k for k, v in r['on_polygon'].items() if v]}")
    n = len(gs["first_moment"])
    per_item = {k: sum(1 for r in results if r["on_cards"][k]) for k in gs["first_moment"]}
    print(f"\nfirst-moment hits: {sum(sum(r['on_cards'].values()) for r in results)}/{n * len(results)} "
          f"({', '.join(f'{k} {v}/{len(results)}' for k, v in per_item.items())}); "
          f"on the polygon: {sum(sum(r['on_polygon'].values()) for r in results)}/{n * len(results)}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.activity}-{vs.now().replace(':', '')}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
