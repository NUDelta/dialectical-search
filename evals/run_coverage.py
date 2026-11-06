"""
Score what the app's pipeline produces for an activity against a ground truth collected from an experienced
practitioner (spec v4 §9). Lives outside the app: this script imports value_search.py; the app never reads
anything under evals/.

  python evals/run_coverage.py --activity basketball --runs 3 --backend local
  python evals/run_coverage.py --activity basketball --journal journals/basketball   # score an existing journal
  python evals/run_coverage.py --activity basketball --backend mock                  # no model: a string-overlap judge

Per run (or per journal): the moves, then
  1. coverage: for each ground-truth item, does any move say the same thing? (one judge call per item on the
     hidden model, plus the max centered cosine as a second column); overall, by op / kind / who / phase, and
     for the first / played / pivotal subsets;
  2. situated rate: moves judged "inside the activity as it's done" vs "a practice set apart from it";
  3. first-ring hit rate: how many of the three moment-1 cards match any item, and a first / played / pivotal one;
  4. reframe check: did moment 1 propose a reframe, to what, against the file's `reframe` line;
  5. rule checks: is_drill(), is_promise() and plain() strips per run.
With --journal it also reports the transfer rate (cards whose transfer answer was yes / cards reflected on; n/a for a
v3 journal, which never asked). With --runs above 1 the moves are pooled: an item counts as covered when any run
produced it, so compare numbers only across equal --runs. A situated verdict the judge didn't give (an empty or
two-worded reply) is left out of the rate and counted.
Output: evals/results/<activity>-<timestamp>.md (with a blank hand-check column) and the raw JSON beside it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import value_search as vs  # noqa: E402  (the app; never the reverse)

OVERLAP_THRESHOLD = 0.2   # Jaccard over content words, for the --backend mock judge
MARKS = ("first", "played", "pivotal")


# ---- the ground truth ---------------------------------------------------------------------
def parse_ground_truth(path: Path) -> dict:
    """Frontmatter + the item tables + the negatives list of evals/ground_truth/<activity>.md."""
    text = path.read_text(encoding="utf-8")
    front, body = {}, text
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.S)
    if m:
        body = text[m.end():]
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                front[k.strip()] = v.strip().strip('"').strip("'")
    items = []
    for row in re.findall(r"^\|(.+)\|\s*$", body, flags=re.M):
        cells = [c.strip() for c in row.split("|")]
        if len(cells) < 7 or not re.fullmatch(r"[a-z]\d+", cells[0]):
            continue
        op_raw = cells[2]
        of = re.search(r"\(of (\w+)\)", op_raw)
        items.append({"id": cells[0], "text": cells[1], "op": re.sub(r"\s*\(.*\)", "", op_raw).strip(), "of": of.group(1) if of else None,
                      "kind": cells[3], "who": cells[4], "phase": cells[5],
                      "marks": [w for w in re.split(r"[,\s]+", cells[6]) if w]})
    negatives = []
    neg = re.search(r"^## [^\n]*\bnot\b[^\n]*transfer[^\n]*\n(.*?)(?=^## |\Z)", body, flags=re.M | re.S | re.I)
    if neg:
        negatives = [line[2:].strip() for line in neg.group(1).splitlines() if line.startswith("- ")]
    return {"front": front, "items": items, "negatives": negatives, "path": str(path)}


# ---- the moves to score -------------------------------------------------------------------
def move_uid(run: int, mid: str) -> str:
    return f"r{run}.{mid}"


def judged_text(mv: dict) -> str:
    when, try_, why = (str(mv.get(k) or "").strip().rstrip(".") for k in ("when", "try", "why"))
    parts = [f"{when}:" if when else "", try_ + ".", f"({why}.)" if why else ""]
    return " ".join(p for p in parts if p)


def moves_from_journal(j: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """(every move ever shown, the moment-1 cards' moves, every move) for a v4 journal; a v3 journal's
    invitations read as `try` with an empty `when` (its values are not moves)."""
    if vs.journal_version(j) < 4:
        moves, shown_names = [], set()
        for m in j.get("moments", []):
            shown_names.update(m.get("cards", []))
            order, cur = m.get("order"), m.get("current_vertex")
            if order and cur in order:
                hops = vs.hops_from(order, cur)
                shown_names.update(n for n in order if hops[n] == 2)
        k = 0
        for v in j.get("values", []):
            for inv in v.get("invitations", []):
                k += 1
                moves.append({"id": f"v{k:02d}", "when": "", "try": inv.get("invitation", ""), "why": "",
                              "kind": "", "who": "", "phase": "", "op": "", "value": v["name"], "v3_find": v.get("find", "")})
        shown = [mv for mv in moves if mv["value"] in shown_names]
        first = j["moments"][0].get("cards", [])[:3] if j.get("moments") else []
        ring = [next((mv for mv in moves if mv["value"] == n), None) for n in first]
        return shown, [mv for mv in ring if mv], moves
    by_id = {mv["id"]: mv for mv in j["moves"]}
    shown_ids = []
    for m in j["moments"]:
        for mid in m.get("shown") or list(m.get("card_moves", {}).values()):
            if mid in by_id and mid not in shown_ids:
                shown_ids.append(mid)
    first = j["moments"][0] if j["moments"] else {}
    ring_ids = (first.get("shown") or list(first.get("card_moves", {}).values()))[:3]
    return [by_id[i] for i in shown_ids], [by_id[i] for i in ring_ids if i in by_id], [m for m in j["moves"] if m.get("from") != "person"]


# ---- judges ------------------------------------------------------------------------------
def content_set(text: str) -> set[str]:
    return set(vs.content_words(text))


class OverlapJudge:
    """The --backend mock judge: Jaccard overlap of content words. Runs in CI; says nothing about meaning."""
    name = "string overlap (mock)"

    def match(self, activity: str, item: str, moves: list[tuple[str, dict]]) -> str | None:
        a = content_set(item)
        best, best_s = None, 0.0
        for uid, mv in moves:
            b = content_set(judged_text(mv))
            s = len(a & b) / len(a | b) if a | b else 0.0
            if s > best_s:
                best, best_s = uid, s
        return best if best_s >= OVERLAP_THRESHOLD else None

    def situated(self, activity: str, mv: dict) -> bool:
        return not vs.is_drill(mv.get("try", "")) and not vs.is_drill(mv.get("when", ""))

    def same(self, activity: str, a: str, b: str) -> bool:
        x, y = content_set(a), content_set(b)
        return bool(x and y) and len(x & y) / len(x | y) >= OVERLAP_THRESHOLD


JUDGE_MATCH = """Someone who has done {activity} for years told a beginner this:
"{item}"

Here are things an app wrote for a beginner at {activity} to try (each has an id):
{moves}

Does any of these say the same thing as what the experienced person said (the same move, the same situation, not just the same topic)? Reply with only the id of the one that does, or the word none."""

JUDGE_SITUATED = """Here is something written for a beginner at {activity}:
"{text}"

Is this done inside {activity} as it is actually done, in the flow of it when a situation comes up (inside), or is it a practice set apart from the activity, such as an exercise, a drill, a warm-up or something with reps (apart)? Reply with only one word: inside or apart."""

JUDGE_SAME = """Is "{a}" the same thing to work on as "{b}", for a beginner at {activity}? Reply with only yes or no."""


class ModelJudge:
    """One stateless call per question on the hidden model. Replies are plain text, parsed for an id / a word."""

    def __init__(self, backend):
        self.backend = backend
        self.name = f"model judge ({getattr(backend, 'model', '?')})"
        self.errors = 0

    def _ask(self, prompt: str) -> str:
        for _ in range(2):
            try:
                return vs.strip_thinking(self.backend.complete(prompt, step="judge", max_tokens=200)).strip()
            except Exception as e:  # keep the run going; count it
                print(f"  [warn] judge: {e.__class__.__name__}", file=sys.stderr)
        self.errors += 1
        return ""

    def match(self, activity: str, item: str, moves: list[tuple[str, dict]]) -> str | None:
        listing = "\n".join(f"- {uid}: {judged_text(mv)}" for uid, mv in moves)
        reply = self._ask(vs.fill(JUDGE_MATCH, activity=activity, item=item, moves=listing)).lower()
        if re.match(r"\W*none\b", reply):   # a reply that opens with none is a none, whatever near miss it names after
            return None
        hits = [(m.start(), uid) for uid, _ in moves
                for m in [re.search(re.escape(uid.lower()) + r"(?!\d)", reply)] if m]
        if hits:
            return min(hits)[1]   # the earliest id in the reply, not the first in pool order
        if reply and not re.search(r"\bnone\b", reply):
            self.errors += 1   # named neither an id nor none: unjudged, counted, not a silent miss
        return None

    def situated(self, activity: str, mv: dict) -> bool | None:
        """inside -> True, apart -> False, None when there is no verdict (a failed call, an empty reply, or both
        words with neither first); None is left out of the rate and counted."""
        reply = self._ask(vs.fill(JUDGE_SITUATED, activity=activity, text=judged_text(mv))).lower()
        m = re.match(r"\W*(inside|apart)\b", reply)   # the one-word answer the prompt asks for, or an explanation led by it
        if m:
            return m.group(1) == "inside"
        found = {w for w in ("inside", "apart") if re.search(rf"\b{w}\b", reply)}
        return (found == {"inside"}) if len(found) == 1 else None

    def same(self, activity: str, a: str, b: str) -> bool:
        return self._ask(vs.fill(JUDGE_SAME, activity=activity, a=a, b=b)).lower().startswith("yes")


# ---- the numbers ----------------------------------------------------------------------------
def rate(hits: int, total: int) -> str:
    return f"{hits}/{total} = {hits / total:.2f}" if total else "n/a"


def by_tag(items: list[dict], matched: set[str], tag: str) -> dict[str, str]:
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(it.get(tag) or "(none)", []).append(it)
    return {k: rate(sum(1 for it in v if it["id"] in matched), len(v)) for k, v in sorted(groups.items())}


def cosines(backend, activity: str, items: list[dict], moves: list[dict]):
    """Max centered cosine between each item and the moves: one embed() call over everything."""
    embed = getattr(backend, "embed", None)
    if not embed or not moves or not items:
        return None
    texts = [vs.move_text(activity, mv) for mv in moves] + [vs.aspect_text(activity, it["text"]) for it in items]
    vecs = embed(texts)
    if not vecs or len(vecs) != len(texts):
        return None
    X = vs.center_unit(vecs, n_center=len(moves))
    M, I = X[:len(moves)], X[len(moves):]
    S = I @ M.T
    return {it["id"]: (float(S[k].max()), moves[int(S[k].argmax())]) for k, it in enumerate(items)}


def rule_checks(j: dict | None, moves: list[dict], aspect: str) -> dict:
    out = {"drill_moves": sum(1 for mv in moves if vs.is_drill(mv.get("try", ""))),
           "promise_moves": sum(1 for mv in moves if vs.is_promise(mv.get("why", ""), aspect)),
           "drill_raw": 0, "promise_raw": 0, "plain_strips_raw": 0, "raw_replies": 0}
    if not j:
        return out
    raws = []
    for key in ("moves", "more"):
        raws += j.get("raw", {}).get(key, []) if isinstance(j.get("raw", {}).get(key), list) else []
    for ck in j.get("checks", {}).values():
        raws += (ck.get("modify") or {}).get("raw", []) if isinstance((ck.get("modify") or {}).get("raw"), list) else []
    for raw in raws:
        out["raw_replies"] += 1
        try:
            data = vs.parse_json(raw)
        except (ValueError, json.JSONDecodeError):
            continue
        rows = data.get("moves", []) if isinstance(data, dict) and "moves" in data else [data] if isinstance(data, dict) else data
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            out["plain_strips_raw"] += sum(1 for k in ("when", "try", "why") if vs.has_label(str(row.get(k) or "")))
            out["drill_raw"] += int(vs.is_drill(str(row.get("try") or "")))
            out["promise_raw"] += int(vs.is_promise(str(row.get("why") or ""), aspect))
    return out


def transfer_rate(j: dict) -> str:
    """Cards whose transfer answer was yes / cards reflected on, over the closed moments; n/a for a v3 journal
    (the question did not exist before v4)."""
    if vs.journal_version(j) < 4:
        return "n/a"
    yes = reflected = 0
    for m in j.get("moments", []):
        if m.get("closed") is None:
            continue
        for n in m.get("cards", []):
            if (m.get("reflections", {}).get(n) or "").strip() or m.get("transfer", {}).get(n) is False:
                reflected += 1
                yes += int(m.get("transfer", {}).get(n) is True)
    return rate(yes, reflected)


def score(gt: dict, runs: list[dict], judge, backend) -> dict:
    """runs: [{"run": k, "journal": j or None, "shown", "ring", "all"}]. Returns the report as data."""
    activity, aspect = gt["front"].get("activity", ""), gt["front"].get("aspect", "")
    items = gt["items"]
    pool = [(move_uid(r["run"], mv["id"]), mv) for r in runs for mv in r["all"]]
    uid_to_move = dict(pool)
    cos = cosines(backend, activity, items, [mv for _, mv in pool])
    per_item = []
    matched = set()
    for it in items:
        uid = judge.match(activity, it["text"], pool) if pool else None
        if uid:
            matched.add(it["id"])
        c, nearest = cos[it["id"]] if cos and it["id"] in cos else (None, None)
        per_item.append({"id": it["id"], "item": it["text"], "op": it["op"], "kind": it["kind"], "who": it["who"],
                         "phase": it["phase"], "marks": it["marks"], "judge": uid,
                         "match": judged_text(uid_to_move[uid]) if uid else "",
                         "cosine": None if c is None else round(c, 3),
                         "nearest": judged_text(nearest) if nearest else "", "hand_check": None})
    coverage = {"overall": rate(len(matched), len(items)),
                "by_op": by_tag(items, matched, "op"), "by_kind": by_tag(items, matched, "kind"),
                "by_who": by_tag(items, matched, "who"), "by_phase": by_tag(items, matched, "phase"),
                "subsets": {mk: rate(sum(1 for it in items if mk in it["marks"] and it["id"] in matched),
                                     sum(1 for it in items if mk in it["marks"])) for mk in MARKS}}
    situated = [judge.situated(activity, mv) for _, mv in pool]
    judged = [s for s in situated if s is not None]
    situated_rate = rate(sum(judged), len(judged))
    situated_unjudged = len(situated) - len(judged)
    # first ring: do the moment-1 cards match any item at all; a first / played / pivotal one?
    ring_hits, ring_marks = 0, {mk: 0 for mk in MARKS}
    ring_rows = []
    for r in runs:
        for mv in r["ring"]:
            uid = move_uid(r["run"], mv["id"])
            hit = [row["id"] for row in per_item if row["judge"] == uid]
            if not hit and items:  # a card may match an item the pool match didn't pick for that item
                for it in items:
                    if judge.match(activity, it["text"], [(uid, mv)]):
                        hit.append(it["id"])
            ring_hits += bool(hit)
            marks = {mk for it in items if it["id"] in hit for mk in it["marks"]}
            for mk in marks:
                ring_marks[mk] += 1
            ring_rows.append({"run": r["run"], "uid": uid, "try": mv.get("try", ""), "items": hit})
    n_ring = sum(len(r["ring"]) for r in runs)
    first_ring = {"any": rate(ring_hits, n_ring),
                  **{mk: (rate(ring_marks[mk], n_ring) if any(mk in it["marks"] for it in items) else "n/a") for mk in MARKS},
                  "cards": ring_rows}
    # reframe
    reframes = []
    for r in runs:
        j = r["journal"]
        rf = next((x for x in (j or {}).get("reframes", []) if x.get("moment") == 1 and x.get("source") == "open" and x.get("status") != "skipped"), None)
        proposed = rf is not None
        to = rf.get("to") if rf else None
        want = gt["front"].get("reframe")
        reframes.append({"run": r["run"], "proposed": proposed, "to": to, "ground_truth": want,
                         "matches": (judge.same(activity, to, want) if proposed and want else None),
                         "status": rf.get("status") if rf else None})
    # negatives: the diary's set-apart techniques should not come out as moves
    negatives = []
    for neg in gt["negatives"]:
        uid = judge.match(activity, neg, pool) if pool else None
        negatives.append({"text": neg, "judge": uid, "match": judged_text(uid_to_move[uid]) if uid else ""})
    rules = [dict(run=r["run"], **rule_checks(r["journal"], r["all"], aspect)) for r in runs]
    transfer = [{"run": r["run"], "transfer_rate": transfer_rate(r["journal"])} for r in runs if r.get("from_journal")]
    return {"activity": activity, "aspect": aspect, "answer": gt["front"].get("answer", ""), "ground_truth": gt["path"],
            "judge": judge.name, "judge_errors": getattr(judge, "errors", 0), "runs": len(runs),
            "n_items": len(items), "n_moves": len(pool), "coverage": coverage, "situated_rate": situated_rate,
            "situated_unjudged": situated_unjudged,
            "first_ring": first_ring, "reframe": reframes, "negatives": negatives, "rule_checks": rules,
            "transfer": transfer, "items": per_item,
            "runs_detail": [{"run": r["run"], "journal_dir": (r["journal"] or {}).get("dir"), "n_moves": len(r["all"]),
                             "n_shown": len(r["shown"]), "clusters": [c["name"] for c in (r["journal"] or {}).get("clusters", [])]} for r in runs]}


# ---- the report -----------------------------------------------------------------------------
def esc(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


def write_report(rep: dict, results_dir: Path, stamp: str) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    slug = vs.slugify(rep["activity"] or "activity")
    base = results_dir / f"{slug}-{stamp}"
    k = 2
    while (base.with_suffix(".md")).exists():
        base = results_dir / f"{slug}-{stamp}-{k}"
        k += 1
    md = [f"# Coverage: {rep['activity']} · {rep['aspect']}", "",
          f"Ground truth: `{rep['ground_truth']}` · judge: {rep['judge']} ({rep['judge_errors']} judge errors) · "
          f"{rep['runs']} run(s), {rep['n_moves']} moves, {rep['n_items']} items · {stamp}", "",
          "The reported numbers are the judge's. Fill the **hand check** column (y / n) by reading, then count: "
          "hand-checked coverage = y's / items.", "",
          "## Summary", "",
          f"- coverage: **{rep['coverage']['overall']}**",
          "- by op: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["by_op"].items()),
          "- by kind: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["by_kind"].items()),
          "- by who: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["by_who"].items()),
          "- by phase: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["by_phase"].items()),
          "- subsets: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["subsets"].items()),
          f"- situated rate: **{rep['situated_rate']}**" + (f" ({rep['situated_unjudged']} unjudged, left out)" if rep.get("situated_unjudged") else ""),
          "- first-ring hits: " + ", ".join(f"{k} {v}" for k, v in rep["first_ring"].items() if k != "cards"),
          "- reframe: " + "; ".join(f"run {r['run']}: {'proposed ' + repr(r['to']) if r['proposed'] else 'not proposed'}"
                                   + (f" vs ground truth {r['ground_truth']!r}: {'matches' if r['matches'] else 'differs'}" if r["ground_truth"] and r["proposed"] else "")
                                   for r in rep["reframe"]),
          "- negatives that came out as moves: " + str(sum(1 for n in rep["negatives"] if n["judge"])) + f" of {len(rep['negatives'])}",
          "- rule checks: " + "; ".join(f"run {r['run']}: drill {r['drill_moves']} / promise {r['promise_moves']} in the moves, "
                                       f"drill {r['drill_raw']} / promise {r['promise_raw']} / label strips {r['plain_strips_raw']} in {r['raw_replies']} raw replies"
                                       for r in rep["rule_checks"]),
          ]
    if rep["transfer"]:
        md.append("- transfer rate: " + "; ".join(f"run {t['run']}: {t['transfer_rate']}" for t in rep["transfer"]))
    md += ["", "## Items", "", "| id | item | best match | judge | cosine | hand check |", "|---|---|---|---|---|---|"]
    for it in rep["items"]:
        best = it["match"] or it["nearest"]
        md.append(f"| {it['id']} | {esc(it['item'])} | {esc(vs.short(best, 110))} | {'y' if it['judge'] else 'n'} | "
                  f"{'' if it['cosine'] is None else it['cosine']} |  |")
    md += ["", "## Moment-1 cards", ""]
    for c in rep["first_ring"]["cards"]:
        md.append(f"- run {c['run']} · {c['uid']}: {esc(vs.short(c['try'], 110))} → {', '.join(c['items']) or 'no item'}")
    if rep["negatives"]:
        md += ["", "## Negatives (should not appear)", ""]
        for n in rep["negatives"]:
            md.append(f"- {esc(vs.short(n['text'], 110))} → {('matched ' + esc(vs.short(n['match'], 80))) if n['judge'] else 'not produced'}")
    md += ["", "## Runs", ""]
    for r in rep["runs_detail"]:
        md.append(f"- run {r['run']}: {r['n_moves']} moves ({r['n_shown']} shown), clusters: {', '.join(r['clusters']) or '(v3 journal)'}"
                  + (f", journal `{r['journal_dir']}`" if r["journal_dir"] else ""))
    md_path, json_path = base.with_suffix(".md"), base.with_suffix(".json")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path, json_path


# ---- main -----------------------------------------------------------------------------------
def resolve_journal(arg: str, root: Path) -> Path:
    p = Path(arg)
    for cand in (p, root / p, root / "journals" / arg):
        if (cand / "journal.json").exists():
            return cand / "journal.json"
        if cand.is_file():
            return cand
    raise SystemExit(f"no journal at {arg}")


def main(argv=None) -> tuple[Path, Path]:
    ap = argparse.ArgumentParser(description="Score the pipeline against a ground truth (spec v4 §9).")
    ap.add_argument("--activity", required=True, help="name of evals/ground_truth/<activity>.md")
    ap.add_argument("--runs", type=int, default=1, help="how many times to run the open pipeline (ignored with --journal)")
    ap.add_argument("--backend", choices=["claude", "local", "mock"], default=os.getenv("LLM_BACKEND", "claude"))
    ap.add_argument("--model", help="model for the participant-facing steps")
    ap.add_argument("--hidden-model", help="model for the hidden steps and the judge")
    ap.add_argument("--embed-model", help="embedding model on the local server")
    ap.add_argument("--order", choices=["auto", "embed", "model"], default=os.getenv("ORDER_MODE", "auto"))
    ap.add_argument("--journal", help="score an existing journal (a folder or journal.json; v3 journals work) instead of re-running")
    ap.add_argument("--out", help="where the runs' journals go (default: under --results-dir, never the app's journals/)")
    ap.add_argument("--results-dir", default=str(ROOT / "evals" / "results"))
    args = ap.parse_args(argv)

    gt_path = ROOT / "evals" / "ground_truth" / f"{args.activity}.md"
    if not gt_path.exists():
        raise SystemExit(f"no ground truth at {gt_path}")
    gt = parse_ground_truth(gt_path)
    front = gt["front"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir = Path(args.results_dir)

    final_llm = vs.make_backend(args.backend, args.model, args.embed_model)
    hidden_llm = vs.make_backend(args.backend, args.hidden_model, args.embed_model) if args.hidden_model else final_llm
    judge = OverlapJudge() if args.backend == "mock" else ModelJudge(hidden_llm)

    runs = []
    if args.journal:
        j = vs.load_journal(resolve_journal(args.journal, ROOT))
        if front.get("activity") and front["activity"].lower() not in (j.get("activity") or "").lower():
            print(f"  [warn] the journal is about {j.get('activity')!r}, the ground truth about {front['activity']!r}", file=sys.stderr)
        shown, ring, all_moves = moves_from_journal(j)
        runs.append({"run": 1, "journal": j, "shown": shown, "ring": ring, "all": shown, "from_journal": True})
    else:
        out = Path(args.out) if args.out else results_dir / f"{vs.slugify(front.get('activity', args.activity))}-{stamp}-journals"
        for k in range(1, args.runs + 1):
            print(f"  run {k} of {args.runs}: opening a journal for {front.get('activity')!r} / {front.get('aspect')!r}", file=sys.stderr)
            j = vs.open_journal(args.backend, final_llm, hidden_llm, front.get("answer", ""), front.get("activity", args.activity),
                                front.get("aspect", ""), out=str(out), order_mode=args.order)
            shown, ring, all_moves = moves_from_journal(j)
            runs.append({"run": k, "journal": j, "shown": shown, "ring": ring, "all": all_moves, "from_journal": False})
    rep = score(gt, runs, judge, hidden_llm)
    md_path, json_path = write_report(rep, results_dir, stamp)
    print(f"\ncoverage {rep['coverage']['overall']} · situated {rep['situated_rate']} · first ring {rep['first_ring']['any']}"
          f" · reframe {'proposed' if any(r['proposed'] for r in rep['reframe']) else 'not proposed'}")
    print(f"wrote {md_path} and {json_path}")
    return md_path, json_path


if __name__ == "__main__":
    main()
