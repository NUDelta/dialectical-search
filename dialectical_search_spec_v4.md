# Spec: Dialectical Search, iteration 4 — moves

**Scope:** change what goes on a card from a *value* to a *move* (when / try / why); build the polygon from moves (clusters as vertices, named afterward) instead of from a list of values; add a "have you thought of this before?" check with three answers and a reflect-now branch; add operations and dimensions as hidden tags on each move; add `reframe` as a queued change on the goal; add a transfer question to the reflection; add an eval outside the app that scores a run against a ground truth collected from an experienced practitioner. Still two files plus tests, plus an `evals/` folder the app never reads. No web search yet.

**Built from** the 10/15 diary, the 10/15 ground-truth list, the project description, and the design conversation of 10/20. Where the conversation settled a point it's stated as settled; the open points are at the end.

**Starting point:** the v3 code. Copy `value_search.py`, `app.py`, `test_value_search.py`, `READING.md`, `requirements.txt`, `env.example` and `.streamlit/` into this folder, then make the changes below. v3's spec and CLAUDE.md stay in the v3 folder; this spec supersedes v3 §2, §3 and §6 and amends the rest.

**Activity-neutral, by rule (§10).** Basketball is the first eval activity, not the design target. Nothing in the app knows what activity it's on beyond the two words the person typed.

---

## 0. What changed in the thinking

v3's gap wasn't "values vs. concrete." The concreteness axis put *techniques* (shooting form, dribbling drills) at the concrete end, and techniques are things you practise apart from the activity and need a pause to execute. What transferred in the 10/15 game was a different concrete thing: *moves* — set a screen, drop off your man toward the ball, shoot only when someone's under the rim, call "help." A move is done inside the activity as it's actually done; the activity keeps presenting the situation it applies in; and it comes with the reason an experienced person would give, which is what makes it intelligible. The shooting-form advice failed not because it was consequential but because there was never a moment in the game to use it. v3's invitation rule ("never names an outcome, a benefit or a payoff") was written against the technique failure and accidentally forbids the thing that worked.

v4 makes the move the unit, lets the values be whatever moves cluster into, and keeps the reflection loop, which the diary says is the part that works.

The theory doesn't change. A move's `why` is a proleptic reason (Callard): the person acts on it before they can see what it's for, and the reflection box is where they say what it turned out to be for. Brewer's dialectic happens between the card and the reflection, as before; what's new is that the card is now something the activity will give them a chance to do. The vague values (teamwork, bodily awareness) are reached through the specific, as the diary says — so they are cluster names, found after the fact, not cards.

---

## 1. The move (replaces the value as the unit on a card)

A **move** is one thing an experienced practitioner would tell a beginner to try next time, inside the activity. Fields:

| field | shown | what it is |
|---|---|---|
| `when` | yes | the situation it applies in, in the activity's own terms. One clause. |
| `try` | yes | the move. One or two sentences someone might say out loud. |
| `why` | yes | the reason an experienced person would give, in the activity's own terms. One or two sentences. |
| `kind` | no | `do` / `notice` / `say` / `be` (§5) |
| `who` | no | `solo` / `one other` / `the group` / `the other side` (§5) |
| `phase` | no | which part of the activity it belongs to, in the model's words for this activity (§5) |
| `op` | no | `extend` / `condition` / `loosen` / `substitute` / `pair` / `name` (§4) |
| `targets` | no | for `condition`, `loosen`, `pair`, and for any move about the goal itself: the id of the move it modifies, or the reserved id `aspect` |
| `after` | no | optional: the id of a move this one only makes sense after (§4, "defer") |
| `rank` | no | the model's "say this first" order |
| `state` | no | `unchecked` / `new` / `known` / `done` (§3) |
| `id` | no | `m01`… |

**The move rule** (replaces v3's invitation rule; goes in "things to keep stable"):

> A move is done inside the activity as the person actually does it, without pausing it, not in a practice set apart from it. It has no count and no completion condition. It carries the reason an experienced practitioner would give, in the activity's own terms. It never shows its tags.

On `why`: it may say *what happens* in the activity if you do or don't do the move — that is the proleptic reason, and it's what made "only shoot with someone under the rim" intelligible. It may not *promise* anything about the person's goal ("this will make you a better shooter") and it may not sell the move. "What happens" is allowed; "what you'll get" is not.

"Instead" is allowed at the move level (`substitute`: less of this, more of that). At the goal level it stays "and, not instead of": `reframe` (§6) says "for now" and keeps the old goal on the polygon.

**Solo activities.** For an activity done alone, `who: solo` is normal and the rule still bites: the move happens inside a real session of the activity (playing the piece through, the run itself, the pot on the wheel), not in an exercise with reps. If the activity *is* practice (practising an instrument), the session is the activity, and the move is something to do inside a session when a situation comes up; the ban on counts and completion conditions is what keeps it a move. The model is told this in the format block.

---

## 2. The pipeline: moves first, values as cluster names

v3 asked for values and hung invitations off each one. v4 inverts it.

```
participant ── answers the opening question
                    │
   EXTRACT ─────────────► activity, aspect                        (unchanged)
   PROMPT 1 ────────────► example                                 (unchanged)
   PROMPT MOVES ────────► phases, 20–30 moves, first three        (new; replaces PROMPT 2)
   CLUSTER ─────────────► 8–12 clusters of moves                  (embeddings; or the model when embeddings are off)
   PROMPT NAME ─────────► name + inside + find per cluster        (PROMPT 3's slot; new format block)
   ORDER ───────────────► cycle order over cluster centroids      (v3's cycle code, on centroids)
                    │
   moment 1 opens ──────► focus = the cluster nearest the aspect; three cards = focus + two neighbours, each showing its first move
                         (+ a queued reframe, if moment 1 earns one — §6)
```

### 2.1 PROMPT MOVES (new; replaces PROMPT 2)

`PROMPT_2_VALUES` and its format block are retired. Leave the constant in the file, unused, with a one-line comment, so Travis's wording isn't lost. The new prompt is Claude's wording and Travis is free to rewrite it; the format block is what the code depends on.

The prompt, in substance:

> You have done {activity} for years. You're watching someone who has just started and who, right now, cares only about {aspect}. Over the next few times they do it, you'd tell them things to try — not things to practise on their own, but things to do inside {activity} as it's actually done, when a particular situation comes up.
>
> First, list the parts {activity} divides into, the way people who do it would divide it (3–6 short phrases).
>
> Then list 20–30 things you'd tell them to try. For each: the situation it applies in, the thing to try, and the reason you'd give — the reason people who've done this a long time actually give, in the words they use. Include:
> - things they haven't thought of yet, in parts of {activity} they aren't looking at;
> - things they already do that you'd have them do differently — add a condition, relax a rule they over-apply, do less of one thing and more of another;
> - words people who do this use that a beginner wouldn't know, and what they mean;
> - how people who do this treat each other, and what makes someone good to do it with;
> - 3–5 that are about {aspect} itself, done differently.
>
> Then say which three you'd say first, and for any that only makes sense after another, say which.

Format block (JSON): `phases: [...]`, `moves: [{id, when, try, why, kind, who, phase, op, targets?, after?}]`, `first: [id, id, id]`, with the field definitions from §1, §4 and §5, the solo-activity note from §1, and **at most two worked examples** from activities that have no ground-truth file and never will (§10, rule 2): one solo and one group, both far from sport, two or three lines each. The examples show the shape (a `when`, a `try` someone would say out loud, a `why` in the practice's own words) and nothing else.

Validation in code, `move_problems()`: 20–30 moves; every move has non-empty `when`, `try`, `why`; tags from the allowed sets; `targets` present iff `op` ∈ {condition, loosen, pair} or the move is about the aspect, and it points at an existing id or `aspect`; `first` has three existing ids; `after` ids exist and don't cycle; no `try` is a set-apart drill by the cheap check `is_drill()` (a count followed by "times", "reps", "sets", "minutes of", or "practice" / "drill" / "exercise" as the verb); no `why` promises by `is_promise()` ("will make you", "will improve", "improve your", "get better at", "help you " + the aspect). Re-ask once naming the problems; if still off, keep the list with fewer problems and log a warning. The catch-all ban from v2 applies to `when` and `try`.

The person never sees the raw list.

### 2.2 CLUSTER

- Text embedded per move: `f"clustering: In {activity}: {when}. {try}"` — the `clustering: ` prefix as in v3. Center (subtract the mean vector) as in v3.
- Agglomerative, average linkage, cosine on the centered vectors; numpy only, no new dependency. `k = clamp(round(n / 2.5), 8, 12)`. A cluster may be a single move.
- A cluster's vector is its centroid. The aspect is embedded with the same prefix (`clustering: In {activity}: {aspect}`), and the cluster nearest it is the starting focus. Because PROMPT MOVES asks for 3–5 moves about the aspect, that cluster exists.
- **Removed from v3:** `level`, the spread rule, the concreteness projection, the mixing penalty, `adjacent_same_band()` and their tests. There is no band to mix: every card is a move. The greedy + 2-opt cycle code is unchanged and runs on centroids.
- Mock: the bag-of-words embedding goes through the same clustering so the code is exercised in tests.
- When the backend can't embed (the `claude` backend): PROMPT NAME does the grouping too (§2.3), and the order is the model's, as `order_model` was in v3.

### 2.3 PROMPT NAME (PROMPT 3's slot)

Input: the clusters as lists of moves, plus the activity and aspect. Output per cluster: `name` (2–4 words; the practice's own term where there is one; for the cluster nearest the aspect, the person's own word for the aspect), `inside` (one sentence: what you attend to when these moves are in play — kept for the caption and the "More on this" fold), and `find` (v3's "people who've done this for years often say…" line, now per cluster rather than per card). When embeddings are off, this prompt also receives the flat move list and returns the grouping and an order.

Within a cluster, moves are ordered by `rank`, then so that a move comes after its `after`.

### 2.4 What's on a card

A card is a cluster showing **one move**: the highest-ranked move in that cluster whose `state` is `unchecked`, or the modifying move swapped in by the check (§3). "Look closer" (v3's `deepen`) shows the next move in the same cluster, with its own check; it generates only when the cluster is exhausted (one call, the §1 schema, `op` ∈ {extend, substitute, name}, told what the cluster already has).

---

## 3. The check, and the two branches

Every card asks, before anything else: **"Have you thought of this before?"** — a segmented control with three answers.

- **Haven't** → `state: new`. The card stays as it is: *When… · Try… · Why…*, and the reflection box after the activity.
- **Have, but don't really do it** → `state: known`. Same card, no extra text. (This is the aspirant's state: has the reason, doesn't yet live it. The tag is for the data and the close prompt, not for the page.)
- **Do it** → `state: done`. Two things happen:
  1. A box appears *now*, not after: **"What's it been like, doing this?"** — Travis's wording: if they have thought about it, what were their reflections on engaging in that specific part of the activity. Saved as `reflection_prior` on the check.
  2. One call, `PROMPT MODIFY`, returns a **modifying move** for it — exactly one of `condition`, `loosen`, `pair`, with `targets` set to the done move — which becomes the card's move for this moment. The done move stays in the cluster with a ✓ in its list.

Checks are stored per move in `j["checks"]` (state, timestamp, `reflection_prior`) and passed to the close prompt. The check is one tap, and it is the only thing on a card that must be answered before the reflection box opens.

**The reflection box after the activity** (v3's, unchanged in placement) gains one yes/no above the free text, worded by `kind`:

| kind | question |
|---|---|
| `do` | Did a moment come up where you could try this? |
| `notice` | Did you see it? |
| `say` | Did you say it — and did anyone respond? |
| `be` | Was there a stretch where you were doing it this way? |

Stored as `transfer` per card per moment. This is the number the diary is about: whether the activity gave the person a chance to use what was on the card. Close reads it (§7); the eval reports it from real journals (§9).

Three reflections recommended, two allowed after a confirmation, fewer never — unchanged. A `transfer: no` with an empty box still counts as a reflection: "nothing came up" is information.

---

## 4. Operations (hidden tags on a move)

Read off the ground truth, stated with no activity in them. Each is a shape the model is asked for; the page never shows them.

| op | what it does | who may produce it | consent |
|---|---|---|---|
| `extend` | a move in a part of the activity the person isn't looking at | PROMPT MOVES, look-closer, chat `add` | no |
| `condition` | attach a *when* to something they already do | PROMPT MODIFY (`targets` a done move); PROMPT MOVES (`targets: aspect` only) | no |
| `loosen` | relax a rule they over-apply ("you don't have to… unless…") | same as `condition` | no |
| `substitute` | less of this, more of that, where they'd normally do the first | PROMPT MOVES, look-closer, chat | no, at the move level |
| `pair` | the partner move to one they already do (the two halves of a thing two people do together) | PROMPT MODIFY only (`targets` a done move) | no |
| `name` | the practice's word for something, and what it means | PROMPT MOVES, look-closer | no |
| `reframe` | the goal itself, for now | the open pipeline in moment 1; the close call | **yes — a queued change** (§6) |
| defer | "comes after" | the `after` field on a move; a kept `reframe` marks the old goal's cluster | with the reframe |

Rules in code, `op_problems()`: `condition`, `loosen` and `pair` must have `targets`; a target must be a move with `state: done`, or the reserved id `aspect` (the person does the thing they came in wanting to get better at, so the aspect counts as done). Any other move with `targets` is rejected, except that a `substitute` may also target `aspect` — that is what makes a moment-1 reframe proposable (§6). The model is never asked to choose among all of these: PROMPT MOVES is given `extend / substitute / name`, plus `condition / loosen` with `targets: aspect` for the moves about the goal; PROMPT MODIFY is given exactly `condition / loosen / pair`. Keeping each choice small is what keeps this feasible on a local model.

**PROMPT MODIFY.** Input: the done move, the person's `reflection_prior`, the activity and aspect, and the cluster's other moves (so it doesn't repeat one). Output: one move in the §1 schema with `op` ∈ {condition, loosen, pair} and `targets` set. Mock: a `condition` built from the target's `when`.

**The v2/v3 invitation kinds** map on and are retired as a field: *inversion* → a `substitute` scoped to one session ("for one game, …" — Nguyen's striving play; keep the comment); *constraint* → `condition`; *attention* → `kind: notice`; *stance* → `kind: be`. `INVITATION_KINDS_TEXT`, `suggested_kind()` and `KIND_WORDS` go. `plain()` stays and now strips the op and kind words (§8). The comment block on where each idea comes from is updated rather than deleted.

For the write-up, the theory hooks: `loosen` is anti-propositionalism in miniature (the beginner holds a rule; the experienced player holds a disposition with exceptions); `name` is MacIntyre's point that a practice has a vocabulary and speaking it is partial membership; defer is the aspirant accepting an order she doesn't yet understand.

---

## 5. Dimensions (hidden tags on a move)

- **`kind`**: `do` / `notice` / `say` / `be`. Picks the transfer question (§3). `say` is new, and it's a whole category in the ground truth (call-outs, the practice's words). `be` covers mentality and etiquette — how people treat each other, what makes someone good to do this with — which the ground truth has and v3 could only reach as a vague value.
- **`who`**: `solo` / `one other` / `the group` / `the other side`. Never shown. Stored because it's the dimension that separated what transferred in the 10/15 game from what didn't: nearly everything that worked was `one other` or `the group`; the technique that failed was `solo`. The eval reports the split.
- **`phase`**: free text, one of the 3–6 the model listed for this activity. Never shown in v4. Stored for the eval (coverage by phase) and as a secondary grouping if the embedding order ever looks wrong.

---

## 6. `reframe`: a queued change on the goal

The diary's third class ("it's not shooting, it's layups") had no mechanism in v3 — `star`, `add`, `rename`, `focus` all act on vertices, none on the goal. `reframe` is a fifth queued-change type.

- **Shape:** `{type: reframe, to: "<new aspect>", reason: "<one line>"}`.
- **Wording on the card** — the model writes it, the code checks it: a suggestion, not a correction. *"Want to make {to} the thing you're working on for now? {aspect} stays on the polygon."* `reframe_problems()` rejects "not", "instead of", "wrong", "actually", "really" in the text; the register is "try this for now."
- **When it's proposed:** (a) at the end of the open pipeline in moment 1, if one of the `first` three is a `substitute` with `targets: aspect` — the reframe is queued at once and shown as a queued-change card under the cards (the chat is empty in moment 1); (b) at close, when the close call judges that the reflections have drifted from the aspect — it returns an optional `reframe` field. Never more than one pending at a time. A denied reframe is logged and not re-proposed for three moments.
- **On keep:** `aspect` changes at once (like a kept `focus`: the goal is the person's to set). The focus moves to the cluster nearest the new aspect; the moment's cards stay, as with any focus move. The cluster nearest the old aspect gets `later: true`, and the page shows *"comes after"* on it in the menu bar — defer at the polygon level. The title line shows the new aspect with a small "for now" mark. `j["aspect_history"]` records both. Nothing else moves until close.
- **On deny:** nothing changes; logged.

The "and, not instead of" rule holds by construction: the old goal is never removed, and the text never says "not."

---

## 7. Chat, close, and the rest (deltas only)

- **Chat** is told the activity, the aspect, the clusters with their current moves, the checks, and what's queued and denied, as before. A `<polygon_update>` `add` now carries a move (`when`, `try`, `why`, `kind`, `who`, `op`) rather than a value name; `queue_from_update()` validates it against the §1 schema and the move rule. At close, a kept `add` joins the nearest cluster when its centered cosine to the centroid is above `JOIN_THRESHOLD` (default 0.5; tune on real runs), otherwise it becomes a new vertex, replacing the least-explored far-side vertex when there are already 12. `star`, `rename` and `focus` act on clusters as they did on values. `reframe` as in §6. The pushback on "I'll enjoy it once I'm good" and the far-side question stay.
- **Close** reads the three reflections, the `transfer` flags, the checks and the kept queue, and returns: stars, the next focus (unless the person moved), up to two vertex changes, an optional `reframe`, and the "what changed" words. The reason lines point at transfer where it applies ("Focus moved to *{cluster}*: it's where a moment came up, and you wrote…"). A card whose move got `transfer: no` in two consecutive moments is advanced to the cluster's next move at close — the situation isn't coming up, so try a different door into the same cluster — and that counts as a card change, not a vertex change. At most two vertex changes per moment, unchanged.
- **Reorder** after vertex changes: re-run the cycle on centroids.
- **Unchanged:** the journal on disk as the only state, moments, the reflection gating, the menu bar, the two-slot limit, keep/deny, the person's focus move winning over the model's.

---

## 8. The page (deltas only)

1. **Title line:** *{activity} · {aspect}*, with "for now" after a kept reframe; the old aspect's cluster is marked "comes after" in the menu bar.
2. **Polygon image:** unchanged drawing; vertices are cluster names. ✓ on a vertex whose current move is `done`; ring and ★ as before.
3. **Cards** (focus, then the two beside it): **When** · **Try** · **Why** on three short lines in that order; then the check; then, for `done`, the "what's it been like" box; then, after the activity, the transfer question and the reflection box. "Look closer" under the focus card shows the cluster's next move. The "More on this" fold holds the cluster's `inside` and `find` lines.
4. **Further around:** folded, two cards, When/Try/Why only, no check, no boxes; a move with `after` shows *"comes after: …"* with the other move's `try` line shortened.
5. Everything else as v3.

The page never shows `kind`, `who`, `phase`, `op`, `targets`, `rank`, `state`, or the word "move" as a label. `plain()` strips tag words used as labels from `when` / `try` / `why`: `extend, condition, loosen, substitute, pair, reframe, defer, notice, stance, invitation, inversion, constraint, attention`, in the `Kind: notice` / `[condition]` / `(loosen)` forms that `plain()` handled in v3. A sentence that uses "notice" as a verb is left alone.

---

## 9. Evaluation: `evals/`, outside the app

The app never imports from or opens anything under `evals/`. The eval runs the app's own pipeline and scores what comes out.

**Ground truth.** `evals/ground_truth/<activity>.md`: one file per activity, built from a short interview with someone experienced; `evals/interview.md` is the activity-neutral script. Frontmatter: `activity`, `aspect` (the beginner goal the list was collected against), `answer` (the exact opening answer the eval types in), `source`, `collected`, and optionally `reframe` (what the practitioner would have the beginner work on first, if it differs from the aspect). Body: a table, one item per row as collected, with an id and tags (`op`, `kind`, `who`, `phase`) added by the researcher, and marks: `first` (the practitioner would say it first), `played` (it showed up in the beginner's own play), `pivotal` (the one thing they'd never have thought of). `basketball.md` is the first file: the 10/15 list plus the diary's transfer set.

**`evals/run_coverage.py`** — Claude Code builds it; numpy and the app's own backends only, imported from `value_search.py`:

```
python evals/run_coverage.py --activity basketball --runs 3 --backend local
python evals/run_coverage.py --activity basketball --journal journals/basketball   # score an existing journal instead of re-running
python evals/run_coverage.py --activity basketball --backend mock                  # exercises the script with no model
```

Per run: `open_journal()` with the file's `answer`; collect the moves (with `--journal`, every move the journal has ever shown). Then:

1. **Coverage.** For each ground-truth item, one judge call on the hidden model: *"Does any of these moves say the same thing as this item? Answer the id, or none."* Also the max centered cosine between the item and the moves, as a second column. Coverage = items matched / items; reported overall, by `op`, by `kind`, by `who`, by `phase`, and for the `first`, `played` and `pivotal` subsets.
2. **Situated rate.** Each generated move classified by the judge: *inside the activity as it's done* vs. *a practice set apart from it*. Reported as a fraction. This is the v3-vs-v4 number: pointing `--journal` at a v3 journal (its invitations read as `try` with an empty `when`) should score low.
3. **First-ring hit rate.** How many of the three moment-1 cards match a ground-truth item at all, and how many match a `first` / `played` / `pivotal` item.
4. **Reframe check.** Whether moment 1 proposed a reframe, and to what, against the file's `reframe` line when it has one.
5. **Rule checks.** Counts of `is_drill()`, `is_promise()` and `plain()` strips per run, so prompt drift shows up as a number.

Output: `evals/results/<activity>-<timestamp>.md` with the per-item table (item · best match · judge · cosine · hand check, blank) and the summary numbers, plus the raw JSON beside it. The hand-check column is for the researcher to fill by reading; the reported number is the judge's, with the hand-checked number alongside once it exists. With `--backend mock` the judge is a string-overlap stub, so the script runs in CI.

**Transfer rate** is not something the eval can compute: it comes from real journals, as `transfer` flags per card per moment. `--journal` reports it when it scores a journal.

**The generalization test** is the same script on ground-truth files for two more activities, one solo and one group, unrelated to sport, collected with the same interview. Coverage holding across them is the claim. Basketball alone would only show the prompt was tuned to basketball.

---

## 10. Activity-neutral, by rule

Basketball is the first eval activity because it's the one with a ground truth. It must not become the design target. Rules, checked in review and by a test:

1. **No activity-specific content in the app.** No sport, instrument, craft or game is named in any prompt, format block, constant or code path, except in the worked examples allowed by rule 2. `test_no_activity_leak` reads the `activity` of every file under `evals/ground_truth/` and fails if any appears in `value_search.py` or `app.py` outside a comment. No branch on the activity, ever ("if basketball, …").
2. **Worked examples in format blocks** come from activities that have no ground-truth file and never will, kept far from sport: one solo, one group — playing a piece on an instrument; singing in a choir. Their names live in an `EXAMPLE_ACTIVITIES` constant, and the same test fails if one of them ever gets a ground-truth file. At most two examples, two or three lines each.
3. **`evals/` is read-only to the app.** Nothing in `value_search.py` or `app.py` imports from or opens files under `evals/`. The eval imports the app, never the reverse.
4. **What the ground truth taught the design is its shape, not its content**, and the shape is what PROMPT MOVES asks for in general terms: situated (when / try / why); modifies what the beginner already does (condition, loosen, substitute); has a vocabulary (name); has an order (first three, after); includes how people treat each other (be, say); and includes 3–5 moves about the aspect itself done differently. Each of these is a line in the prompt that names no activity.
5. **The eval, not the prompt, is where the content lives.** If basketball coverage is low, the fix is a more general line in the prompt (a shape that's missing) or a better interview — never a basketball example. If a line only helps basketball, it comes out.

---

## 11. Logging and data

`journal.json` gains: `phases`; `moves` (the full list with tags and `state`); `clusters` (name, inside, find, move ids, centroid order, `later`); `checks` (move id → state, timestamp, `reflection_prior`); per-moment `transfer` flags; `aspect_history`; `reframes` (proposed / kept / denied, with the text shown); and the PROMPT MOVES / NAME / MODIFY prompts and raw replies. `journal.md` shows cards as When/Try/Why with the check state and the transfer answer. `notes.md` and `polygon.png` unchanged.

Fine-tuning data (roadmap, unchanged in aim): each card now pairs a move with a check state, a transfer flag and a reflection — a tighter example than v3's invitation plus reflection.

---

## 12. Mock data

Mock moves built from the prompt's two words: 22 moves with `when` / `try` / `why` templated on `activity` and `aspect`, tags spread across every `kind`, `who` and `op`, three about the aspect (one `condition`, one `loosen`, one `substitute`, all `targets: aspect`), three `first` (the substitute among them when the answer contains "get better at", so the reframe path is exercised), one `after`. Mock phases: four generic ones. Mock NAME: each cluster named by the most common content word in its `try` lines. Mock MODIFY: a `condition` on the target built from its `when`. Mock close: as v3, plus the `transfer: no` twice → advance rule. Mock judge for the eval: string overlap.

---

## 13. How to check it worked

- [ ] PROMPT MOVES returns 20–30 moves, each with `when` / `try` / `why`, tags from the allowed sets, three `first`, 3–5 with `targets: aspect`; `move_problems()` re-asks once
- [ ] `is_drill()` catches "do 50 reps of this" and "practise the change 20 times"; `is_promise()` catches "this will improve your {aspect}"; neither fires on a situated move whose `why` says what happens (test strings name no activity, same as the app)
- [ ] Clustering yields 8–12 vertices; the starting focus is the cluster nearest the aspect; the mock goes through the same code
- [ ] `level`, the spread, the concreteness projection, the mixing penalty and their tests are gone; the cycle code is unchanged and still passes its ring and 2-opt tests on centroids
- [ ] A card shows When / Try / Why and the three-answer check; the reflection box opens only after the check
- [ ] "Do it" shows the what's-it-been-like box now and swaps in a modifying move with `targets` set; `condition` / `loosen` / `pair` with a target that isn't done (or `aspect`) is rejected
- [ ] The transfer question's wording follows `kind`; the flag is saved per card per moment and appears in the close prompt
- [ ] A moment-1 `first` substitute on the aspect queues a reframe worded without "not" / "instead of"; keep changes the aspect at once, moves the focus, and marks the old aspect's cluster "comes after"; deny logs and doesn't re-propose for three moments
- [ ] A chat `add` carries a move; at close it joins the nearest cluster or becomes a vertex
- [ ] `transfer: no` twice running → the card advances to the cluster's next move at close, not counted as a vertex change
- [ ] The page shows none of: kind, who, phase, op, targets, rank, state, or the tag words as labels; `plain()` strips them
- [ ] `test_no_activity_leak` passes; nothing in the app reads `evals/`
- [ ] `python evals/run_coverage.py --activity basketball --backend mock` runs end to end and writes a results file; with `--backend local` it reports coverage, situated rate, first-ring hits and the reframe check against `evals/ground_truth/basketball.md`
- [ ] Everything in v3's checklist that wasn't removed above still passes: journal on disk, reflection gating, keep/deny, the two-slot limit, the person's focus move wins

## Things to keep stable (amendments to v3's list)

- The move rule (§1) replaces the invitation rule. If cards start reading like drills, carrying promises, or showing tags, the prompt is drifting; `is_drill()`, `is_promise()` and `plain()` are the tripwires and the eval's rule-check counts are where it shows.
- "And, not instead of" now lives at the goal level: a reframe says "for now" and never removes the old goal. "Instead" is fine inside a `substitute`.
- `condition`, `loosen` and `pair` only ever modify something the person said they do (or the aspect). Never generate them cold.
- Rules live in code, not in the model: which ops each prompt may use, what `targets` may point at, the join threshold, the advance-on-two-misses rule, the reframe cooldown.
- The app knows no activity. §10 is a rule, with a test.

## Open points

- `k` for clustering is a formula; the right number of vertices may vary by activity. Watch real runs; a `--vertices` flag is cheap.
- `JOIN_THRESHOLD` for a chat `add` is a guess until there are real embeddings to look at.
- Whether the check must be answered before the reflection box opens, or whether skipping it should still allow a reflection. Current choice: required; it's one tap.
- The reframe cadence (moment 1, then at close on drift, three-moment cooldown after a deny) is a first guess.
- The eval's judge is the same local model family as the app, so it can agree with itself. The hand-check column is the control until there's a second rater.
- Ground truth for two more activities doesn't exist yet. Until it does the generalization claim is untested, and §10 is the only guard.
- v3's open points carry over: rollover announcement at keep time, minimum reflection length, far-side cadence.
