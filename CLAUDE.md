# Dialectical Activity Search (v5: v4 + who the person is)

A small prototype. Someone names an activity they're getting into and one thing they want to get better at. They get a **journal** for that activity:

1. **A value polygon:** a picture of the other things the activity offers. Its vertices are clusters of **moves**, each move one thing an experienced practitioner would tell a beginner to try inside the activity as it's actually done: the situation it comes up in (*when*), the thing to try (*try*), and the reason people who do this give (*why*). The clusters are named after the fact, and arranged so that neighbours are alike in what they ask of the person.
2. **Moments.** A moment opens with three cards: their focus and the two values beside it, each showing one move. Each card first asks *"Have you thought about this before?"* (Yes, I have, and I actively engage in this part of the activity / Yes, I have, but I don't engage in it actively / No, I haven't thought about it at all). They go and do the activity. When they come back they say whether a moment came up to try it, write a reflection on each card, and close the moment. Only then does the polygon change, and the page says what changed and why. Moments take days or weeks; the journal lives on disk, so nothing is lost between visits.
3. **Chat** that facilitates, stays inside the activity, and, when something relevant to the polygon comes up, *queues* a change for the person to keep or deny. A **reframe** of the goal itself ("want to make X the thing you're working on for now?") is one such queued change.

This is still a sketch, built to test whether the idea works. The rest of this file explains why it exists, how it works, which design choices matter, and what to build next. It's written so that someone (or Claude Code) can pick up the project without any other context. `READING.md` has the sources behind the design, with citations and an honest account of how solid each part is. `dialectical_search_spec_v4.md` is the spec v4 was built from; v3's spec, CLAUDE.md and journals live in `../v3-dialectical-search/`.

**v5 is v4 with one change** (10/24): the app finds out who it's talking to before it writes the moves, the way an experienced friend does. Everything else is v4: the polygon, clusters, moments, the check, transfer, reflections, reframe, chat, the eval. The long design notes below are v4's and still hold; this section lists what v5 changed. v4 itself is untouched in `../v4-dialectical-search/`.

### What changed in v5, and why

Travis compared v4 with two chats about basketball (ChatGPT's and Claude's, in `../prompting_v5/`). His friend's advice and ChatGPT's reply both started from what he already did and how new he was. v4 couldn't: PROMPT MOVES said *"The only thing we know they already do is {aspect}"*, and moment 1's focus was the value nearest the goal, so the first cards orbited the thing he came in wanting. (A from-scratch rewrite tried first that night threw away the polygon and the reflection loop and was worse; it was discarded. The lesson is in the history of v2→v3→v4: change one or two things.)

1. **PROMPT PERSON** (`read_person()`, after EXTRACT, hidden model). It reads the opening answer for a modest guess at the level, the things the person already does or knows (in their words), and how, where and with whom they do it. If and only if the answer is too thin, it asks **one or two short questions** (`MAX_PERSON_QUESTIONS` = 2, each at most `PERSON_QUESTION_WORDS` = 18 words; long ones are dropped in code; never about technique). Their answers, or blanks, go into a second read that never asks again. A failed read opens the journal anyway, as v4 would. Stored in `j["person"]` (level, evidence, context, questions + answers, prompt, raw).
2. **What they already do becomes done moves** (`person_moves()`: ids `p1`, `p2`, …, `state: done`, `from: person`). They are never clustered and never on a card (`polygon_moves()` vs `known_moves()`), but v4's targets rule already allowed a condition / loosen / pair on a done move, so these are now valid targets in PROMPT MOVES, the re-ask and the repair path (`op_problems(..., known=)`). `ASPECT_TARGETS` is 3–6 moves that modify something they already do (v4: 3–5 about the aspect).
3. **PROMPT MOVES gets the person** (`person_text()`): the level guess, the p-ids, the setting, and their answers to the short questions, in place of "the only thing we know is {aspect}". Its "say first" instruction now carries the friend's criteria: a part of the activity where they'd have nothing to do or nothing to look at, that comes up often, makes sense from one short explanation, and can be done the first time the situation comes up, built on something they already do; too-far things give way to the simpler step toward them; and **not** about the aspect itself or about getting what they want the aspect for ("a quicker route to their goal keeps them looking at the activity the way they already do"). That last line was added after a run on Travis's own answer put "get open so they'll pass to you" first.
4. **The first focus is the biggest gap, not the goal** (`first_focus()`): the cluster holding the first `first` move that isn't about the aspect. The aspect's cluster is still found, named with the person's word and protected exactly as in v4 (`aspect_cluster`); it's just no longer where moment 1 opens. The moment-1 line says so.
5. **Every later call knows the person** (`person_note()`): MODIFY, MORE, CHAT and CLOSE get a sentence with the level, what they already do (the p-moves plus any card they've answered "actively engage" on) and the setting. CLOSE may return `level` when a reflection shows it moved (`j["level_history"]`).
6. **Small things.** The check reads in Travis's wording (`CHECK_QUESTION`, `CHECK_LABELS`: "Yes, I have, and I actively engage in this part of the activity." / "Yes, I have, but I don't engage in it actively." / "No, I haven't thought about it at all."); v4's short labels still work as aliases. It's a radio now (long labels), with a caption saying the box for what happened opens after it. A card's **Try** may be 2–3 short steps (`try_lines()` renders them numbered) and **Why** explains what's going on in the activity in a line or two, closer to the ChatGPT reply Travis liked.

On Travis's exact answer from 10/24 ("I am really bad when playing games… can't make any shots into the goal… so people will pass to me"), with claude-sonnet-5-5: two short questions (how long and how often; where and with whom); a polygon of Spacing, Cutting, Ball and Man, Calling Screens, Boxing Out, 50-50 Balls, Good Teammate, Checking It Up, Next Game Up, Reading Regulars, Good Looks, and Making Shots (his goal, protected); the first three said were spacing, seeing ball and man on defense, and going after loose balls. It has not yet been run on qwen3:8b.

### What changed on 10/25: one hidden value per moment (`per_value`, the default for new journals)

Travis, after running the 10/24 build: the suggestions were still too general ("spacing", "ball movement", "getting open"). He wanted the specificity of the ChatGPT reply: *set a screen and how to do it*, *box someone out*. His spec: keep the polygon, but as the app's own map, not the person's; frame its vertices as values (his basketball list, now in `evals/ground_truth/basketball.md`: spacing, getting open, court vision, talking, being a good teammate, defense, hustle, rebounding, making shots, ball movement); put three specifics under each; make each moment about one value; show the person only the specifics, written up the way ChatGPT did.

1. **PROMPT MOVES VALUES** (`PROMPT_MOVES_VALUES` + `_FORMAT`; the same person block and "say first" criteria as v5's PROMPT MOVES). The model writes 8–12 values and, under each, 3–4 specific things to try, each with a `title` (the action's name in the activity, if it has one). The new line that does the work: *a general principle ("stay aware", "move more", "communicate") is a value, not a thing to try; under it, name the specific actions that make it happen.* `_clean_moves()` flattens `values` into moves carrying `value`; `values_problems()` (8–12 values, ≥3 each, titles) joins the re-ask. If a model ignores the shape, v4's clustering takes over.
2. **The groups are the model's own.** `open_journal()` hands them to PROMPT NAME (Travis's PROMPT 3) with their names kept, for `inside`, `find`, the message and an order; the order is the cycle over centroids when the backend can embed. The aspect's value is found and protected as before; moment 1 opens on `first_focus()` as in v5.
3. **A moment is one value** (`m["value"]`, hidden). Its cards are slots `"1"`, `"2"`, `"3"` (`moment_cards()`), each a specific from that value (`pick_value_moves()`: unchecked, never shown before, in rank order). `top_up_value()` asks PROMPT MORE for more when a value runs short. No fold, no look closer, no advance rule (each moment is a new set anyway).
4. **PROMPT EXPAND** (`expand_cards()`, one call per moment, and for a card swapped in by "actively engage") writes each card up like the ChatGPT reply: title, builds on (from what they said or wrote last time), the situation, 2–5 steps, why it works, what to experiment with, one thing to watch. `clean_detail()` drops a write-up that reads like a drill, promises improvement, tells them what to feel or value (`tells_value()`), or shows a tag, and re-asks once; a card that never comes back clean keeps its when / try / why.
5. **The close picks the next value** (the model, from what they did and wrote: a value they already do or found easy matters less; one untouched, frequent and within reach matters more; staying is allowed when their reflections show there's more there). `changed` and `note` may not name a value.
6. **The values never reach the page.** No polygon, no focus bar, no value names on cards, in `changed` or `note`, in chat (stars, renames and focus moves aren't queued in this mode; only a thing to try is), or in the reframe card (`REFRAME_TEXT_HIDDEN`). The sidebar has a researcher-only expander with the polygon and this moment's value.
7. **Tests.** `vs.PER_VALUE = False` at the top of `test_value_search.py` keeps v4's 93 lifecycle tests on the v4 moment (still what v4 journals and `per_value=False` use); nine new tests cover the per-value mode, and the page test drives it. 108 in all.

On Travis's 10/24 answer with claude-sonnet-5-5 (10/25): values Spacing the floor (stay out of the paint, fill the spot, back cut, watch their eyes), Guarding your man (find your man, ball-you-basket, closeout, don't bite the fake), Owning the rebound (box out, call "shot!", chin the ball), Using screens (set a screen, roll to the basket, use the screen), Talking on the court, Being good to play with, Playing by pickup rules, Keeping the ball safe, Reading the game, and his shooting goal. Moment 1 opened on guarding your man: call out who you're guarding, stand between the ball and your man, close out and then slow down.

### What changed later on 10/25: a specific is an action in a moment, and a card is a staged scene

Travis on the first per-value run ("box out", "set a screen", "back cut"): these are names for tips aggregated from many players, not what a player would tell you. He wants "how to set a screen in a very specific situation", written like the ChatGPT reply, so the person can try it in that exact case and then generalise.

1. **PROMPT MOVES VALUES**: each specific is *one concrete action in one concrete situation that comes up again and again*, not the name of a technique; its `title` names the action and its moment ("Do X when Y"); its `when` says where they are, where the others are and what just happened. `values_problems()` flags a `when` under `WHEN_MIN_WORDS` (8) as "a category, not a moment".
2. **PROMPT EXPAND** writes the ChatGPT reply's shape: `scene` ("Imagine you're …" in the way they actually play, then who is where, with first names for the others), `normally` ("Normally, you might …"), 3–5 `steps` that refer to the scene, `enough` ("You don't need to … for this to be useful": trying it is what counts), `why` (what the others do and what changes), `key` (the one difference from what they'd normally do, shown in bold), `experiment` (2–3 other moments to try it in, "Try it when …", plus what to watch for across them: the generalising step), `watch`. `clean_detail()` re-asks when the scene, `normally`, three steps or two other moments are missing.
3. **The first value isn't a route to the goal.** On Travis's answer the model kept opening on "Being easy to pass to", which is what he wants shots *for* ("so people will pass to me"). Each value now carries a `toward_goal` tag from the model; `first_focus()` skips the aspect's value and any value tagged toward the goal, and the close's next-value rule says the same in words.

On Travis's answer (claude-sonnet-5-5): values included Guarding your man (call your man as the possession switches; sit about an arm's length off when he catches it; point at the ball and your man when a pass is away), Owning the boards (box out as soon as a shot goes up; follow your own shot; yell "mine" before a loose ball), Spacing the floor (stay about ten feet from the ball handler; stand beside your stuck teammate's defender; cut right after you pass), Talking, Getting back, Sharing the ball, Running a clean game, Being good to play with, and his goal (which took the getting-open moves). Moment 1 opened on guarding your man, each card a scene ("Imagine you're in a half court 3v3 pickup game with a mix of friends and strangers …").

### And then: the names for things (10/25)

Travis: the cards said "do this" and "use that"; knowing what a thing is *called* (a screen, a cut, a closeout) is valuable in itself, so you can explain what you're doing and talk to teammates about it. So each specific now carries a `term` (PROMPT MOVES VALUES: the word a regular or a coach would use), and PROMPT EXPAND writes a `term` block per card: `name`, `also` (other names), `means` (one plain sentence) and `say` (what people call out about it). The title and steps use the term once it's named, and other words of the activity are explained in a few words the first time. The card opens with **What it's called** and **What you'd call out**; `clean_detail()` re-asks when a move had a term and the card doesn't name it or define it. The page has a "Words so far" expander (`words_so_far()`): every term a card has named, so the vocabulary accumulates across moments. On Travis's answer: *goal-side* ("Stay goal-side!"), *closeout* ("Shooter!"), box out, backdoor cut, screen and roll, switch, "make it, take it".

### Checked across activities (10/25)

Travis: make sure the specificity isn't only good for basketball. Three things came out of checking:

1. **Basketball had leaked into the prompts.** The per-value prompts carried basketball examples ("set a screen", "box out", a teammate stuck dribbling). They now use the choir worked example, and the scene instructions cover activities done alone ("what's in front of them and where they are in it"; first names only "if other people are involved"; the why can be about "the material, the body or the instrument"). `test_no_activity_leak` only checked the activity's *name*; `test_no_ground_truth_vocabulary_in_the_app` now checks its vocabulary (screen, rebound, dribble, defender, teammate, court, …) in the code outside comments, and would have caught this.
2. **The payoff check was tuned on a team sport.** `tells_value()` flagged "you feel a bit dizzy" in a running scene, which is a sensation, not a value. It now flags only a promised payoff (a modal + enjoy/appreciate/love…, or a modal + feel + an evaluative word like proud or connected) and the fixed phrases ("sense of belonging", "satisfying"). The label check in `clean_detail()` used `TAG_WORDS` and flagged "pay attention"; it now uses `has_label()` (a tag used as a label at the start of a line), like v4's moves.
3. **Real runs** (claude-sonnet-5-5, in `evals/sample_runs/`): running (warm-up, negative split, talk test, cadence, fartlek, parkrun, "on your left"), watercolor (value sketch, sheen, bead, wet-in-wet, lifting, negative painting, lost and found edges), online chess (castling, tempo, fork, pin, luft, tilt, time scramble), and basketball. Each asked two short questions, put its goal-serving values aside, and opened moment 1 on a gap (starting and finishing well; tonal value; sound opening habits). The scenes were concrete in each ("It's move 6. Your knight is on f3 and your bishop is on c4."; "You just stepped out of the car… the path for your first loop is right in front of you.").

### 10/26: one plain name, no invented people, and the first three on the friend's criteria

Travis, on the 10/25 build: too many terms per card (he wants **one**, saying exactly what to do); jargon like "outlet pass" and "loose ball" instead of the big plain things; invented first names for teammates ("that's just weird"); and the goal state stated plainly: on his basketball answer plus "newer, once or twice a week, smaller games", the first moment should be **setting screens, boxing out, making cuts**, reached by general means, never by a basketball rule.

1. **One name per card, inline.** PROMPT EXPAND's term block (name / also / means / say) is gone. A card has `called`: one sentence, only if the action has an everyday name ("This is called a screen: you stand still beside the one guarding your teammate so your teammate can go past"), shown after the steps; no other word of the activity's vocabulary on the card. "Words so far" lists name + that sentence. `clean_detail()` re-asks when a named action's card doesn't say what it's called or what it is.
2. **Roles, not names.** Scenes refer to "the one who has it right now", "the one you're up against", "the person beside you"; "never by an invented name" is in the prompt. (ChatGPT's "Alex" was the model for the earlier version; Travis didn't want it.)
3. **The person read infers what the activity forces and where they wait.** PROMPT PERSON now returns `defaults` (what anyone doing it their way literally has to do: guard someone, deal with the ball when it comes) and `idle` (the one kind of moment, described from where they stand and as broadly as is honest, when nothing is required of them and they stand and wait: "when the ball is with someone else"). Defaults become done moves (`p` ids, `default: true`), so they count as already covered; the idle moment is the gap. This is how "new, focused on shooting and defending" is inferred without being told.
4. **Values carry `for_them`** (gap / already / goal / other) and each thing `for_whom` (self / other). `first_focus()` opens on a gap, never the goal or an already-covered part. Exactly 3 things per value; the prompt asks for the big plain ones a friend tells a beginner in the first weeks, with an everyday name only where a beginner would hear one; the "words people use" bullet is gone.
5. **The first three are their own call** (`PROMPT_FIRST`, `run_prompt_first()`): the friend's criteria, ranked (the idle moment; a new job they do every time it comes up, with a definite action in a moment that announces itself, not getting out of the way; different sides of the moment, and, where they do it with partners or a group, at least one done for someone else; easy to do and explain at their level; never the goal), plus a `why` kept in the journal. `first_problems()` checks mostly-do, nothing from a goal/already value, and the for-someone-else rule (only when `partners_involved()`: a third or more of the things are with one other or the group; an opponent doesn't count, so chess and solo activities are exempt); one re-ask, then `repair_first()`. Moment 1's three cards are these, wherever on the polygon they were filed; its hidden value is the idle moment itself. Later moments are one value's three, as before.
6. **The goal state is an eval** (`evals/run_goal_state.py`, block in `evals/ground_truth/basketball.md`). 4 runs on claude-sonnet-5-5: 7/12 of screen / box out / cut on moment 1's cards (screen 3, box out 2, cut 2), every run at least one, 11/12 on the polygon; before the dedicated call it was 2/12. The misses are other legitimate off-ball things (step out of a teammate's way, run back, help on a beaten teammate). Running, watercolor and chess open on their own idle moments (the steady middle of a loop; waiting for a wash to dry; the opponent's turn) with things about the activity itself.

---

## Why this exists

### The problem: activities get flattened into one metric

People starting a hobby usually describe it as one measurable goal: *bench 225*, *stronger fingers for crimps*, *make more shots so people pass to me*. Search engines and chatbots answer that question as asked. You get a training program, some drills, a list of tips. That's useful. But it quietly accepts a **consequentialist** picture of the activity, where the activity is only a way to produce an outcome. C. Thi Nguyen calls the general version of this *value capture*: a simple external measure is clear and easy to act on, so it comes to stand in for the richer thing you cared about.

The bet behind this project is that activities matter mostly because they **expand a person's sense of what's valuable**, not only because of what they produce. A beginner usually can't see those goods yet, and a goal-shaped question won't surface them.

### What v3 got wrong, and what v4 changes

v3 built the polygon from a list of *values* and hung an *invitation* on each: a plain sentence with no completion condition, forbidden from naming an outcome. The 10/15 diary showed the gap wasn't "values vs. concrete". The things that transferred in a real game were *moves*: set a screen, drop off toward the ball, shoot only when someone's under the rim, call "help". A move is done inside the activity as it's actually done; the activity keeps presenting the situation it applies in; and it comes with the reason an experienced person would give, which is what makes it intelligible. The technique that failed (shooting form, practised for an hour beforehand) failed because there was never a moment in the game to use it. v3's invitation rule, written against techniques, accidentally forbade the thing that worked.

v4 makes the move the unit, lets the values be whatever the moves cluster into, and keeps the reflection loop, which the diary says is the part that works. The vague values (teamwork, bodily awareness) are reached through the specific, so they are cluster names found after the fact, not cards.

### The ideas behind it

- **Brewer's dialectical activities.** Talbot Brewer (*The Retrieval of Ethics*, 2009): activities whose value can't be fully grasped at the start; it becomes clearer through engagement. His critique of *propositionalism* ("I want to get better at X" as a desire *that* something come about) is the frame; a `loosen` move is anti-propositionalism in miniature: the beginner holds a rule, the experienced player holds a disposition with exceptions.
- **MacIntyre's internal goods.** Goods internal to a practice can only be recognized by someone who has taken part in it (*After Virtue*, ch. 14). Every cluster name is therefore tentative and the person's own word can replace it; a practice also has a vocabulary, and speaking it is partial membership (the `name` op).
- **Callard's proleptic reasons.** Agnes Callard (*Aspiration*, 2018): aspirants act on provisional reasons they expect to understand later. A move's `why` is exactly that; the reflection box is where the person says what it turned out to be for. "Comes after" (the `after` field, and a deferred goal after a reframe) is the aspirant accepting an order she doesn't yet understand.
- **The move rule, not the invitation rule.** A move is done inside the activity, without pausing it, not in a practice set apart from it. It has no count and no completion condition. It carries the reason an experienced practitioner would give, in the activity's own terms. Its `why` may say *what happens* if you do or don't do it; it may not *promise* what the person will get. It never shows its tags.
- **Moments, the check, transfer, and the person's own word.** The cycle of trying, coming back and reflecting is where Brewer's "engagement" and Callard's "working to see differently" happen. The check tells the data (and the close prompt) whether a card was new, known-but-not-lived, or already done. The transfer flag is the number the diary is about: did the activity give the person a chance to use what was on the card? Self-determination theory (Ryan & Deci) is why the person keeps control of the focus, of every queued change, and of the goal.

### What the tool does about it

- **It starts from the person's actual goal.** Wanting to improve is legitimate. PROMPT MOVES asks for 3–5 moves about the aspect itself, done differently (a condition on it, a rule about it loosened, less of it and more of the thing just before it); the cluster nearest the aspect is the first focus, named with the person's own word.
- **Then it widens the frame, one moment at a time.** The two values beside the focus each show a move; the far side waits. "Look closer" shows the cluster's next move.
- **The name comes after the experience.** Clusters are named from their moves; the person's word can replace the name via chat.
- **The polygon changes slowly and says why.** At most two vertices change per moment. A card whose moment didn't come up twice running advances to the cluster's next move (a card change, not a vertex change). Every change is stated in words on the page.
- **Chat facilitates and queues.** Kept changes apply at close; a kept *focus* or *reframe* applies at once, because where to stand, and what to work on, are always the person's to decide.

---

## What the participant experiences

1. They're asked: *"Tell me about an activity or hobby you are newly exploring and/or are interested in and what you want to get better at in that activity."* (Or they reopen a journal from the sidebar.)
2. They answer in their own words. If the activity or the goal is missing, one short follow-up asks for it.
3. They get the page: the title line (*activity · aspect*), a menu bar of values (their focus marked), the polygon with a caption and an info button, the focus card and the two "next to you" cards (each with **When** / **Try** / **Why**, the three-answer check, and, once answered, the transfer question and the reflection box), "further around" folded, anything queued for them to keep or deny (a moment-1 reframe shows here), the chat, and the moments history folded.
4. They go and do the activity. Days later they come back (the journal is where they left it), answer the checks, say whether moments came up, write reflections, maybe chat, keep or deny whatever got queued, and close the moment. The next moment opens with what changed, in words.

The participant never sees the intermediate prompts, the raw move list, the clusters' move ids, or the tags (`kind`, `who`, `phase`, `op`, `targets`, `rank`, `state`).

---

## How it works

```
participant ── answers the opening question
                    │
   EXTRACT ─────────────► activity, aspect
   PROMPT 1 ────────────► example                          (one sentence, kept as a variable)
   PROMPT MOVES ────────► phases, 20-30 moves, first three (re-asked once if move_problems() finds something)
   CLUSTER ─────────────► 8-12 clusters                    (centered embeddings; agglomerative; or the model when it can't embed)
   PROMPT NAME ─────────► name + inside + find per cluster (PROMPT 3's text, new format block) + the message
   ORDER ───────────────► cycle over cluster centroids      (v3's greedy + 2-opt, unchanged)
                    │
   moment 1 opens ──────► journals/<slug>/journal.json  (+ journal.md, polygon.png); focus = the cluster nearest the aspect
                         (+ a queued reframe, if one of the first three moves is a substitute about the aspect)
                    │
   while the moment is open (days or weeks, across tab closes):
     MOVE FOCUS   menu bar ─────────► focus moves; the moment's cards stay; the model won't override at close
     CHECK        one tap per card ─► new / known: the box opens; done: "What's it been like?" now, then MODIFY swaps
                                      a condition / loosen / pair in as the card's move
     LOOK CLOSER  "look closer" ────► the cluster's next move (generated by MORE only when the cluster is exhausted)
     CHAT         one turn ─────────► reply + optional <polygon_update> → QUEUED (keep / deny; a kept focus or reframe applies now)
     REFLECT      transfer yes/no + three boxes ─► saved as typed
   CLOSE          reflections + transfer + checks + kept queue ─► stars, next focus, ≤2 vertex changes (a kept add joins
                  a cluster or becomes a vertex), advance-on-two-misses, optional reframe, "what changed" in words
   REORDER        if vertices changed (embeddings, or the model when embeddings are off)
                    │
   moment 2 opens ...
```

| Step | Function | Model call |
|---|---|---|
| extract, prompt 1 | `extract()`, `run_prompt_1()` | hidden |
| moves | `run_prompt_moves()` (one re-ask; `repair_moves()` on the keep-anyway path) | final |
| cluster + order | `cluster_by_embeddings()` → `embed_all()`, `agglomerate()`, `centroids()`, `best_cycle()` | embeddings (hidden backend) |
| name | `run_prompt_name()` → `build_clusters()`, `name_aspect_cluster()` | final |
| open the journal | `open_journal()` (all of the above, then `start_moment()`, `propose_moment1_reframe()`) | — |
| move focus | `move_focus()` | none |
| check | `check_move()`; `set_reflection_prior()` → `modify_move()` | final (MODIFY, only for "Do it") |
| look closer | `look_closer()` → `generate_more()` | final (MORE, only when exhausted) |
| reflect | `set_transfer()`, `set_reflection()`, `can_close()` | none |
| chat | `chat_turn()` → `queue_from_update()`; `decide_queued()` | final |
| close | `close_moment()` → `_apply_add()` (`join_or_new()`, `replaceable_vertex()`), `advance_card()`, `name_new_clusters()`, `reorder()`, `start_moment()`, `queue_reframe()` | final (+ embeddings; NAME when a vertex was added) |

Each step is a **separate, stateless call** with no shared chat history. State lives in the **journal dict** (`new_journal()` lists its keys), which `save_journal()` writes to disk after every change and the website reloads on every run. The hidden model (`--hidden-model`) now covers EXTRACT, PROMPT 1 and the embeddings; the moves, names, MODIFY, MORE, chat and close are the person's text and run on the final model.

---

## Design decisions and why

Carried over from v1–v3 (see v3's CLAUDE.md for the long form): two variables for all placeholders; `fill()` instead of f-strings; model-filled slots in square brackets; format blocks separate from Travis's prompt text; the model returns an ordering and the code draws; defensive parsing (`parse_json`, `ask_json` retry, `match_name`, `repair_order`, `tag`); the catch-all ban with `is_vague()`; the greedy + 2-opt cycle; moments; chat that queues and close that applies.

New in v4:

- **The move is the unit.** `_clean_move()` normalises what the model returns; `move_item_problems()`, `op_problems()` and `move_problems()` say what's wrong in words the one re-ask can quote; `repeated_moves()` (on `move_key()`, the `try` ignoring case, spacing and end punctuation) names a move that repeats an earlier one, and `repair_moves()` keeps the first copy and points `first` / `after` / `targets` at it, because a small model fills a 20-move list by repeating one. `is_drill()` (a count before times / reps / sets / minutes of; practise / drill / exercise as the verb) and `is_promise()` ("will make you", "will improve", "improve your", "get better at", "help you … {aspect}") are the tripwires. `plain()` strips a tag word used as a label at the start of a text (`Kind: notice`, `[condition]`, `(loosen)`, `constraint: …`) and leaves verbs alone.
- **Which ops each prompt may use is code.** `MOVES_OPS` (extend / substitute / name, plus condition / loosen about the aspect only), `MODIFY_OPS` (condition / loosen / pair), `MORE_OPS` (extend / substitute / name), `CHAT_OPS` (extend / substitute). A target must be the reserved id `aspect` or a move the person said they do (`state: done`); a substitute may target `aspect`, which is what makes a moment-1 reframe proposable. Stray targets are named in the re-ask and stripped on the keep-anyway path.
- **Clustering on centered embeddings, numpy only.** `embed_all()` embeds every move (prefix `clustering: In {activity}: {when}. {try}`) plus any query text in **one** call and centers on the moves' mean; `agglomerate()` is average-linkage on cosine; `k = clamp(round(n / 2.5), 8, 12)`, never more than n; a cluster may be a single move. The one-call rule matters because the mock's bag of words builds its vocabulary per call, so vectors from two calls are never comparable; nothing stores vectors. When the backend can't embed (the `claude` command), PROMPT NAME groups too and `_repair_groups()` holds the result to 8–12 in code; the first focus is then the cluster with the most moves about the aspect.
- **PROMPT NAME in PROMPT 3's slot.** Travis's `PROMPT_3_POLYGON` text is unchanged; `{values_list}` carries the clusters as numbered groups of moves (or the flat list, when grouping) and the format blocks ask for name / inside / find per group, an advisory order, and the same two-heading message as v3 (`j["message"]`). The aspect's cluster gets the person's word for the aspect unless the model already used it. A name that is missing, vague, a tag word or a duplicate of another cluster's falls back to `fallback_name()`: the most common content word of the group's `try` lines, skipping `GENERIC_WORDS` (use, take, keep, look…) so a group isn't called "Use"; the mock names every cluster this way. In the grouping variant the model's `order` and `current_vertex` count its own list, so `_repair_groups()` carries each group's position and they are read against the repaired list: an empty or merged-away group resolves to the one holding its moves, and a split's halves stay neighbours.
- **A sticky pointer per cluster.** `cluster["current"]` is the move the cluster's card shows; `start_moment()` snapshots it into `m["card_moves"]`. It moves only by rule: a "Do it" check swaps the modifying move in (`modify_move()`), and `advance_card()` moves it at close when the same move got `transfer: no` two moments running. A new/known answer never moves it (spec §2.4's "highest-ranked unchecked" is the rule for picking the initial move and the next one, not a per-render recomputation, or the advance rule could never fire). A modifying move's check record carries `of: <done id>`; the page, `journal.md`, `checks_summary()` and `close_cards_text()` read the done move's answer and its what's-it-been-like text through it, never the modifier's own `new`. `moment_fold()` is the one definition of the two "Further around" clusters (the next ring from the live focus, never one of the moment's cards) for the page, `cards_markdown()` and `m["shown"]`; `note_fold_shown()` records their moves at open and again when the person moves the focus. A transfer answer given to the done move before a successful "Try again" is moved onto the swap record (`transfer_before`), not inherited by the modifier.
- **The check gates the reflection box, in code.** `card_ready()`: the card's move was answered Haven't or Have, or the "Do it" answer's modifying move has been swapped in. `set_reflection()` and `set_transfer()` refuse otherwise; the page simply doesn't draw the box. A check is one tap and final once given. "Do it" opens the "What's it been like, doing this?" box at once; saving it (`set_reflection_prior()`) makes the single PROMPT MODIFY call, because the prompt reads what they wrote. The modifying move is born `new` (it is built from what they said they do) and goes into the cluster right after the done move, which keeps its ✓. A MODIFY reply that restates the done move (`_restates_target()`, same `move_key()`) is named in the one re-ask and, if it comes back the same, dropped: the card keeps the done move and the person is told nothing came back. When PROMPT MODIFY comes back with nothing usable (or no JSON at all: `_ask_move()` swallows the RuntimeError), the attempt is recorded on the check as `modify.failed`, `card_ready()` opens the box on the done move itself, `gate_message()` says what is still missing, and the page offers "Try again".
- **Transfer, worded by kind.** `TRANSFER_QUESTIONS` holds the four questions byte-for-byte from the spec; `transfer_question(move)` picks one. A `transfer: no` with an empty box counts as a reflection ("nothing came up" is information); a yes with nothing written does not. `reflected_cards()` is the one place that rule lives.
- **A kept add joins or becomes a vertex.** `join_or_new()`: centered cosine to the nearest centroid at least `JOIN_THRESHOLD` (0.5, a guess until there are real embeddings) joins; otherwise `_apply_add()` makes a one-move cluster, named by one PROMPT NAME call at close (`name_new_clusters()`), replacing the least-explored far-side vertex when there are already 12 (`replaceable_vertex()`; never the focus, a starred or renamed cluster, the aspect's cluster, a "comes after" cluster, or this moment's cards). Only new vertices count toward `MAX_SLOT_CHANGES`; replaced clusters go to `j["retired"]`. Only a vertex-bound add waits for a free slot; a joining add applies whatever the slot count, for the person's kept adds and the model's alike. The protected set grows as the close applies (kept and pending items, model stars, clusters an add joined), so nothing starred or joined in a close is replaced in the same close, and a failed PROMPT MORE at close leaves the pointer where it was instead of aborting half-applied. A failed model call in `reorder()` keeps the order the polygon had (the new vertex is already on its end); the page's Close button and the CLI's /close catch what close_moment raises.
- **Reframe as a queued change on the goal.** `queue_reframe()` is the one entry for both producers (the open pipeline in moment 1, via a `first` substitute about the aspect with a `to`; the close call's optional `reframe`). The card sentence is rendered by the code from `REFRAME_TEXT` ("Want to make {to} the thing you're working on for now? {aspect} stays on the polygon."); `reframe_problems()` rejects *not / instead of / wrong / actually / really*, an empty, vague, over-long or unchanged `to`, and swaps a bad reason for a neutral line. `reframe_allowed()`: one pending at a time, and nothing for `REFRAME_COOLDOWN` (3) moments after a deny. Kept: `apply_reframe()` changes the aspect at once, moves the focus to the cluster nearest the new aspect (`nearest_cluster()`; by name without embeddings), marks the old aspect's cluster `later` ("comes after") and protects it; `aspect_history` and `reframes` record everything, including skipped proposals and why. Chat never proposes a reframe.
- **Every rule the spec names lives in code**, not in a prompt: the ops per prompt, the targets rule, the vertex limit and the join threshold, the catch-all ban, the reflection gating, the check gate, the advance rule (`MISSES_TO_ADVANCE`), the reframe cooldown, which cluster a reframe moves the focus to.
- **The app knows no activity.** No sport, instrument, craft or game is named in `value_search.py` or `app.py`; the two worked examples in PROMPT MOVES' format block come from `EXAMPLE_ACTIVITIES` (playing a piece on an instrument; singing in a choir), which must never get a ground-truth file. `test_no_activity_leak` checks both, and that the app never reads `evals/`. The mock is templated on the two words it reads back out of each prompt. v3's `PROMPT_2_FORMAT`, which named a sport, is gone; `PROMPT_2_VALUES` stays unused.
- **Every change is data.** `journal.json` holds the phases, every move with its tags and state, the clusters (name, inside, find, move ids, current move, later), the checks (state, time, moment, what it's been like, the modifying move and its prompt and raw reply), per-moment `card_moves`, `shown`, `looked`, `swaps`, `transfer`, the queue with each item's source and outcome, what was applied, the aspect history, the reframes, and the prompts and raw replies of MOVES, NAME and MORE (lists, one per attempt).

### What the polygon encodes

- One vertex per cluster (8–12); neighbours are alike in what their moves ask of the person.
- The focus is rotated to the top, in bold. A ring marks clusters that have been on a card; ★ marks clusters that resonated; ✓ marks a cluster holding a move the person already does; a renamed cluster shows the person's word; the old goal after a kept reframe reads "comes after".
- Solid arrows to the two neighbours, dashed arrows one step further, a shaded wedge for the first ring.

---

## Things to keep stable (ask Travis before changing)

- **The prompt text is Travis's wording.** `PROMPT_1_EXAMPLE`, `PROMPT_2_VALUES` (unused), `PROMPT_3_POLYGON` are unchanged from his originals apart from the placeholder mapping and two typo fixes. Steer with the `*_FORMAT` blocks, the new prompts, or the code.
- **The move rule** (replaces v3's invitation rule): a move is done inside the activity as the person actually does it, without pausing it, not in a practice set apart from it; no count, no completion condition; it carries the reason an experienced practitioner would give, in the activity's own terms; it never shows its tags. If cards start reading like drills, carrying promises, or showing tags, the prompt is drifting; `is_drill()`, `is_promise()` and `plain()` are the tripwires and the eval's rule-check counts are where it shows.
- **"And, not instead of" lives at the goal level.** A reframe says "for now" and never removes the old goal (it is marked "comes after" and protected). "Instead" is fine inside a `substitute`.
- **`condition`, `loosen` and `pair` only ever modify something the person said they do (or the aspect). Never generate them cold.**
- **The polygon's vertices and order change only at close**, within two vertex changes per moment, and the person's own focus move wins over the model's. While a moment is open only these move: the focus (by the person, or a kept focus / reframe), the card's move by the person's own "Do it" tap, and moves revealed by "Look closer". A rename may not borrow another vertex's name or word (`name_taken()`), so the focus bar's labels stay unique; a journal file that parses but isn't a journal is skipped by the picker.
- **Reflections: three recommended, two allowed after a confirmation, fewer never.** A `transfer: no` with an empty box counts; the check comes first.
- **The journal lives on disk and is the only state.** Nothing that matters in `st.session_state` beyond which journal is open (and the transient `pending_*` keys that carry a widget tap to the next run).
- **The hidden steps stay independent calls**, including chat (one call per turn, rebuilt from the journal) and close (one reading call; naming, re-ordering and advance generation are their own calls).
- **Rules live in code, not in the model**: which ops each prompt may use, what `targets` may point at, the vertex limit, the join threshold, the advance rule, the reframe cooldown, the catch-all ban, the gating.
- **The app knows no activity** (spec §10 is a rule, with a test). If coverage on one activity is low, the fix is a more general line in the prompt or a better interview, never an example from that activity.
- **The sticky pointer is deliberate.** Don't "fix" `card_move()` to recompute the highest-ranked unchecked move on every render; see the design note.

---

## Files

```
value_search.py            everything: prompts, backends, the move rule, clustering, pipeline, moments, checks, chat + queue,
                           reframe, close, ordering, drawing, CLI, mock data
app.py                     the website (Streamlit); reloads the journal from disk on every run
test_value_search.py       pytest: helpers, the tripwires and move_problems, clustering, PROMPT MOVES / NAME with a replay backend,
                           the whole lifecycle on the mock, the check and MODIFY, transfer, reframe, join / advance, the eval,
                           the activity-leak rule, the page via AppTest
evals/                     read by the eval script and by people; never by the app
  README.md                what the numbers mean, how to add an activity
  interview.md             the activity-neutral script for collecting a ground truth
  ground_truth/<activity>.md   one file per activity (frontmatter + tagged items); basketball.md is the first
  run_coverage.py          scores a run or an existing journal against a ground truth (spec §9)
  results/                 created on first run; one .md (blank hand-check column) + .json per run, plus the runs' journals
.streamlit/config.toml     keeps the website on localhost only
.gitignore                 .env, journals/, evals/results/, __pycache__/, .pytest_cache/
requirements.txt           openai (local-server client), numpy, matplotlib, python-dotenv, rich, streamlit>=1.45, pytest
env.example                copy to .env; backend, model names, local server URL, embedding model, order mode, journals folder
READING.md                 the sources, with citations, where each idea lives in the code, and how solid each part is
dialectical_search_spec_v4.md   the spec v4 was built from
journals/                  created on first run; one folder per journal
  <slug>/
    journal.json           the whole journal: moves, clusters, checks, moments (cards, card moves, transfer, reflections,
                           queue, what changed), chat, reframes, prompts and raw replies
    journal.md             cards (When / Try / Why, the check, the transfer answer, the reflection) + the message + moments
    polygon.png            the image (redrawn after every change)
    notes.md               researcher notes, if any were saved
```

Layout of `value_search.py`, top to bottom:
1. Constants (`REFLECTIONS_*`, `MAX_SLOT_CHANGES`, `MOVES_RANGE`, `CLUSTERS_RANGE`, `JOIN_THRESHOLD`, `MISSES_TO_ADVANCE`, `REFRAME_COOLDOWN`, the tag sets, `CHECK_LABELS`, `TRANSFER_QUESTIONS`, `EXAMPLE_ACTIVITIES`), the opening question, Travis's prompts with their format blocks, then the new prompts (moves, name, modify, more, chat, close, reorder, the reframe text) with the comment block on where each idea comes from.
2. Backends: `ClaudeCodeBackend`, `LocalBackend`, `MockBackend`, `make_backend()`; each has `complete()` and `embed()`.
3. Helpers: parsing and matching; the move rule (`is_vague`, `plain`, `has_label`, `is_drill`, `is_promise`, `norm_tag`, `_clean_move(s)`, `move_item_problems`, `op_problems`, `move_key`, `repeated_moves`, `move_problems`, `assign_ranks`, `order_cluster_moves`, `move_by_id`, `cluster_by_name`, `next_move`, `card_move`, `done_clusters`); polygon geometry (`hops_from`, `neighbours`); embeddings and clustering (`move_text`, `aspect_text`, `bow_embed`, `center_unit`, `cluster_count`, `agglomerate`, `centroids`, the cycle code, `embed_all`, `cluster_by_embeddings`, `cluster_centroids`, `nearest_cluster`, `order_clusters`).
4. The pipeline for opening a journal: `extract`, `run_prompt_1`, `run_prompt_moves` (+ `repair_moves`), `run_prompt_name` (+ `groups_text`, `_repair_groups`), `build_clusters`, `name_aspect_cluster`, `new_journal`, `open_journal`.
5. Moments: `start_moment`, `reflected_cards`, `can_close`, `set_reflection`, `set_transfer`, the check (`check_move`, `set_reflection_prior`, `modify_move`), `look_closer` / `generate_more`, `move_focus`; chat: `build_chat_prompt`, `queue_from_update`, `decide_queued`, `chat_turn`; reframe: `reframe_problems`, `reframe_allowed`, `queue_reframe`, `propose_moment1_reframe`, `apply_reframe`; close: `close_moment`, `_apply_*`, `join_or_new`, `replaceable_vertex`, `name_new_clusters`, `cards_to_advance`, `advance_card`, `reorder`.
6. Saving, loading, Markdown: `save_journal`, `load_journal`, `list_journals`, `journal_version`, `save_notes`, `cards_markdown`, `queued_markdown`, `moments_markdown`.
7. Drawing (`draw_polygon`, polygon only).
8. The CLI in `main()`, with `chat_loop()` for `--chat`.
9. Mock data.

---

## Setup and running

Tested on Python 3.14 with Streamlit 1.65 and numpy 2.5.

The virtual environment lives at `~/.venvs/dtr`, outside the project. This project sits in `~/Documents`, which syncs to iCloud, and iCloud offloads files inside a `.venv` there, which makes Python hang for minutes while it re-downloads them. Don't put a venv inside the project folder.

```bash
python3 -m venv ~/.venvs/dtr
source ~/.venvs/dtr/bin/activate
pip install -r requirements.txt
cp env.example .env                # optional: default backend and model names
ollama pull nomic-embed-text       # optional: lets the local backend cluster and order by embeddings
```

**Website:** `streamlit run app.py`, then open http://localhost:8501. Pick Ollama, Claude, or Mock in the sidebar (a new session starts on `LLM_BACKEND`, default Claude, and opening a journal switches the sidebar to the backend and model that journal was made with, so a fresh tab or a refresh never drops a Claude journal onto Ollama), and whether to group and order by embeddings or by the model. The sidebar lists every journal in `journals/` with its state; pick one to reopen it, or "Start something new". Journals made with v3 are listed but can't be opened here. Researcher notes are in the sidebar too.

**Terminal:**

```bash
python value_search.py                          # Claude (default model: claude-sonnet-5-5)
python value_search.py --hidden-model claude-haiku-4-5-20251001   # cheaper hidden steps
python value_search.py --backend local          # local model via an OpenAI-compatible server
python value_search.py --backend mock --chat    # no model; then /check, /reflect, /transfer, /look, /close, /focus, /keep, /deny, chat
python value_search.py --journal <slug> --backend mock --chat   # reopen a journal
python value_search.py --answer "I'm learning guitar and want faster fingerpicking" --no-open
```

**Claude without an API key.** The `claude` backend runs each prompt through the `claude` command (Claude Code), which uses the subscription you're logged into. It strips `ANTHROPIC_API_KEY` from the command's environment so a stray key is never billed, and it runs with no tools, a minimal system prompt, and an empty temp folder as its working directory. **Use it only for testing by yourself.** Anthropic doesn't allow serving other people through a personal plan, so participants should use Ollama. The command has no embeddings endpoint, so this backend always uses the model's grouping and order, and every kept add becomes a new vertex.

| Flag / env var | Meaning |
|---|---|
| `--backend` / `LLM_BACKEND` | `claude` (default), `local`, or `mock` |
| `--model` / `CLAUDE_MODEL` or `LOCAL_MODEL` | Model for the participant-facing steps (and hidden steps unless `--hidden-model`) |
| `--hidden-model` | Optional separate model for EXTRACT, PROMPT 1 and the embeddings (and the eval's judge) |
| `--embed-model` / `EMBED_MODEL` | Embedding model on the local server (default `nomic-embed-text`) |
| `--order` / `ORDER_MODE` | `auto` (embeddings when the backend can embed, else the model), `embed`, or `model` |
| `--answer` | Skip the interactive prompt |
| `--journal` | Reopen a journal by folder name |
| `--out` / `JOURNALS_DIR` | Where journals live (default `journals/`) |
| `--no-open` | Don't auto-open the image |
| `--chat` | Keep going in the terminal |
| `LOCAL_BASE_URL`, `LOCAL_API_KEY` | The local server's URL and key (if it needs one) |

The rules' numbers (`JOIN_THRESHOLD`, `MISSES_TO_ADVANCE`, `REFRAME_COOLDOWN`, the cluster count) are module constants, on purpose; there is no env var for them.

**Local models.** Start the server first (`ollama serve`, or LM Studio's local server). The chat model name must match what the server lists. `LocalBackend` sends `reasoning_effort="none"` to turn off Qwen3's thinking. If the embedding model isn't available, the backend prints a warning and PROMPT NAME groups and orders instead. The first real runs (qwen3:8b with nomic-embed-text, basketball / shooting) showed what the rules are for: the model filled a 20-move list by repeating one move nine times, put topic words ("space", "focus") in `targets`, returned no move with `targets: aspect` in two tries, named three groups alike, and handed back the done move itself as its "condition". Each was caught in code (named in the re-ask, repaired or dropped) and the run finished; the eval scored it honestly low. A stronger model should clear the re-ask; the warnings on stderr are where to look when it doesn't.

**The eval** (never read by the app):

```bash
python evals/run_coverage.py --activity basketball --runs 3 --backend local
python evals/run_coverage.py --activity basketball --journal journals/<slug>   # score an existing journal (v3 journals work)
python evals/run_coverage.py --activity basketball --backend mock             # the script itself, with a string-overlap judge
```

See `evals/README.md` for what the numbers mean and how to add an activity.

---

## Testing and checking changes

- **`pytest -q` runs 125 tests with no model** (see the 10/25 section for the nine per-value tests; the rest as follows) (v4's 93, updated where v5 changed behaviour, plus six for the person read, p-id targets, the person reaching later prompts, the level at close, and step rendering): helpers, `is_vague`, `plain`, the tripwires, `move_problems` and the targets rule, `_clean_move`, ranks and within-cluster order, the clustering (planted groups come back, an outlier sits alone, centering, the ring and 2-opt cycle tests on centroids), PROMPT MOVES' retry and PROMPT NAME in both modes with a replay backend (incl. the 8–12 bound), the lifecycle on the mock (open, reflections gating close, the check gate, "Do it" swapping a modifying move in, the transfer wording reaching the close prompt, chat queues and never applies, keep/deny and focus-now, close applies kept changes and the reflections, the person's move wins, the two-vertex limit and rollover, replacement at 12, look closer and generation, the sticky pointer across moments, reload and listing, v3 journals flagged), the reframe (moment-1 proposal, keep, deny and cooldown, close-proposed, wording rules, no `to`), the join threshold and advance-on-two-misses, the eval on the mock (fresh run, v4 journal, v3 journal) and the ground-truth parser, `test_no_activity_leak`, and the page via AppTest.
- **`--backend mock` runs the whole flow with no model.** `MOCK_REPLIES` is keyed by step (`extract`, `example`, `moves`, `name`, `more`, `modify`, `chat`, `close`, `reorder`); every reply is built from the prompt, so the mock knows no activity. The mock chat picks a reply from what the person said ("teach" → a queued add carrying a move; "resonat" → a queued star; "focus on" → a queued focus; "call it" → a queued rename; "once I'm good" → the pushback). The mock close stars any card whose reflection says liked/loved/resonat/more of, moves the focus to the neighbour with the longest reflection when it's allowed to, and proposes a reframe when a reflection says "work on X for now". The mock moves put the substitute about the aspect among the first three when the answer says "get better at", so the moment-1 reframe path runs.
- **The website can be driven headlessly** with Streamlit's `AppTest`: set the first sidebar radio to the mock, type into the text area, click Search, then use `chat_input`, the `Keep`/`Deny`/`Save`/`Save reflection`/`Close moment N` buttons, and the sidebar radio of journals. Segmented controls aren't scriptable: set `st.session_state["pending_focus"]` (a cluster name) or `st.session_state["pending_check"]` (`(move id, answer)`) and run again.
- **After any drawing change, open the image.** It's only the polygon; check label collisions, rings, stars, ✓, "comes after", and a long user word.
- **To check prompt changes, read the filled-in prompts in `journal.json`** (`prompts`, `moments[*].prompt`, `checks[*].modify.prompt`). Watch for moves drifting toward drills or promises, or carrying labels; `evals/run_coverage.py` counts those per run.

---

## Glossary

| Term | Meaning in this code |
|---|---|
| journal | One person's history with one activity: the dict in `journal.json` |
| move | One thing to try inside the activity: `when`, `try`, `why`, with hidden tags `kind`, `who`, `phase`, `op`, `targets`, `after`, `to`, `rank`, `state` |
| op | The move's shape: `extend`, `condition`, `loosen`, `substitute`, `pair`, `name` (and `reframe` as a queued change) |
| kind / who / phase | What the move asks (`do` / `notice` / `say` / `be`), whom it involves (`solo` / `one other` / `the group` / `the other side`), which part of the activity (the model's own phrases) |
| targets | For `condition` / `loosen` / `pair` (and a `substitute` about the goal): the move it modifies, or the reserved id `aspect` |
| cluster / value | A vertex: `name`, `inside`, `find`, `moves` (ids), `current` (the move its card shows), `later`, `user_name` |
| current (pointer) | The move a cluster's card shows; moved only by a "Do it" swap or the advance rule |
| moment | A stretch of real time: three cards (`cards`, `card_moves`), checks, transfer answers, reflections, and what changed at close |
| check | "Have you thought of this before?": `new` / `known` / `done` per move, in `j["checks"]`; `reflection_prior` for done |
| transfer | Per card per moment: did a moment come up to try it? (the yes/no above the reflection box, worded by `kind`) |
| reflection | What the person wrote on a card after trying it; three recommended, two allowed |
| look closer | The cluster's next move under the focus card (`looked`); generated only when the cluster is exhausted |
| close | The one reading call (reflections, transfer, checks, kept queue); the only time vertices change |
| queued change | Something proposed for the polygon: `star`, `add` (a move), `rename`, `focus`, `reframe`; pending → kept/denied → applied/rolled |
| vertex change | A cluster added or replaced; at most two per moment (`MAX_SLOT_CHANGES`); a join and an advance are not vertex changes |
| reframe | A queued change on the goal: "work on {to} for now"; kept → `aspect` changes, the old goal's cluster "comes after" |
| focus / current vertex | The cluster at the top of the polygon; the person moves it, or the model suggests at close |
| explored / starred / done | Clusters that have been on a card (ring) / that resonated (★) / that hold a move the person already does (✓) |
| aspect / aspect_cluster / aspect_history | The current goal, its nearest cluster (protected), and every goal the person has had |
| order_model / order_embed / order_mode | The two orderings and which is in use |

---

## Known limitations

- **The clustering is only as good as the embeddings and the when/try text.** `nomic-embed-text` is decent; the mock's bag of words is not meant to be (its cluster names are single words). Whether the clusters read as values is something to eyeball on real runs.
- **`JOIN_THRESHOLD` and `k` are guesses.** 0.5 and `round(n / 2.5)` until real embeddings say otherwise; a `--vertices` flag would be cheap.
- **A check is final once given.** A mis-tap costs data only, except "Do it", which also runs MODIFY.
- **The `claude` backend can't embed**, so it groups and orders by the model and every kept add becomes a new vertex.
- **Moves can drift toward drills or promises** with smaller models; the tripwires catch the obvious forms, the eval counts them, and the only real check is reading.
- **The polygon is a PNG**, and focus moves go through the menu bar rather than the picture.
- **The far-side question fires once per journal**; the reframe cadence (moment 1, then at close on drift, three moments after a deny) is a first guess.
- **Rolled-over changes aren't announced at keep time**; they show again under the cards in the next moment.
- **The eval's judge is the same model family as the app**, so it can agree with itself; the hand-check column is the control. Ground truth exists for one activity, so the generalization claim is untested. The model judge reads its verdict from the front of the reply (a "none" that then names a near miss is a none; the earliest id named wins); a situated reply with no verdict is counted as unjudged and left out of the rate; the transfer rate is n/a for a v3 journal; `m["shown"]` includes the fold's two moves, so v3 and v4 journals are scored on one definition of "shown".

---

## Roadmap

1. **Run real journals.** Basketball (the eval activity, not the design target) and two more, one solo and one group, far from sport, each with a ground truth collected with `evals/interview.md`; read the cards against the move rule; keep notes in `notes.md`.
2. **Tune the numbers on real embeddings:** `JOIN_THRESHOLD`, `k`, the reframe cadence.
3. **Grounding by search.** For a cluster on a card, find first-person accounts of people who found more in the activity than their first goal, and let `find` quote them instead of guessing.
4. **A clickable SVG polygon** to replace the PNG and the menu bar.
5. **Fine-tuning data.** Each card now pairs a move with a check state, a transfer flag and a reflection; chat turns pair a proposal with keep/deny. Turn journals into multi-turn examples.
6. **Cleanups.** Split `value_search.py` into modules (`prompts.py`, `backends.py`, `moves.py`, `pipeline.py`, `moments.py`, `draw.py`, `mock.py`); it is about 3,400 lines now.

---

## Background reading

See `READING.md`. The short version: Brewer, *The Retrieval of Ethics* (2009); MacIntyre, *After Virtue* (1981), ch. 14; Callard, *Aspiration* (2018); Nguyen, "Value Capture" (2024), *Games: Agency as Art* (2020), *The Score* (2026); Murdoch, *The Sovereignty of Good* (1970); Newell (1986) and Davids, Button & Bennett (2008) on the constraints-led approach; Gibson (1979), Fajen, Riley & Turvey (2009) and Mann et al. (2007) on perceptual attunement (Wulf 2013 on attentional focus is kept only as a caution, with McKay et al. 2024); Côté (1999, 2007, 2009) on deliberate play; Ryan & Deci (2000, 2017) on self-determination theory.
