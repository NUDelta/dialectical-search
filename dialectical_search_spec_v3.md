# Spec: Dialectical Search, iteration 3 — moments

**Scope:** turn the single search into a journal of *moments* that unfold over weeks; make chat the main way of working with the app; add a concreteness level to each value and a spread requirement; embed values by what they're like from the inside rather than by what they are; make invitations plain language; redo the page around a polygon-only image. Still two files plus tests. No web search yet.

**Built from Travis's v2 feedback** (the dictated notes on using v2 with the basketball prompt) and the design conversation that followed. Where the conversation settled a point, it's stated as settled; the few open points are at the end.

---

## 1. Moments (replaces "runs" and "turns" as the unit of state)

A **journal** is one person's history with one activity. It holds a sequence of **moments**. The word is used both for the history view ("Moment 3") and for the call to action ("Your next moment").

A moment has a lifecycle:

1. **Open.** The moment shows the focus value and the two values beside it on the polygon, each with its invitations. The person goes and does the activity. The app waits; nothing about the polygon changes while a moment is open.
2. **Reflect.** When the person comes back, each of the three cards has a box: *"After you've tried this, reflect on what happened."* They write what they noticed, in their own words. Three reflections are recommended; two are allowed; with fewer than two nothing moves.
3. **Close.** With all three reflections in, a **Close this moment** button appears. With two, the button appears with a confirmation: *"Two of three. Move on, or try the third first? (Trying all three is recommended.)"* Closing is the only point at which the polygon changes.
4. **Next moment opens.** One stateless call reads the three reflections together (plus any queued changes from chat, §4) and decides: which value to move the focus to (unless the person already moved it themselves), which values to star, up to two slot changes, and new invitations for the next three cards. The page states plainly what changed ("Focus moved to court awareness, because you wrote that… · Added *teaching a move* in place of *connection to place*, which you asked for in chat").

**Persistence.** The journal lives on disk as `journals/<slug>/journal.json`, rewritten after every change (reflection typed, chat turn, queued change kept or denied, moment closed). Closing the browser tab loses nothing. Opening the app shows the list of journals with their state ("Basketball · Moment 3 · open since Oct 9 · 1 of 3 reflections") and a "Start something new" option. The CLI gets the same: `--journal basketball` reopens one.

**History.** A "Moments" view lists every closed moment: the polygon as it was, the three cards, the reflections, and what changed at close. This is the record for the researcher and the fine-tuning data for later.

**Consistency rule.** The values stay the same unless something changes them, and at most two slots change per moment. The person can move around the polygon freely at any time (the menu bar, §5); the model picks the next focus only when they haven't moved since the moment opened.

---

## 2. Values: a concreteness level and a spread

`PROMPT_2_FORMAT` (Travis's prompt text unchanged) asks for two more fields per value:

- `level`: 1–5. 1–2 is a concrete, consequential skill (*defense*, *dribbling*, *shooting accuracy*); 3 is a quality of playing that's still nameable from the outside (*court awareness*, *conditioning*); 4–5 is open-ended and only visible from inside (*the rhythm of a fast break with regulars*).
- `inside`: one sentence on what the person attends to or feels while this value is in play, written **without naming the skill or using training words** (practice, drill, technique, improve, reps). This is what gets embedded (§3). Examples the prompt gives: shooting → *"feeling where your body is and repeating a motion until it belongs to you"*; passing → *"seeing where everyone is and giving the ball up so someone else can finish"*; dribbling → *"keeping options open under pressure, choosing which way the play goes"*.

**Spread rule, enforced in code:** 2–3 values at level 1–2, 6–8 at level 3, 1–2 at level 4–5, total 10–12. The aspect's own value is always level 1–2. If the model's levels don't fit, re-ask once naming the counts; if still off, keep the list and log a warning (don't fail a run over it). The catch-all ban and retry from v2 stay.

---

## 3. Ordering: embed the inside, not the skill

Travis's concern: concrete skills cluster together because their descriptions share skill vocabulary. He wants adjacency to follow *what the value is like* (shooting near bodily awareness; passing near teamwork; dribbling near strategic thinking), and concrete and open values mixed around the polygon.

`order_by_embeddings()` changes to:

1. **Text:** `f"clustering: In {activity}: {inside}"`. The `clustering: ` task prefix is required by `nomic-embed-text` and Ollama does not add it (verified against the model card and Ollama's source; see READING.md). The activity name disambiguates ("reading", "spacing").
2. **Center:** subtract the mean vector before computing cosine similarity. Every sentence shares an activity component; centering removes it so only differences between values count.
3. **Remove the concreteness direction:** compute the mean of the level-1–2 vectors minus the mean of the level-4–5 vectors, normalize it, and project it out of every vector. Whatever concreteness still leaks into the embeddings stops counting toward similarity.
4. **Mixing penalty in the cycle score:** subtract a penalty for every adjacent pair that is both level 1–2 or both level 4–5. With 2–3 concrete values this guarantees every neighbourhood has range. The penalty is a constant (default 0.5 in similarity units, i.e. large), and the 2-opt and greedy steps use the penalized score.

The mock backend's bag-of-words embedding goes through the same pipeline so the ordering code is exercised in tests. Both the raw embedding order and the final order are logged with scores, as before.

---

## 4. Chat: facilitation, with queued changes

Chat is the main thing. It is conversational, within the scope of the activity: a facilitator, not a coach and not a therapist. The reply style rules from v2 stay (2–5 sentences, plain, no narrating feelings, offer an experience in the activity that fits, question "I'll enjoy it once I'm good" with one concrete counterexample, never say improving is bad).

**Queued changes.** When something comes up that's relevant to the polygon (a value the person names that isn't on it, a value they say resonates, a wish to focus somewhere, a better word for a value), the model ends its reply with a `<polygon_update>` block as in v2. **The code does not apply it.** It turns each item into a *queued change* with a one-line reason (the model supplies the reason in the block), shows it under the reply as a card with **Keep** and **Deny** buttons, and says in the reply that the change is queued for the end of the moment. Kept changes apply when the moment closes (counting toward the two-slot limit, in the order they were kept; extras roll over to the next moment). Denied changes are logged and never re-proposed in the same moment (the prompt is told what was denied).

Queued-change types: `star`, `add` (with `replaces` or appended if there's room), `rename` (a better word for a value, which replaces the label like v2's "your word for it"), `focus` (move the focus at close). A `focus` queued change is the one exception to "nothing moves until close": if the person keeps it, the focus moves immediately, because moving around the polygon is always theirs to do (§1).

The far-side question from v2 stays (once, early in the journal, not every moment).

The chat transcript is per journal, not per moment, so the facilitator remembers earlier moments; the prompt gets the last ~12 turns plus a compact summary of closed moments (focus, one line from each reflection) so it can refer back.

---

## 5. The page

Top to bottom:

1. **Title**, then a **menu bar of values** (`st.segmented_control`, one segment per value, the focus marked; explored values marked ✓). Choosing one moves the focus there. This is the person's own ordering, and it's allowed at any time.
2. **The polygon image**, now *only* the polygon: no side panel, no title inside the image, labels only. A one-line caption under it: *"Each point is something {activity} offers. Points next to each other are alike. Your focus is at the top."* An **info popover** (`st.popover` with an info icon) beside the caption explains in ~120 words what the app is and the rules: you move freely; the model only suggests a next focus when you haven't moved; the polygon changes only when you close a moment; chat can queue changes that you keep or deny.
3. **Your focus** card: the value, its invitations in plain language ("Next time, try: …"), the "people who've played for years often say…" line, and the reflection box. The focused message (what long-time players notice, what to attend to) sits inside this card under a "More on this" fold.
4. **Next to you**: two cards side by side, same shape.
5. **Further around**: folded, two cards, no reflection boxes.
6. **Close this moment** button (state-dependent, §1).
7. **Chat**, with queued-change cards under the replies they came from, and a "Queued for the end of this moment" strip listing kept changes.
8. **Moments** (history), folded.

Sidebar: backend settings, order mode, journal picker, researcher notes (saved next to the journal as `notes.md`).

Gone: "Your word for it" boxes (replaced by reflections and the `rename` queued change), the "you are here"/side-panel image, the pills row, the separate "On your goal" message as a top-level section (it moves into the first moment's history entry and under the focus card's "More on this" fold in moment 1).

---

## 6. Invitations in plain language

The four kinds (inversion, constraint, attention, stance) stay in the code as the `kind` field and in the prompt as guidance, with the comment block saying where each comes from and that the mapping to distance is a hypothesis. **The page never shows the kind.** Each invitation reads as a sentence someone might say: *"Next time you play, try…"*, *"For one game, …"*, *"Keep an eye on…"*. The prompt asks for them in that register and forbids the words "invitation", "inversion", "constraint", "attention", "stance" in the text. "What people find there" becomes a sentence that starts in a natural way (*"People who've played for years often say…"*).

---

## 7. Logging and data

`journal.json` is the whole state: activity, aspect, answer, values (with level, inside, invitations, find, near, user_name), order and order metadata, moments (each with its polygon snapshot, cards, reflections, queued changes kept/denied, what changed at close, timestamps), chat transcript, denied suggestions, prompts and raw replies for the structural steps. `notes.md` next to it. `polygon.png` redrawn on every change.

---

## 8. Mock data

Mock replies for every step, built from the prompt where the value set can change (invitations, reorder, close). The mock chat picks a reply from what the person said: a value name not on the polygon → a reply with a queued `add`; "resonat" → queued `star`; "focus on" → queued `focus`; "once I'm good" → the pushback; otherwise a plain reply.

---

## 9. How to check it worked

- [ ] Values have 2–3 at level 1–2, 6–8 at 3, 1–2 at 4–5, and the aspect is level 1–2
- [ ] No two concrete values are adjacent on the polygon; the open values aren't adjacent to each other
- [ ] Shooting sits nearer bodily awareness than dribbling (eyeball the basketball run)
- [ ] No invitation text contains "invitation", "inversion", "constraint", "attention" or "stance"
- [ ] The image is only the polygon; the caption and info popover are on the page
- [ ] Typing a reflection, closing the tab, reopening: the reflection is still there
- [ ] With 2 reflections, Close asks for confirmation; with 1, there's no Close
- [ ] Closing a moment changes at most two slots, states what changed, and opens the next moment
- [ ] A chat message naming a new value shows a queued card; Deny removes it; Keep applies it at close
- [ ] A kept `focus` change moves the focus immediately
- [ ] The menu bar moves the focus and the model doesn't override it at close

## Open points

- The two-slot limit with queued changes: if three changes are kept in one moment, the third rolls over. Whether to tell the person at keep time ("this will apply next moment") or at close.
- Whether reflections should be required to be non-trivial (a minimum length), or whether "nothing happened" is a valid reflection. Current choice: anything non-empty counts.
- The far-side question is now once per journal. If journals run for many weeks that might be too rare.
