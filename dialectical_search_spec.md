# Spec: Dialectical Search, iteration 2 — as built

**Scope:** prompt fixes, a better vertex ordering, an *invitation layer* between values and steps, and a small interactive layer (pick a vertex, a chat box) in the existing Streamlit app. No web search yet. No new framework. Everything stays in `value_search.py` and `app.py`, plus `test_value_search.py`.

**Motivating run:** basketball / "making shots so people pass to me". Problems from that run:

- "Joy and fun" was a vertex nobody can act on.
- The concrete suggestions were the most useful part, but they came third.
- There were too few concrete suggestions, and (on reflection) steps were the wrong unit: they have finish lines and payoffs, which keep the user in a consequentialist frame.
- The vertex ordering felt arbitrary.
- After the result there was nothing to do.

**What changed between the first draft of this spec and the build** is marked *(changed)*. The biggest change: §1b's "concrete things to try" section was replaced by the invitation layer in §1d, after the discussion of proleptic reasons (Callard), internal goods (MacIntyre) and value capture (Nguyen). See `READING.md`.

---

## 1. Prompt changes (small, marked edits only)

Per CLAUDE.md, Travis's prompt text stays his. All changes went in the `*_FORMAT` blocks or in new prompts. No edit was made to `PROMPT_1` through `PROMPT_3` themselves.

### 1a. Ban catch-all values (`PROMPT_2_FORMAT`) — built

Appended:

> Every value must be something a person could notice or do during a session of {activity}. Do not use catch-all values that apply to every activity, such as "joy", "fun", "enjoyment", "passion", "love of the game", "growth mindset", or "the journey". If a value is about enjoyment, name *what* is enjoyed.

Code backstop: `is_vague()` (a name is vague when every content word in it is in `VAGUE_WORDS`). `run_prompt_2()` retries once, naming the rejects (`PROMPT_2_RETRY_NOTE`); leftovers are dropped if at least 8 values remain. The chat's `add` goes through the same filter.

### 1b. The message (`PROMPT_3_FORMAT`) — built, *(changed)*

The message is now short and order-independent: (1) "Your goal, done well" and (2) "Why there's more here", under 300 words, no stock phrases, no description of the polygon, no list of things to try. Everything about specific neighbours moved to the cards (§1d), which are generated after the order is final, so the message and the picture can't disagree about who the neighbours are.

### 1c. One-sentence edit to `PROMPT_3_POLYGON` — not applied

Skipped, as the spec allowed. Revisit only if invitations read like drills after real runs.

### 1d. The invitation layer (`PROMPT_INVITATIONS`, new) — built, *(changed: replaces "concrete steps")*

A new hidden step after prompt 3. For every value it writes:

- **invitation** — something to begin at the very next session, with what the person already has, that puts them in the way of the value. No completion condition, no outcome, no benefit, no link back to the aspect.
- **kind** — one of four, suggested by distance from the focus: hops 0 → *inversion* (hold the goal you came with differently); hops 1–2 → *constraint* or *attention*; hops 3+ → *stance*. The model may deviate if a kind clearly fits better.
- **find** — what people who have done the activity for years tend to find there, written as a provisional reason (Callard's proleptic reason), not a promise.
- **near** — for hops 1–2 only: how the value sits beside the focus, as a neighbour rather than a means.

Cards in the app: focus, next to you ×2, further around ×2 (folded). Each card ends with **"Your word for it"**: once the person has tried the invitation, they can replace the model's label with their own word (`rename_value()`); the picture, the cards and the chat prompt then use their word, and the original stays recorded.

---

## 2. Better vertex ordering — built

- `order_by_embeddings()` embeds `name: description relation` for each value (Ollama `nomic-embed-text` through the same OpenAI-compatible client; the mock uses a bag of words; the `claude` command can't embed and falls back to the model's order).
- `best_cycle()`: greedy nearest-neighbour from every start, each polished with 2-opt, on the cosine matrix. Instant at n ≤ 12.
- Both orders are logged with their summed neighbour similarity (`order_model`, `order_embed`, `similarity`). The embedding order is used when available and asked for; a sidebar toggle and `--order` choose.

---

## 3. Polygon drawing — built

- "you are here" removed. Side-panel heading is "Your focus"; neighbours are listed left-of-picture first.
- Explored vertices get a ring; starred vertices get a ★; a relabelled vertex shows the person's word, with "was: …" in the side panel.
- The side panel shows each highlighted vertex's first invitation in italics.
- `draw_polygon(..., explored=(), starred=())`.

---

## 4. Pick a vertex, go deeper — built, *(changed: invitations, not steps)*

Pills under the image (two neighbours first, with arrows; explored values get a ✓). Picking value V:

1. Focus moves to V; the order stays, so the polygon rotates; V is added to `explored`.
2. One stateless call (`PROMPT_DEEPEN`) returns `<invitations>` (two new ones, of kinds V doesn't have yet) and `<message>` (what long-time practitioners notice about V, what to pay attention to while trying the invitations, one sentence on how V sits beside its neighbours). No link back to the aspect as payoff; no pep talk.
3. The focused message is shown above the first message; earlier ones fold into "Earlier".

---

## 5. Chat box — built, *(changed: + rename)*

`st.chat_input` under the result. Each turn is one stateless call (`build_chat_prompt()` rebuilds the prompt from the run dict; the last ten turns go in the prompt).

Behaviour (in `PROMPT_CHAT`): reply in 2–5 plain sentences; don't narrate feelings; offer an experience or practice in the activity that fits what was said; question "I'll enjoy it once I'm good" with one concrete counterexample, never a lecture, never by saying improvement is bad; ask once, early, whether anything on the far side (hops ≥ 3) catches their interest (the code decides when: fewer than two replies so far and no far-side value mentioned yet); propose adding a value the person names that isn't on the polygon.

Update block (stripped from what the user sees):

```
<polygon_update>
{"star": ["value names the user said resonate"],
 "add": [{"name": "...", "description": "...", "relation": "...", "replaces": "existing value name"}],
 "rename": {"existing value name": "their own word for it"},
 "current_vertex": "a value name, only if they said they want to focus there now"}
</polygon_update>
```

Rules the code enforces (`apply_polygon_update()`), not the model:

- star and rename only for existing values; a rename needs a non-empty word
- at most 2 adds per turn; each replaces an existing value, or is appended if the polygon has fewer than 12 vertices *(changed: appending allowed when there's room)*
- the focus, starred values and renamed values can't be replaced; adds that would need to are dropped
- new values can't be catch-alls or duplicates
- moving the focus counts as exploring it
- after a swap: re-order (embeddings if that's the mode and the backend can embed, otherwise `PROMPT_REORDER`) and write invitations for the new values
- a block that doesn't parse is ignored; the text reply is still shown

---

## 6. Logging — built

- `run["turns"]`: `{time, type, ...}` for `search`, `deepen` (value, invitations added, message, prompt), `chat` (user text, reply, update, applied), `swap` (old, new), `rename` (value, word, previous). `session.json` is rewritten after every change; it is the whole run dict, so a run can be reopened and continued (sidebar → "Reopen a past run").
- Researcher notes: sidebar text area, saved to `notes.md` in the run folder.
- `run_search()` returns the run dict; the app keeps it in `st.session_state.run`.

---

## 7. Mock data — built

Replies for `extract`, `example`, `values`, `polygon`, `deepen`; `invite` and `reorder` are built from the prompt so they work for any value set (including after swaps); `chat` picks a reply from what the person said ("resonat"/"beta" → an update that stars one value, swaps one in and renames one; "once I'm good" → the pushback; otherwise a plain reply that asks about the far side). `MockBackend.embed()` is a bag of words so the ordering code runs.

---

## 8. Out of scope for this iteration

- Web search and source grounding (next; the `turns` log will show which values people pick, so the search can start there)
- Clickable SVG polygon
- Deployment or other users
- Splitting into modules

---

## 9. How to check it worked

Re-run the basketball prompt and 2–3 other activities (for example guitar and running) on both backends. Then check:

- [ ] No catch-all vertices
- [ ] Every card's invitation could be started next session and has no finish line; none mentions a benefit or links back to the aspect
- [ ] The focus invitation is an inversion; the neighbours' are constraints or attention; the far side's are stances
- [ ] "What people find there" reads as a reason to try, not a promise
- [ ] The embedding order's neighbour similarity is at least as high as the model order's (from `session.json`)
- [ ] Picking a neighbour rotates the polygon without reshuffling it, and the vertex shows a ring
- [ ] Giving your own word relabels the vertex everywhere, and the chat uses it
- [ ] Saying "the teamwork part actually sounds fun" in chat stars that value
- [ ] Naming a new interest swaps a value in and keeps the count at 10–12
- [ ] Saying "I'll enjoy it once I'm good" gets a concrete counterexample, not a lecture
- [ ] The chat asks about the far side once, and not again

Automated checks that already pass on the mock: `pytest -q` (31 tests).

## Open questions

- The "it's a journey, not a destination" complaint: assumed to be generic phrasing; the prompts ban the phrase. If the problem was placement or tone, adjust §1b.
- Whether the four kinds are the right four. *Attention* and *constraint* overlap in practice; a fifth kind (a question to carry into the activity) came up in the design conversation and could replace one of them if real runs show a gap.
- Whether "near" (how a value sits beside the focus) quietly reintroduces the means-end frame. It's written as adjacency, not benefit, but watch it.
