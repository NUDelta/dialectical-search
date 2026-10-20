# Dialectical Activity Search (v3: moments)

A small prototype. Someone names an activity they're getting into and one thing they want to get better at. They get a **journal** for that activity:

1. **A value polygon:** a picture of the other things the activity offers, arranged so values next to each other are alike in what they ask of the person, with concrete skills and open-ended values mixed around it.
2. **Moments.** A moment opens with three cards: their focus and the two values beside it, each with something to try next time, in plain words. They go and do the activity. When they come back they write a reflection on each card and close the moment. Only then does the polygon change, and the page says what changed and why. Moments take days or weeks; the journal lives on disk, so nothing is lost between visits.
3. **Chat** that facilitates, stays inside the activity, and, when something relevant to the polygon comes up, *queues* a change for the person to keep or deny.

This is still a sketch, built to test whether the idea works. The rest of this file explains why it exists, how it works, which design choices matter, and what to build next. It's written so that someone (or Claude Code) can pick up the project without any other context. `READING.md` has the sources behind the design, with citations and an honest account of how solid each part is. `dialectical_search_spec_v3.md` is the spec v3 was built from; `dialectical_search_spec.md` is v2's.

---

## Why this exists

### The problem: activities get flattened into one metric

People starting a hobby usually describe it as one measurable goal: *bench 225*, *stronger fingers for crimps*, *make more shots so people pass to me*. Search engines and chatbots answer that question as asked. You get a training program, some drills, a list of tips. That's useful. But it quietly accepts a **consequentialist** picture of the activity, where the activity is only a way to produce an outcome. C. Thi Nguyen calls the general version of this *value capture*: a simple external measure is clear and easy to act on, so it comes to stand in for the richer thing you cared about.

The bet behind this project is that activities matter mostly because they **expand a person's sense of what's valuable**, not only because of what they produce. A climber who only chases finger strength misses a lot: reading a problem, moving well on easy climbs, the community that forms around a spray wall, the courage of committing to a scary move. Those goods are part of what climbing *is*. A beginner usually can't see them yet, and a goal-shaped question won't surface them.

### The ideas behind it

- **Brewer's dialectical activities.** Talbot Brewer (*The Retrieval of Ethics*, 2009) describes activities whose value can't be fully grasped at the start; it becomes clearer through engagement, and each round brings more of it into view. He also criticizes *propositionalism*, the view that every desire is a desire *that* some state of affairs come about. "I want to get better at X" is a classic propositional desire. The tool doesn't talk anyone out of it.
- **MacIntyre's internal goods.** Goods internal to a practice can only be recognized by someone who has taken part in it (*After Virtue*, ch. 14). That's why "joy and fun" failed as a vertex in the basketball run: the app named a good the person had no experience to recognize. Every value name is therefore tentative, and the person's own word can replace it.
- **Callard's proleptic reasons.** Agnes Callard (*Aspiration*, 2018): aspirants act on provisional reasons they expect to understand later, and they change by working to see the world differently and by modelling themselves on who they're trying to be. This names what the tool does. It can't hand people values; it can give them proleptic reasons and ways of working to see differently, and then wait for them to come back and say what they found.
- **Invitations, not steps.** A step has a completion condition and a payoff, and both pull the person back into treating the activity as a means. An *invitation* has no completion condition: it can be done shallowly or deeply, and doing it more shows more. Four shapes, kept internal to the code: *inversion* (Nguyen's striving play), *constraint* (the constraints-led approach), *attention* (Murdoch and Weil; the empirical neighbour is perceptual attunement, Gibson 1979, Fajen et al. 2009, Mann et al. 2007, not Wulf's attentional-focus work, which measures a different thing and whose main effect mostly disappears after correcting for publication bias, McKay et al. 2024; see READING.md §4), *stance* (Callard's self-modelling). The page never shows these labels; the person reads a plain sentence.
- **Moments, reflections, and the person's own word.** The cycle of trying, coming back and reflecting is where Brewer's "engagement" and Callard's "working to see differently" happen. Côté's work on *deliberate play* is the closest empirical support for the premise that playful, varied engagement is not a detour from getting good; self-determination theory (Ryan & Deci) is why the person keeps control of the focus and of every change.

### What the tool does about it

- **It starts from the person's actual goal.** Wanting to improve is legitimate. The first message is how to pursue the goal well over the long term; the focus card's first invitation keeps the goal and holds it differently for a session.
- **Then it widens the frame, one moment at a time.** The two values beside the focus get something to try; the far side waits. Neighbours are close to what the person already cares about, so they're reachable. The far side shows how much more there is.
- **The name comes after the experience.** Each card says what long-time practitioners tend to find there, as a provisional reason. The reflection box is where the person says what *they* found; chat turns a better word into a queued rename.
- **The polygon changes slowly and says why.** At most two value slots change per moment. The focus moves where the person puts it, or, if they haven't moved, where their reflections point. Every change is stated in words on the page.
- **Chat facilitates and queues.** It stays inside the activity, questions "I'll enjoy it once I'm good" with a concrete counterexample, asks once about the far side, and queues rather than applies. Kept changes apply at close; a kept *focus* change applies at once, because moving around the polygon is always the person's to do.

### Where this is headed

The longer-term plan is to fine-tune a model on multi-turn examples in which the assistant gets to know the person over weeks and supports the activity's flourishing in their life. v3 is the first version whose data has that shape: each moment pairs three invitations with the person's own account of what happened, and each chat turn records what was proposed and whether they kept it. The researcher's notes sit next to the journal in `notes.md`.

---

## What the participant experiences

1. They're asked: *"Tell me about an activity or hobby you are newly exploring and/or are interested in and what you want to get better at in that activity."* (Or they reopen a journal from the sidebar.)
2. They answer in their own words. If the activity or the goal is missing, one short follow-up asks for it.
3. They get the page: a menu bar of values (their focus marked), the polygon with a caption and an info button, the focus card and the two "next to you" cards (each with things to try, the "people who've done this for years" line, and a reflection box), "further around" folded, the chat, and the moments history folded.
4. They go and do the activity. Days later they come back (the journal is where they left it), write reflections, maybe chat, keep or deny whatever got queued, and close the moment. The next moment opens with what changed, in words.

The participant never sees the intermediate prompts, the example sentence, the raw values list, or the invitation shapes.

---

## How it works

```
participant ── answers the opening question
                    │
   EXTRACT ─────────────► activity, aspect
   PROMPT 1 ────────────► example                (one sentence, kept as a variable)
   PROMPT 2 ────────────► values [10-12]         (name, description, relation, level 1-5, inside; re-asked once
                                                   if catch-alls or the level spread is off)
   ORDER ───────────────► embedding order        (embed `inside`; center; remove concreteness; mixing penalty)
   PROMPT 3 ────────────► model order + current vertex + message
   INVITATIONS ─────────► one per value          (kind [internal], invitation [plain], find, near)
                    │
   moment 1 opens ──────► journals/<slug>/journal.json  (+ journal.md, polygon.png)
                    │
   while the moment is open (days or weeks, across tab closes):
     MOVE FOCUS   menu bar ─────────► focus moves; the moment's cards stay; the model won't override at close
     CHAT         one turn ─────────► reply + optional <polygon_update> → QUEUED (keep / deny)
     DEEPEN       "look closer" ────► two more invitations + a note on the focus value
     REFLECT      three boxes ──────► saved as typed
   CLOSE          reflections + kept queue ─► stars, ≤2 slot changes, next focus, "what changed" in words
   REORDER        if slots changed (embeddings, or the model when embeddings are off)
                    │
   moment 2 opens ...
```

| Step | Function | Model call |
|---|---|---|
| extract, prompt 1, prompt 2 | `extract()`, `run_prompt_1()`, `run_prompt_2()` | hidden |
| order | `order_by_embeddings()` | embeddings |
| prompt 3 | `run_prompt_3()` | final |
| invitations | `run_invitations()` | final |
| open the journal | `open_journal()` (all of the above, then `start_moment()`) | — |
| move focus | `move_focus()` | none |
| reflect | `set_reflection()`, `can_close()` | none |
| chat | `chat_turn()` → `queue_from_update()`; `decide_queued()` | final |
| look closer | `deepen()` | final |
| close | `close_moment()` → `_apply_*()`, `reorder()`, `run_invitations(only=new)`, `start_moment()` | final (+ embeddings) |

Each step is a **separate, stateless call** with no shared chat history. State lives in the **journal dict** (`new_journal()` lists its keys), which `save_journal()` writes to disk after every change and the website reloads on every run. The first search can use a cheaper model for the structural steps (`--hidden-model`).

---

## Design decisions and why

Carried over from v1/v2 (see the v2 CLAUDE.md in git history for the long form): two variables for all placeholders; `fill()` instead of f-strings; model-filled slots in square brackets; format blocks separate from Travis's prompt text; the model returns an ordering and the code draws; defensive parsing (`parse_json`, `ask_json` retry, `match_name`, `repair_order`, `tag`); the catch-all ban with `is_vague()` and one retry.

New in v3:

- **Levels and a spread.** Prompt 2's format block asks for `level` (1–2 concrete skill, 3 nameable quality, 4–5 open-ended) and requires 2–3 / 6–8 / 1–2 with the aspect at 1–2. `spread_problems()` checks; `run_prompt_2()` re-asks once naming the problems and keeps whichever list has fewer. The basketball run had every vertex at the same level of vagueness; this is the fix.
- **Embed the inside, not the skill.** Each value has an `inside` sentence (what the person attends to while the value is in play, with no skill name and no training words). `embed_text()` embeds `clustering: In {activity}: {inside}` (the prefix is required by `nomic-embed-text` and Ollama doesn't add it). `similarity_matrix()` centers the vectors (removing the shared activity component) and projects out the concreteness direction (mean of level-1–2 vectors minus mean of 4–5). `mixing_penalties()` adds a large penalty for two concrete or two open values as neighbours, so every neighbourhood has range. `adjacent_same_band()` is the check. The mock's bag-of-words goes through the same pipeline.
- **Invitation shapes stay internal.** `INVITATION_KINDS_TEXT` and `suggested_kind()` guide the model; `PLAIN_LANGUAGE_RULE` forbids the labels in the text; `plain()` strips any the model adds anyway; `KIND_WORDS` is the test.
- **The journal is the unit of state, and it's on disk.** `journals/<slug>/journal.json` is rewritten after every change (`save_journal()`), and the website calls `load_journal()` on every run, so a tab close costs nothing and two devices could share a folder. `list_journals()` gives the sidebar its one-line states. A second journal for the same activity gets `<slug>-2`.
- **Moments.** `start_moment()` snapshots the three cards and the order. `set_reflection()` saves as typed. `can_close()` encodes the rule: three recommended, two allowed with a confirmation, fewer not allowed. `close_moment()` makes one call with the three reflections and the kept queue, then applies in code: kept queued changes first (oldest first), then the model's stars and adds, within `MAX_SLOT_CHANGES`; the person's own move of the focus always wins over the model's suggestion; slots changed → `reorder()` and invitations for the new values; the next moment opens with `changed` and `note` in words; undecided or rolled-over queued changes carry into it.
- **Chat queues, never applies.** `queue_from_update()` validates a `<polygon_update>` (names must exist or be new, no catch-alls, no duplicates of something queued or denied this moment) and stores each item as pending with the model's one-line reason. `decide_queued()` keeps or denies; a kept `focus` applies immediately. The prompt is told what's queued and what was denied so it doesn't repeat itself. `j["denied"]` persists across moments.
- **The image is only the polygon.** Caption, info popover, cards, and the moment panel are page elements, so they can be read, folded and interacted with.
- **Every change is data.** Each moment stores its cards, order snapshot, reflections, queued changes with their outcomes, what was applied and the model's words for it, plus the close prompt and raw reply. The chat transcript stores which queued ids each reply produced.

### What the polygon encodes

- One vertex per value (10–12); neighbours are alike in what they ask of the person; concrete and open values are never adjacent to their own kind.
- The focus is rotated to the top, in bold. A ring marks values that have been on a card; ★ marks values that resonated; a renamed value shows the person's word.
- Solid arrows to the two neighbours, dashed arrows one step further, a shaded wedge for the first ring.

---

## Things to keep stable (ask Travis before changing)

- **The prompt text is Travis's wording.** `PROMPT_1_EXAMPLE`, `PROMPT_2_VALUES`, `PROMPT_3_POLYGON` are unchanged from his originals apart from the placeholder mapping and two typo fixes. Steer with the `*_FORMAT` blocks, the new prompts, or the code.
- **The tone is "and", not "instead of".** The tool never says improving is bad.
- **An invitation never names an outcome, a benefit or a payoff, never links back to the aspect as a means, and never shows its shape.** If invitations start reading like drills or carrying labels, the prompt is drifting.
- **Nothing on the polygon changes while a moment is open**, except a focus move the person makes (or keeps from chat). Chat queues; close applies.
- **At most two value slots change per moment**, the person's own focus move wins, and the page says what changed in words.
- **Reflections: three recommended, two allowed after a confirmation, fewer never.**
- **The journal lives on disk and is the only state.** Don't keep anything that matters in `st.session_state` beyond which journal is open.
- **The hidden steps stay independent calls**, including chat (one call per turn, rebuilt from the journal) and close (one call).
- **Rules live in code, not in the model**: the spread, the mixing, the slot limit, what can be replaced, what a queued change may do.

---

## Files

```
value_search.py            everything: prompts, backends, pipeline, moments, chat + queue, close, ordering, drawing, CLI, mock data
app.py                     the website (Streamlit); reloads the journal from disk on every run
test_value_search.py       pytest: helpers, spread, ordering (centering, concreteness, mixing), prompt-2 retry, the whole lifecycle
.streamlit/config.toml     keeps the website on localhost only
requirements.txt           openai (local-server client), matplotlib, python-dotenv, rich, streamlit>=1.45, pytest
env.example                copy to .env; backend, model names, local server URL, embedding model, order mode, journals folder
example_polygon_mock.png   a mock journal after one closed moment (a swap, a rename, a star, rings)
READING.md                 the sources, with citations, where each idea lives in the code, and how solid each part is
dialectical_search_spec_v3.md   the spec v3 was built from
dialectical_search_spec.md      v2's spec, as built
journals/                  created on first run; one folder per journal
  <slug>/
    journal.json           the whole journal: values, order, moments (cards, reflections, queue, what changed), chat, prompts
    journal.md             cards + message + moments, as Markdown
    polygon.png            the image (redrawn after every change)
    notes.md               researcher notes, if any were saved
```

Layout of `value_search.py`, top to bottom:
1. Constants (`REFLECTIONS_*`, `MAX_SLOT_CHANGES`, `SPREAD`), the opening question, Travis's prompts with their `*_FORMAT` blocks, then the new prompts (invitations, deepen, chat, close, reorder) with the comment block on where each idea comes from.
2. Backends: `ClaudeCodeBackend`, `LocalBackend`, `MockBackend`, `make_backend()`; each has `complete()` and `embed()`.
3. Helpers: parsing and matching; levels (`level_of`, `band`, `spread_problems`); polygon geometry (`hops_from`, `neighbours`, `suggested_kind`); plain-language (`plain`, `KIND_WORDS`); ordering (`embed_text`, `bow_embed`, `similarity_matrix`, `mixing_penalties`, `best_cycle`, `two_opt`, `order_by_embeddings`, `adjacent_same_band`).
4. The pipeline for opening a journal: `extract`, `run_prompt_1/2/3`, `run_invitations`, `new_journal`, `open_journal`.
5. Moments: `current_moment`, `start_moment`, `set_reflection`, `can_close`, `move_focus`, `deepen`; chat: `build_chat_prompt`, `queue_from_update`, `decide_queued`, `chat_turn`; close: `close_moment`, `_apply_*`, `reorder`.
6. Saving, loading, Markdown: `save_journal`, `load_journal`, `list_journals`, `save_notes`, `cards_markdown`, `moments_markdown`.
7. Drawing (`draw_polygon`, polygon only).
8. The CLI in `main()`, with `chat_loop()` for `--chat`.
9. Mock data.

---

## Setup and running

Tested on Python 3.13 with Streamlit 1.65.

The virtual environment lives at `~/.venvs/dtr`, outside the project. This project sits in `~/Documents`, which syncs to iCloud, and iCloud offloads files inside a `.venv` there, which makes Python hang for minutes while it re-downloads them. Don't put a venv inside the project folder.

```bash
python3 -m venv ~/.venvs/dtr
source ~/.venvs/dtr/bin/activate
pip install -r requirements.txt
cp env.example .env                # optional: default backend and model names
ollama pull nomic-embed-text       # optional: lets the local backend order the polygon by embeddings
```

**Website:** `streamlit run app.py`, then open http://localhost:8501. Pick Ollama, Claude, or Mock in the sidebar, and whether to order the polygon by embeddings or by the model. The sidebar lists every journal in `journals/` with its state; pick one to reopen it, or "Start something new". Researcher notes are in the sidebar too.

**Terminal:**

```bash
python value_search.py                          # Claude (default model: claude-sonnet-5-5)
python value_search.py --hidden-model claude-haiku-4-5-20251001   # cheaper hidden steps
python value_search.py --backend local          # local model via an OpenAI-compatible server
python value_search.py --backend mock --chat    # no model; then /reflect, /close, /focus, /keep, /deny, chat
python value_search.py --journal bouldering --backend mock --chat   # reopen a journal
python value_search.py --answer "I'm learning guitar and want faster fingerpicking" --no-open
```

**Claude without an API key.** The `claude` backend runs each prompt through the `claude` command (Claude Code), which uses the subscription you're logged into. It strips `ANTHROPIC_API_KEY` from the command's environment so a stray key is never billed, and it runs with no tools, a minimal system prompt, and an empty temp folder as its working directory. **Use it only for testing by yourself.** Anthropic doesn't allow serving other people through a personal plan, so participants should use Ollama. The command has no embeddings endpoint, so this backend always uses the model's order.

| Flag / env var | Meaning |
|---|---|
| `--backend` / `LLM_BACKEND` | `claude` (default), `local`, or `mock` |
| `--model` / `CLAUDE_MODEL` or `LOCAL_MODEL` | Model for the participant-facing steps (and hidden steps unless `--hidden-model`) |
| `--hidden-model` | Optional separate model for the structural steps and reordering |
| `--embed-model` / `EMBED_MODEL` | Embedding model on the local server (default `nomic-embed-text`) |
| `--order` / `ORDER_MODE` | `auto` (embeddings when the backend can embed, else the model), `embed`, or `model` |
| `--answer` | Skip the interactive prompt |
| `--journal` | Reopen a journal by folder name |
| `--out` / `JOURNALS_DIR` | Where journals live (default `journals/`) |
| `--no-open` | Don't auto-open the image |
| `--chat` | Keep going in the terminal |
| `LOCAL_BASE_URL`, `LOCAL_API_KEY` | The local server's URL and key (if it needs one) |

**Local models.** Start the server first (`ollama serve`, or LM Studio's local server). The chat model name must match what the server lists. `LocalBackend` sends `reasoning_effort="none"` to turn off Qwen3's thinking. If the embedding model isn't available, the backend prints a warning and the polygon uses the model's order.

---

## Testing and checking changes

- **`pytest -q` runs 36 tests with no model**: helpers, `is_vague`, `plain`, the spread rules, the ordering (a ring comes back in ring order; 2-opt uncrosses a bad tour; centering and concreteness removal; the mixing rule keeps near-identical skills apart), the prompt-2 retry, and the lifecycle: open, reflections gating close, chat queues and never applies, keep/deny and focus-now, close applies kept changes and the reflections, the person's move wins, the two-slot limit and rollover, protected values, reload and listing.
- **`--backend mock` runs the whole flow with no model.** `MOCK_REPLIES` is keyed by step; `values`, `invite`, `reorder`, `chat` and `close` are built from the prompt so they work as the value set changes. The mock chat picks a reply from what the person said ("teach" → a queued add; "resonat" → a queued star; "focus on" → a queued focus; "call it" → a queued rename; "once I'm good" → the pushback). The mock close stars any card whose reflection says liked/loved/resonat/more of, and moves the focus to the neighbour with the longest reflection when it's allowed to.
- **The website can be driven headlessly** with Streamlit's `AppTest`: set the first sidebar radio to the mock, type into the text area, click Search, then use `chat_input`, the `Keep`/`Deny`/`Save reflection`/`Close moment N` buttons, and the sidebar radio of journals. The segmented control isn't scriptable; set `st.session_state["pending_focus"]` and run again to simulate a move.
- **After any drawing change, open the image.** It's only the polygon now; check label collisions, rings, stars, and a long user word.
- **To check prompt changes, read the filled-in prompts in `journal.json`** (`prompts`, `moments[*].prompt`). Watch for invitations drifting toward drills or carrying shape labels.

---

## Glossary

| Term | Meaning in this code |
|---|---|
| journal | One person's history with one activity: the dict in `journal.json` |
| moment | A stretch of real time: three cards, the person's reflections, and what changed at close |
| cards | The three values a moment is about: the focus, then the two beside it |
| reflection | What the person wrote on a card after trying it; three recommended, two allowed |
| close | The one call that reads the reflections and the kept queue; the only time slots change |
| queued change | Something chat proposed for the polygon: `star`, `add`, `rename`, `focus`; pending → kept/denied → applied/rolled |
| slot change | A value replaced or appended; at most two per moment |
| value | `name`, `description`, `relation`, `level` (1–5), `inside`; plus `invitations`, `find`, `near`, `more`, `user_name` |
| level / band | How concrete a value is; `low` (1–2), `mid` (3), `high` (4–5); the spread is 2–3 / 6–8 / 1–2 |
| inside | What the person attends to while the value is in play; what gets embedded |
| invitation / kind | A plain sentence to try next time; its internal shape (inversion, constraint, attention, stance) |
| find / near | "People who've done this for years often say…" (a proleptic reason) / how a neighbour sits beside the focus |
| focus / current vertex | The value at the top of the polygon; the person moves it, or the model suggests at close |
| explored / starred | Values that have been on a card (ring) / that resonated (★) |
| order_model / order_embed / order_mode | The two orderings and which is in use |

---

## Known limitations

- **The ordering is only as good as the embeddings and the `inside` sentences.** `nomic-embed-text` is decent; the mock's bag of words is not meant to be. Whether shooting really lands near bodily awareness is something to eyeball on real runs.
- **Invitations can drift toward drills** with smaller models; the only real check is reading them.
- **The polygon is a PNG**, and focus moves go through the menu bar rather than the picture.
- **The far-side question fires once per journal**, which may be too rare over many weeks.
- **Rolled-over slot changes aren't announced at keep time.** If three adds are kept in one moment, the third quietly waits for the next.
- **No evaluation yet.** The journals are the data; nothing reads them back for a verdict.

---

## Roadmap

1. **Run real journals.** Basketball (the original case) and two others, on Ollama, over a few weeks each. Read the invitations against spec v3 §9; keep notes in `notes.md`.
2. **Grounding by search.** For a value on a card, find first-person accounts of people who found more in the activity than their first goal, and let "what people find there" quote them instead of guessing. The journals will show which values people actually explore, so the search can start there.
3. **A clickable SVG polygon** to replace the PNG and the menu bar.
4. **Fine-tuning data.** Turn journals (invitations → reflections → close; chat → queued → kept/denied) into multi-turn examples. Kept changes and starred values are cheap labels.
5. **Evaluation.** Before and after a few moments, ask the person what they value in the activity and count the distinct values they name; compare the embedding order to a human ordering.
6. **Cleanups.** Split `value_search.py` into modules (`prompts.py`, `backends.py`, `pipeline.py`, `moments.py`, `draw.py`, `mock.py`); it is about 1,900 lines now.

---

## Background reading

See `READING.md`. The short version: Brewer, *The Retrieval of Ethics* (2009); MacIntyre, *After Virtue* (1981), ch. 14; Callard, *Aspiration* (2018); Nguyen, "Value Capture" (2024), *Games: Agency as Art* (2020), *The Score* (2026); Murdoch, *The Sovereignty of Good* (1970); Newell (1986) and Davids, Button & Bennett (2008) on the constraints-led approach; Gibson (1979), Fajen, Riley & Turvey (2009) and Mann et al. (2007) on perceptual attunement (Wulf 2013 on attentional focus is kept only as a caution, with McKay et al. 2024); Côté (1999, 2007, 2009) on deliberate play; Ryan & Deci (2000, 2017) on self-determination theory.
