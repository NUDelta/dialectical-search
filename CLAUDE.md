# Dialectical Activity Value Search (v2)

A small prototype. Someone names an activity they're getting into and one thing they want to get better at. They get back:

1. **A value polygon:** a picture of the other things the activity offers, arranged so the closest next steps sit right beside where they are now.
2. **Invitation cards** for their focus, the two values next to it, and the two further around. Each card holds an *invitation* (something to begin at the next session that can't be finished), a tentative name for the value it points at, a sentence on what long-time practitioners tend to find there, and a box for the person's own word for it once they've been there.
3. **A short message** that takes the stated goal seriously and then says why there's more here.
4. **Ways to keep going:** look closer at any vertex (the focus moves there), and a chat that pushes back when it should and updates the polygon when the person says what resonates.

This is still a sketch, built to test whether the idea works. The rest of this file explains why it exists, how it works, which design choices matter, and what to build next. It's written so that someone (or Claude Code) can pick up the project without any other context. `READING.md` has the sources behind the design, with citations. `dialectical_search_spec.md` is the spec v2 was built from, with what changed during the build.

---

## Why this exists

### The problem: activities get flattened into one metric

People starting a hobby usually describe it as one measurable goal: *bench 225*, *stronger fingers for crimps*, *make more shots so people pass to me*. Search engines and chatbots answer that question as asked. You get a training program, some drills, a list of tips. That's useful. But it quietly accepts a **consequentialist** picture of the activity, where the activity is only a way to produce an outcome. C. Thi Nguyen calls the general version of this *value capture*: a simple external measure is clear and easy to act on, so it comes to stand in for the richer thing you cared about.

The bet behind this project is that activities matter mostly because they **expand a person's sense of what's valuable**, not only because of what they produce. A climber who only chases finger strength misses a lot: reading a problem, moving well on easy climbs, the community that forms around a spray wall, the courage of committing to a scary move. Those goods are part of what climbing *is*. A beginner usually can't see them yet, and a goal-shaped question won't surface them.

### The ideas behind it

- **Brewer's dialectical activities.** Talbot Brewer (*The Retrieval of Ethics*, 2009) describes activities whose value can't be fully grasped at the start; it becomes clearer through engagement, and each round brings more of it into view. He also criticizes *propositionalism*, the view that every desire is a desire *that* some state of affairs come about. "I want to get better at X" is a classic propositional desire. The tool doesn't talk anyone out of it. It gives them a hint of the other goods so their appreciation has room to grow.
- **MacIntyre's internal goods.** Goods internal to a practice can only be recognized by someone who has taken part in it (*After Virtue*, ch. 14). That's why "joy and fun" failed as a vertex in the basketball run: the app named a good the person had no experience to recognize, so the name was empty. Every value name in v2 is therefore treated as tentative, and the person can replace it with their own word.
- **Callard's proleptic reasons.** Agnes Callard (*Aspiration*, 2018) asks how it can be rational to work toward caring about something when the reason to do so is only available to the person you'll become. Her answer: aspirants act on *proleptic reasons*, provisional reasons they expect to understand later, and they change by working to see the world differently and by modelling themselves on who they're trying to be. This names what the tool does. It can't hand people values. It can give them proleptic reasons and ways of working to see differently.
- **Invitations, not steps.** A step ("play one game where you only rebound") has a completion condition and a payoff, and both pull the person back into treating the activity as a means. An *invitation* has no completion condition: it can be done shallowly or deeply, it can't be finished, and doing it more shows more. The four kinds come from four literatures: *inversion* (Nguyen's striving play), *constraint* (the constraints-led approach to skill learning), *attention* (Murdoch and Weil), *stance* (Callard's self-modelling). See `READING.md`.

### What the tool does about it

- **It starts from the person's actual goal.** Wanting to improve is legitimate. The message's first section is how to pursue that goal well over the long term, and the focus vertex's invitation is an *inversion*: keep the goal, hold it differently for a session.
- **Then it widens the frame, one vertex at a time.** Values are placed so that each one sits next to the two values most similar to it. The person's focus is at the top. The two neighbours get *constraint* and *attention* invitations, which are concrete enough to try next session; the far side gets *stance* invitations, since those values need a borrowed vantage. Neighbours are close to what they already care about, so they're reachable and believable. The far side shows how much more there is.
- **The name comes after the experience.** Each card says what people tend to find there, offered as a provisional reason rather than a promise, and asks for the person's own word once they've tried it. Over time the polygon becomes their vocabulary for the activity rather than the model's.
- **It keeps going.** Picking a vertex rotates the polygon to it and writes two more invitations. The chat finds experiences in the activity that match what the person says, questions "I'll enjoy it once I'm good" with a concrete counterexample, asks once about the far side, and updates the polygon (stars, swaps, renames) when the person signals something.
- **A search, not an answer.** The longer-term idea is a kind of search engine for activities: instead of a quick answer to "how to bench 225," a short search or conversation that helps someone understand the activity more deeply and find value in it beyond the concrete goal.

### Where this is headed

The longer-term plan is to fine-tune a model on multi-turn examples in which the assistant gets to know the person over a longer conversation and supports the activity's flourishing in their life. v2 is the first multi-turn version. Everything that happens in a session is logged as turns in `runs/*/session.json`, and the researcher's notes on the run sit next to it in `notes.md` (see the roadmap).

---

## What the participant experiences

1. They're asked: *"Tell me about an activity or hobby you are newly exploring and/or are interested in and what you want to get better at in that activity."*
2. They answer in their own words.
3. If the activity or the goal is missing from the answer, the app asks one short follow-up for whatever is missing.
4. A brief "thinking" line appears while the hidden steps run.
5. They get the polygon, the cards (focus, next to you ×2, further around ×2, folded), a row of pills to look closer at any value, the message, and a chat box.
6. Picking a value moves the focus there, draws a ring on that vertex, and shows a focused message above the first one. Saying what resonates in the chat stars a vertex; naming something not on the polygon can swap a vertex in; giving their own word for a value relabels it.

The participant never sees the intermediate prompts, the generated example, or the raw list of values. They only see what ends up on the polygon, in the cards, in the messages and in the chat.

---

## How it works

```
participant ── answers the opening question
                    │
   hidden 0  EXTRACT ─────────► activity, aspect
   hidden 1  PROMPT 1 ────────► example            (one sentence, kept as a variable)
   hidden 2  PROMPT 2 ────────► values [10-12]     (JSON: name, description, relation; re-asked once if any are catch-alls)
             ORDER ───────────► embedding order    (local/mock backends; greedy + 2-opt on cosine similarity)
   hidden 3  PROMPT 3 ────────► model order + current vertex + message
   hidden 4  INVITATIONS ─────► one per value      (JSON: value, kind, invitation, find, near)
                    │
participant ◄── polygon.png + cards + message        (the run is saved to runs/<timestamp>-<activity>/)
                    │
   each later interaction is one more stateless call that reads the saved run:
   DEEPEN     pick a vertex ─► two more invitations for it + a focused message; focus moves there
   CHAT       one turn ──────► reply + optional <polygon_update> (star / add / rename / current_vertex)
   REORDER    after a swap, when ordering by the model (embeddings re-run otherwise)
```

| Step | Function | Inputs | Output | Model |
|---|---|---|---|---|
| hidden 0 | `extract()` | participant's answer | `activity`, `aspect` | hidden |
| hidden 1 | `run_prompt_1()` | activity, aspect | `example` | hidden |
| hidden 2 | `run_prompt_2()` | activity, aspect | `values` (list of dicts) | hidden |
| order | `order_by_embeddings()` | values | `order_embed`, similarity scores | hidden (embeddings) |
| hidden 3 | `run_prompt_3()` | activity, aspect, example, values | `order_model`, `current_vertex`, `message` | final |
| hidden 4 | `run_invitations()` | values with hops from the focus | `invitations`, `find`, `near` on each value | final |
| draw | `draw_polygon()` | values, order, current vertex, explored, starred | `polygon.png` | none |
| deepen | `deepen()` | the run, a value name | invitations + focused message | final |
| chat | `chat_turn()` | the run, the person's text | reply, applied update | final |
| reorder | `reorder()` | the run | new `order` | hidden (embeddings or model) |

Each step is a **separate, stateless call** with no shared chat history. Data moves forward only through the **run dict**: one JSON-serializable dictionary that is the whole state of a session (`new_run()` lists its keys). It's what `session.json` holds, what the website keeps in `st.session_state`, and what every later step reads and updates in place before `save_run()` redraws the polygon and rewrites the files. The first search can use a cheaper model for the structural steps (`--hidden-model`) and a stronger one for everything the participant reads.

---

## Design decisions and why

Carried over from v1:

- **Two variables for all placeholders.** Travis's prompts used many phrasings for the same slot (`{the activity}`, `{an activity}`, `{that one aspect}`…). These all map to `{activity}` or `{aspect}`. The extract step returns phrases that already fit the sentence "get better at ___ in ___", so the grammar stays right for almost any answer.
- **`fill()` instead of real f-strings.** The prompts contain JSON examples with braces. `fill()` replaces only the variables it's given and leaves every other brace alone.
- **Model-filled slots use square brackets.** `[other aspects of {activity}]` in prompt 1 is for the *model* to fill, not Python.
- **The example is normalized so prompt 3 reads naturally** (`tidy_example()`).
- **Format blocks are separate from the prompts.** Each `*_FORMAT` constant is appended after the prompt it belongs to. In v2 the format blocks also carry the behavioural steering (the catch-all ban, the message outline), so the prompt text itself stays Travis's.
- **The model doesn't draw the image.** Prompt 3 returns an *ordering*; the code draws the polygon.
- **Defensive parsing.** `parse_json()` strips `<think>` blocks and finds the first JSON value; `ask_json()` retries once; `match_name()` fuzzy-matches names; `repair_order()` guarantees every value appears exactly once; `tag()` tolerates a missing closing tag.

New in v2:

- **Catch-all values are banned twice.** `PROMPT_2_FORMAT` tells the model not to use them; `is_vague()` catches the ones that slip through (a name is vague when every content word in it is one of `VAGUE_WORDS`), and `run_prompt_2()` asks once more naming the rejects. Leftovers are dropped if at least 8 values remain. The chat's `add` goes through the same filter.
- **The polygon can be ordered by embeddings.** `order_by_embeddings()` embeds `name: description relation` for each value (Ollama: `nomic-embed-text`; the mock uses a bag of words), builds a cosine matrix, and `best_cycle()` runs greedy nearest-neighbour from every start with 2-opt polishing. Twelve items make this instant. Both orders and their summed neighbour similarity are logged (`order_model`, `order_embed`, `similarity`) so they can be compared. The `claude` command can't embed, so that backend uses the model's order.
- **The message is order-independent.** v1's message described the neighbours, which went wrong whenever the drawn order differed from the model's. In v2 the message covers only the goal and why there's more; everything about specific neighbours lives on the cards, which are generated *after* the order is final. The message and the picture can't disagree.
- **Invitation kinds are assigned by distance.** `suggested_kind()`: hops 0 → inversion; hops 1–2 → constraint (clockwise side) or attention (the other side); further → stance. The model may deviate if a kind clearly fits better. On `deepen()` the model is told which kinds the vertex already has, so it adds new ones.
- **"Your word for it" replaces the label, and the original stays recorded.** `rename_value()` sets `user_name`; `display_name()` is used everywhere the person sees the value; `name` stays the key for matching, and the picture shows "was: …" in the side panel. The chat prompt passes the person's words back to the model.
- **Rules on polygon updates are enforced in code, not by the model.** `apply_polygon_update()`: stars and renames only for existing values; at most 2 adds per turn, each replacing an existing value unless the polygon has fewer than 12 vertices (then it's appended); the focus, starred and renamed values can't be replaced; new values can't be catch-alls or duplicates; moving the focus counts as exploring it. After a swap the polygon is re-ordered and the new values get invitations.
- **Every change is a turn.** `log_turn()` appends `{time, type, ...}` to `run["turns"]` (`search`, `deepen`, `chat`, `swap`, `rename`) and `save_run()` rewrites `session.json` after each one. The chat transcript (`run["chat"]`) and focused messages (`run["focused"]`) are kept in full. This is the raw material for the fine-tuning data in the roadmap.
- **Researcher notes sit next to the run.** `save_notes()` writes `notes.md` into the run folder, so the researcher's observations and the user's session are in the same place.
- **The website builds the backend lazily and keeps it.** The page opens even if a client library is missing, and the mock backend can cycle its canned chat replies.

### What the polygon encodes

- **Vertices.** One vertex per value, so a polygon with N sides has N vertices.
- **Adjacency.** Neighbouring vertices are the most similar values, by embeddings or by the model.
- **Placement.** The focus is rotated to the top, in bold. There's no "you are here" label any more; the person knows what they asked about.
- **Colour by distance.** A single blue ramp by the number of steps from the focus: darkest for the focus, then the two neighbours, then the next two. Anything further away is grey.
- **Arrows and wedge.** Solid arrows to the two neighbours, dashed arrows one step further, a shaded wedge for the first ring to explore.
- **Rings and stars.** A ring around a vertex the person has looked closer at (`explored`); a ★ before a value the person said resonates (`starred`). A relabelled vertex shows the person's word.
- **Side panel.** The focus and its two neighbours (left of the picture first), each with its description and first invitation, then the names of the next two.

---

## Things to keep stable (ask Travis before changing)

- **The prompt text is Travis's wording.** This covers `PROMPT_1_EXAMPLE`, `PROMPT_2_VALUES`, and `PROMPT_3_POLYGON`. The only changes from his originals are the placeholder mapping and two typo fixes (focues → focuses, inconceved → unconceived). To change model behaviour, edit the `*_FORMAT` blocks, the new prompts (`PROMPT_INVITATIONS`, `PROMPT_DEEPEN`, `PROMPT_CHAT`, `PROMPT_REORDER`), or the code. Don't reword his prompts without asking. (The optional one-sentence edit in spec §1c was *not* applied.)
- **The tone is "and", not "instead of".** The tool never says improving is bad. The message addresses the stated goal first, and the focus invitation keeps the goal.
- **An invitation never names an outcome, a benefit or a payoff, and never connects a value back to the aspect as a means.** That's the whole difference between an invitation and a step. If invitations start reading like drills, the prompt is drifting.
- **Value names are tentative and the person's word wins.** Don't remove the rename path or make the model's label the displayed one again.
- **The participant sees only the opening question, any follow-up questions, the polygon, the cards, the messages and the chat.** Intermediate outputs stay hidden.
- **The polygon has exactly as many vertices as there are values (10–12).** Adjacency means similarity, and the focus sits at the top.
- **The hidden steps stay independent calls.** Don't merge them into one conversation. The chat is also one stateless call per turn, rebuilt from the run dict.
- **Rules on the polygon live in code.** The model proposes updates; `apply_polygon_update()` decides.

---

## Files

```
value_search.py          everything: prompts, backends, pipeline, deepen/chat/rename, ordering, drawing, CLI, mock data
app.py                   the website (Streamlit); reuses value_search.py via run_search(), deepen(), chat_turn(), rename_value()
test_value_search.py     pytest: helpers, ordering, the update rules, and the whole flow on the mock backend
.streamlit/config.toml   keeps the website on localhost only
requirements.txt         openai (local-server client), matplotlib, python-dotenv, rich, streamlit>=1.40, pytest
env.example              copy to .env; backend, model names, local server URL, embedding model, order mode
example_polygon_mock.png what a run looks like after a swap, a star, a ring and a rename (mock data: bouldering)
READING.md               the sources behind the design, with citations and where each idea lives in the code
dialectical_search_spec.md   the spec v2 was built from, with the changes made during the build
runs/                    created on first run; one folder per run
  <timestamp>-<activity>/
    polygon.png          the image the participant sees (redrawn after every change)
    message.md           cards + focused messages + message, as Markdown
    session.json         the whole run dict: answer, values, both orders, invitations, chat, turns, filled-in prompts
    notes.md             researcher notes, if any were saved
```

Layout of `value_search.py`, top to bottom:
1. Opening question and the prompts: Travis's three with their `*_FORMAT` blocks, then the v2 prompts (invitations, deepen, chat, reorder) with the comment block that says where each idea comes from.
2. Backends: `ClaudeCodeBackend`, `LocalBackend`, `MockBackend`, and `make_backend()`. Each has `complete()` and `embed()`.
3. Helpers: parsing, matching, vague-value check, polygon geometry (`hops_from`, `neighbours`, `suggested_kind`), ordering (`bow_embed`, `cosine_matrix`, `best_cycle`, `two_opt`, `order_by_embeddings`).
4. The pipeline for the first search: `extract`, `run_prompt_1/2/3`, `run_invitations`, `new_run`, `run_search`.
5. After the result: `log_turn`, `rename_value`, `deepen`, `build_chat_prompt`, `apply_polygon_update`, `reorder`, `chat_turn`.
6. Saving, loading, Markdown rendering: `save_run`, `load_run`, `list_runs`, `save_notes`, `cards_markdown`, `message_markdown`.
7. The drawing code.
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

**Website:** `streamlit run app.py`, then open http://localhost:8501. Pick Ollama, Claude, or Mock in the sidebar, and whether to order the polygon by embeddings or by the model. The website uses one model for all steps. The sidebar can also reopen any past run from `runs/`, and holds the researcher-notes box.

**Terminal:**

```bash
python value_search.py                          # Claude (default model: claude-sonnet-5-5)
python value_search.py --hidden-model claude-haiku-4-5-20251001   # cheaper hidden steps
python value_search.py --backend local          # local model via an OpenAI-compatible server
python value_search.py --backend mock           # no model; canned replies
python value_search.py --backend mock --chat    # ...and keep going: /pick <value>, /word <value> = <word>, chat
python value_search.py --answer "I'm learning guitar and want faster fingerpicking"   # skip typing
python value_search.py --order model --out somewhere_else --no-open
```

**Claude without an API key.** The `claude` backend runs each prompt through the `claude` command (Claude Code), which uses the subscription you're logged into, so it needs Claude Code installed and logged in. It strips `ANTHROPIC_API_KEY` from the command's environment so a stray key is never billed, and it runs with no tools, a minimal system prompt, and an empty temp folder as its working directory, so each call stays independent and doesn't read this project's CLAUDE.md. **Use it only for testing by yourself.** Anthropic doesn't allow serving other people through a personal plan, so participants should use Ollama. The command has no embeddings endpoint, so this backend always uses the model's order.

| Flag / env var | Meaning |
|---|---|
| `--backend` / `LLM_BACKEND` | `claude` (default), `local`, or `mock` |
| `--model` / `CLAUDE_MODEL` or `LOCAL_MODEL` | Model for the participant-facing steps. Also used for the hidden steps unless `--hidden-model` is set. |
| `--hidden-model` | Optional separate model for hidden steps 0–2 and reordering |
| `--embed-model` / `EMBED_MODEL` | Embedding model on the local server (default `nomic-embed-text`) |
| `--order` / `ORDER_MODE` | `auto` (embeddings when the backend can embed, else the model), `embed`, or `model` |
| `--answer` | Skip the interactive prompt |
| `--out` / `RUNS_DIR` | Where run folders go (default `runs/`) |
| `--no-open` | Don't auto-open the image |
| `--chat` | After the result, keep going in the terminal |
| `LOCAL_BASE_URL` | Ollama `http://localhost:11434/v1` (default) or LM Studio `http://localhost:1234/v1` |
| `LOCAL_API_KEY` | Only if your local server requires one (default: a dummy value) |

**Local models.** Start the server first (`ollama serve`, or LM Studio's local server). The chat model name must match exactly what the server lists, e.g. in `ollama list`. `LocalBackend` sends `reasoning_effort="none"` to turn off Qwen3's thinking. If any `<think>` blocks still appear, `strip_thinking()` removes them. If the embedding model isn't available, the backend prints a warning and the polygon uses the model's order.

---

## Testing and checking changes

- **`pytest -q` runs 31 tests with no model.** They cover the helpers, `is_vague`, the ordering (a ring of points comes back in ring order; 2-opt uncrosses a bad tour), the prompt-2 retry, and the whole flow on the mock backend: search, deepen, chat with a star + swap + rename, the protection rules, appending when there's room, rename and reload, reorder by model.
- **`--backend mock` runs the whole flow with no model.** `MOCK_REPLIES` is keyed by step name (`extract`, `example`, `values`, `polygon`, `deepen`, `chat`); `invite` and `reorder` replies are built from the prompt so they work after swaps, and the chat reply is chosen from what the person said ("resonat" or "beta" → the update reply; "once I'm good" → the pushback). If you change a `*_FORMAT` block or a parser, update the matching mock reply so the mock run still exercises the real parsing.
- **The website can be driven headlessly** with Streamlit's `AppTest` (`from streamlit.testing.v1 import AppTest`): set the sidebar radio to the mock, type into the text area, click Search, then use `chat_input`. Pills aren't scriptable there; set `st.session_state["pending_pick"]` and run again to simulate a pick.
- **After any drawing change, open the image and look at it.** Check label collisions (long names, 12 vertices, a long user word), odd vertex counts (11 works), the ring and star, and side-panel overflow when descriptions and invitations are long.
- **To check prompt changes, read the filled-in prompts in `session.json`** (`prompts`, and `turns[*].prompt` for deepen). That's how you can see whether the grammar still reads right after substitution, and whether the invitations are drifting toward drills.

---

## Glossary

| Term | Meaning in this code |
|---|---|
| activity | The hobby, as a phrase that fits "…get better at X in ___" (e.g. "bouldering") |
| aspect | The one thing they want to improve, as a phrase that fits "…get better at ___…" (e.g. "grip strength") |
| example | Prompt 1's sentence: "if my friend focuses too hard on {aspect}, they will miss out on things like…" |
| value | One item from prompt 2: `name` (2–4 words), `description`, `relation`; plus, in v2, `invitations`, `find`, `near`, and optionally `user_name` |
| invitation | Something to begin at the next session that can't be finished and names no outcome; has a `kind` |
| kind | `inversion`, `constraint`, `attention`, or `stance`; see the comment block above `PROMPT_INVITATIONS` |
| find | One sentence on what long-time practitioners tend to find in a value, written as a proleptic reason |
| near | For hops 1–2 only: how the value sits beside the focus, as a neighbour rather than a means |
| user word | The person's own name for a value (`user_name`), shown everywhere in place of the model's label |
| order | The values in sequence around the polygon; neighbours are the most similar values |
| order_model / order_embed | The order prompt 3 returned / the order from embeddings; `order` is whichever is in use (`order_mode`) |
| current vertex | The value the participant is focused on now, drawn at the top |
| hops | Number of steps around the polygon from the focus, which sets colour, emphasis and the suggested kind |
| explored | Vertices the person has looked closer at (ring) |
| starred | Vertices the person said resonate (★) |
| run | The dict that holds a whole session; `session.json` on disk |
| turn | One logged change to the run: `search`, `deepen`, `chat`, `swap`, `rename` |
| hidden / final model | The model(s) for the structural steps / everything the participant reads |

---

## Known limitations

- **Embedding order is only as good as the embeddings.** `nomic-embed-text` is decent; the mock's bag of words is not meant to be. Nothing yet checks the two orders against a human judgement.
- **Invitations can drift toward drills** with smaller models. The prompts say "no outcome, no payoff" several ways, but the only real check is reading them.
- **The website is local only.** `app.py` runs on your own machine; it isn't deployed anywhere.
- **The polygon is a PNG.** Picking a vertex goes through the pills under it, not the picture.
- **Label layout is basic.** Very long value names, 12 crowded vertices, or a long user word can collide.
- **Small local models sometimes return broken JSON.** Each JSON step retries once; prompt 3's layout falls back to prompt-2 order; a bad `<polygon_update>` is ignored and the reply is still shown.
- **There's no evaluation yet.** We don't know whether a run actually expands anyone's conception of value.

---

## Roadmap (roughly in priority order)

1. **Run it on real activities and read the invitations.** Basketball (the original case), guitar, running, with both backends. The checklist in the spec (§9) is the pass/fail. Keep notes in `notes.md` per run.
2. **Grounding by search.** Use the polygon as a search heuristic: for a value the person picks, find articles or first-person accounts of people who found more in the activity than their first goal, and let the deepen step quote from them. The `turns` log will show which values people actually pick, so the search can start there.
3. **A clickable SVG polygon** to replace the PNG and the pills.
4. **Collect data for fine-tuning.** Turn `session.json` (answer → values → invitations → chat turns → updates) into multi-turn examples. Starred and renamed values are a cheap signal of which examples were good.
5. **Evaluation.** Before and after, ask the participant what they value in the activity and count the distinct values they name; track which vertices they go on to explore; compare the embedding order to a human ordering.
6. **Cleanups.** Split `value_search.py` into modules (`prompts.py`, `backends.py`, `pipeline.py`, `draw.py`, `mock.py`) once it grows further; it's at about 1,400 lines now, a third of which is prompts and mock data.

---

## Background reading

See `READING.md` for the full annotated list. The short version: Brewer, *The Retrieval of Ethics* (2009); MacIntyre, *After Virtue* (1981), ch. 14; Callard, *Aspiration* (2018); Nguyen, "Value Capture" (2024), *Games: Agency as Art* (2020) and *The Score* (2026); Murdoch, *The Sovereignty of Good* (1970); Newell (1986) and Davids, Button & Bennett (2008) on the constraints-led approach.
