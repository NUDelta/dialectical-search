# Dialectical Activity Value Search

A small prototype. Someone names an activity they're getting into and one thing they want to get better at. They get back two things:

1. **A message** that takes that goal seriously and then widens the frame.
2. **A value polygon:** a picture of the other things the activity offers, arranged so the closest next steps sit right beside where they are now.

This is a rough sketch, built to test whether the idea works. It is not a finished app. The rest of this file explains why it exists, how it works, which design choices matter, and what to build next. It's written so that someone (or Claude Code) can pick up the project without any other context.

---

## Why this exists

### The problem: activities get flattened into one metric

People starting a hobby usually describe it as one measurable goal: *bench 225*, *stronger fingers for crimps*, *faster fingerpicking*. Search engines and chatbots answer that question as asked. You get a training program, some drills, a list of tips. That's useful. But it quietly accepts a **consequentialist** picture of the activity, where the activity is only a way to produce an outcome.

The bet behind this project is that activities matter mostly because they **expand a person's sense of what's valuable**, not only because of what they produce. A climber who only chases finger strength misses a lot: reading a problem, moving well on easy climbs, the community that forms around a spray wall, the courage of committing to a scary move. Those goods are part of what climbing *is*. A beginner usually can't see them yet, and a goal-shaped question won't surface them.

### The idea behind it: Brewer's dialectical activities

The framing comes from Talbot Brewer's *The Retrieval of Ethics* (Oxford University Press, 2009). Brewer describes **dialectical activities**: activities whose value can't be fully grasped at the start. Their value becomes clearer through engagement, and each round of doing the activity brings more of it into view (he calls this their "self-unveiling" character). His examples include conversation, friendship, inquiry, and making or appreciating art. Many hobbies work this way too.

Brewer also criticizes **propositionalism**: the view that every desire is a desire *that* some state of affairs come about. On his view, the desire behind a dialectical activity is better understood as appreciating the activity as good and trying to understand it better. "I want to get better at X" is a classic propositional desire. This tool doesn't try to talk anyone out of it. It tries to give them a hint of the other goods the activity holds, so that their appreciation has room to grow.

### What the tool does about it

- **It starts from the person's actual goal.** Wanting to improve is legitimate. The first thing the message does is explain how to pursue that goal well over the long term.
- **Then it widens the frame.** The message describes the benefits of a broader conception of value in the activity. It then gives concrete things to *do or think about*, not just a list of abstract values.
- **The polygon makes the next step small.** Values are placed so that each one sits next to the two values most similar to it. The person's current focus is "you are here" at the top. The suggestion is to explore the two neighbouring vertices first, then keep moving around. Neighbours are close to what they already care about, so they're reachable and believable. The far side of the polygon shows how much more there is. The point is a gradual expansion from where the person already is, not a lecture.
- **A search, not an answer.** The longer-term idea is a kind of search engine for activities. Instead of a Google-style quick answer ("how to bench 225"), it runs a short search or conversation that helps someone understand the activity more deeply and find value in it beyond the concrete goal.

### Where this is headed

The longer-term plan is to fine-tune a model on multi-turn chat examples, in which the assistant gets to know the person over a longer conversation and supports the activity's flourishing in their life. This prototype is the single-turn version of that. The logs it saves in `runs/*/session.json` are a start on collecting examples (see the roadmap).

---

## What the participant experiences

1. They're asked: *"Tell me about an activity or hobby you are newly exploring and/or are interested in and what you want to get better at in that activity."*
2. They answer in their own words.
3. If the activity or the goal is missing from the answer, the app asks one short follow-up for whatever is missing.
4. A brief "thinking" line appears while the hidden steps run.
5. They get the message (Markdown, printed in the terminal) and `polygon.png`, which opens automatically.

The participant never sees the intermediate prompts, the generated example, or the raw list of values. They only see what ends up in the message and on the polygon.

---

## How it works

```
participant ── answers the opening question
                    │
   hidden 0  EXTRACT ─────────► activity, aspect
   hidden 1  PROMPT 1 ────────► example          (one sentence, kept as a variable)
   hidden 2  PROMPT 2 ────────► values [10-12]   (JSON: name, description, relation)
   hidden 3  PROMPT 3 ────────► polygon order + current vertex + message
                    │
participant ◄── message + polygon.png (drawn locally with matplotlib)
```

| Step | Function | Inputs | Output | Model |
|---|---|---|---|---|
| hidden 0 | `extract()` | participant's answer | `activity`, `aspect` | hidden |
| hidden 1 | `run_prompt_1()` | activity, aspect | `example` | hidden |
| hidden 2 | `run_prompt_2()` | activity, aspect | `values` (list of dicts) | hidden |
| hidden 3 | `run_prompt_3()` | activity, aspect, example, values | `order`, `current_vertex`, `message` | final |
| draw | `draw_polygon()` | values, order, current vertex | `polygon.png` | none |

Each hidden step is a **separate, stateless API call** with no shared chat history. In effect, each prompt runs as its own agent. Data moves forward only through the Python variables in `main()`. The final step can run on a different model from the hidden steps (`--model` vs `--hidden-model`). That lets the cheap structural steps use a fast model while the participant-facing message uses a stronger one.

---

## Design decisions and why

- **Two variables for all placeholders.** The original prompts used many phrasings for the same slot (`{the activity}`, `{an activity}`, `{that one aspect}`…). These all map to `{activity}` or `{aspect}`. Rather than rewriting each sentence's grammar on every run, the extract step returns phrases that already fit the sentence "get better at ___ in ___". This keeps the prompts readable and the grammar right for almost any answer.
- **`fill()` instead of real f-strings.** The prompts contain JSON examples with braces. `fill()` replaces only the variables it's given and leaves every other brace alone, so nothing needs escaping.
- **Model-filled slots use square brackets.** Example: `[other aspects of {activity}]` in prompt 1 is for the *model* to fill, not Python.
- **The example is normalized so prompt 3 reads naturally.** `tidy_example()` changes "that person" to "my friend", lowercases the opening "If", and adds a period. Prompt 3 can then say "For example, if my friend focuses too hard on…".
- **Format blocks are separate from the prompts.** Each `*_FORMAT` constant is appended after the prompt it belongs to. It only tells the model how to package its answer: JSON for prompt 2, and `<polygon>` and `<message>` tags for prompt 3. This keeps the prompts' substance separate from what the code needs in order to parse the reply.
- **The model doesn't draw the image.** A language model can't return an image through this API. Prompt 3 returns the *ordering*, and the code draws the polygon. This also makes the picture consistent from run to run.
- **Prompts are in the author's voice, the message is to the participant.** The prompts are written about "a friend". Prompt 3's format block asks for the message in the second person, so the participant reads it as addressed to them.
- **Defensive parsing.** Models sometimes return extra text or slightly wrong names. The code handles this in several ways:
  - `parse_json()` strips `<think>` blocks and finds the first JSON value in the reply.
  - `ask_json()` retries once with a firmer instruction.
  - `match_name()` fuzzy-matches value names.
  - `repair_order()` guarantees every value appears exactly once.
  - If the model doesn't name a current vertex, the code falls back to the value that best matches `aspect`.
- **Every run is logged.** `session.json` stores the answer, the variables, all values, the exact filled-in prompts, and the raw prompt 3 reply. That's enough to debug a bad run or turn runs into training or evaluation data later.

### What the polygon encodes

- **Vertices.** One vertex per value, so a polygon with N sides has N vertices.
- **Adjacency.** Neighbouring vertices are the most similar values. The ordering comes from the model, guided by prompt 3.
- **Placement.** The current vertex is rotated to the top and labelled "you are here".
- **Colour by distance.** Colour runs along a single blue ramp by the number of steps around the polygon from the current vertex: darkest for the current vertex, then the two neighbours, then the next two. Anything further away is grey.
- **Arrows.** Solid arrows point to the two neighbours. Dashed arrows point one step further. The shaded wedge marks the first ring to explore.
- **Side panel.** The panel on the right explains the current value and its two neighbours, and names the next two.

---

## Things to keep stable (ask Travis before changing)

- **The prompt text is Travis's wording.** This covers `PROMPT_1_EXAMPLE`, `PROMPT_2_VALUES`, and `PROMPT_3_POLYGON`. The only changes from his originals are the placeholder mapping and two typo fixes (focues → focuses, inconceved → unconceived). To change model behaviour, prefer editing the `*_FORMAT` blocks or the code. Don't reword his prompts without asking.
- **The tone is "and", not "instead of".** The tool never says improving is bad. It always addresses the stated goal first.
- **The participant sees only the opening question, any follow-up questions, the message, and the polygon.** Intermediate outputs stay hidden.
- **The polygon has exactly as many vertices as there are values.** Adjacency means similarity, and the current focus sits at "you are here".
- **The hidden steps stay independent calls.** Don't merge them into one conversation. Prompt 1's example shouldn't be shaped by the values list, and each step should be swappable on its own.

---

## Files

```
value_search.py        everything: prompts, backends, pipeline, drawing, CLI, mock data
app.py                 the website (Streamlit); reuses value_search.py's pipeline via run_search()
.streamlit/config.toml keeps the website on localhost only
requirements.txt       openai (local-server client only), matplotlib, python-dotenv, rich, streamlit
env.example            copy to .env; backend, model names, local server URL
example_polygon_mock.png  what a run looks like (mock data: bouldering / grip strength)
runs/                  created on first run; one folder per run
  <timestamp>-<activity>/
    polygon.png        the image the participant sees
    message.md         the message the participant sees
    session.json       full log: answer, variables, values, filled-in prompts, raw reply
```

Layout of `value_search.py`, top to bottom:
1. Opening question and the prompts, each with its `*_FORMAT` block.
2. Backends: `ClaudeBackend`, `LocalBackend`, `MockBackend`, and `make_backend()`.
3. Helpers.
4. The pipeline steps.
5. The drawing code.
6. The CLI in `main()`.
7. Mock data.

---

## Setup and running

Tested on Python 3.13.

The virtual environment lives at `~/.venvs/dtr`, outside the project. This project sits in `~/Documents`, which syncs to iCloud, and iCloud offloads files inside a `.venv` there, which makes Python hang for minutes while it re-downloads them. Don't put a venv inside the project folder.

```bash
python3 -m venv ~/.venvs/dtr
source ~/.venvs/dtr/bin/activate
pip install -r requirements.txt
cp env.example .env                # optional: default backend and model names
```

**Website:** `streamlit run app.py`, then open http://localhost:8501. Pick Ollama, Claude, or Mock in the sidebar. The website uses one model for all steps (no separate hidden model).

**Terminal:**

```bash
python value_search.py                          # Claude (default model: claude-sonnet-5-5)
python value_search.py --hidden-model claude-haiku-4-5-20251001   # cheaper hidden steps
python value_search.py --backend local          # local Qwen via an OpenAI-compatible server
python value_search.py --backend mock           # no model; canned replies
python value_search.py --answer "I'm learning guitar and want faster fingerpicking"   # skip typing
python value_search.py --out somewhere_else --no-open
```

**Claude without an API key.** The `claude` backend runs each prompt through the `claude` command (Claude Code), which uses the subscription you're logged into, so it needs Claude Code installed and logged in. It strips `ANTHROPIC_API_KEY` from the command's environment so a stray key is never billed, and it runs with no tools, a minimal system prompt, and an empty temp folder as its working directory, so each call stays independent and doesn't read this project's CLAUDE.md. **Use it only for testing by yourself.** Anthropic doesn't allow serving other people through a personal plan, so participants should use Ollama.

| Flag / env var | Meaning |
|---|---|
| `--backend` / `LLM_BACKEND` | `claude` (default), `local`, or `mock` |
| `--model` / `CLAUDE_MODEL` or `LOCAL_MODEL` | Model for the final step. Also used for the hidden steps unless `--hidden-model` is set. |
| `--hidden-model` | Optional separate model for hidden steps 0–2 |
| `--answer` | Skip the interactive prompt |
| `--out` | Where run folders go (default `runs/`) |
| `--no-open` | Don't auto-open the image |
| `LOCAL_BASE_URL` | Ollama `http://localhost:11434/v1` (default) or LM Studio `http://localhost:1234/v1` |
| `LOCAL_API_KEY` | Only if your local server requires one (default: a dummy value) |

**Local Qwen.** Start the server first (`ollama serve`, or LM Studio's local server). The model name must match exactly what the server lists, e.g. in `ollama list`. `LocalBackend` sends `reasoning_effort="none"` to turn off Qwen3's thinking (a full run went from many minutes to about 30 seconds). If any `<think>` blocks still appear, `strip_thinking()` removes them.

---

## Testing and checking changes

- **`--backend mock` runs the whole flow with no model.** `MOCK_REPLIES` is keyed by step name (`extract`, `example`, `values`, `polygon`). If you change a `*_FORMAT` block or a parser, update the matching mock reply so the mock run still exercises the real parsing.
- **After any drawing change, open the image and look at it.** Check label collisions (long names, 12 vertices), odd vertex counts (11 works), and side-panel overflow when descriptions are long.
- **To check prompt changes, read the filled-in prompts in `session.json`.** That's how you can see whether the grammar still reads right after substitution.
- **There's no automated test suite yet.** The helpers (`fill`, `parse_json`, `tidy_example`, `match_name`, `repair_order`) are pure functions and easy to cover with pytest.

---

## Glossary

| Term | Meaning in this code |
|---|---|
| activity | The hobby, as a phrase that fits "…get better at X in ___" (e.g. "bouldering") |
| aspect | The one thing they want to improve, as a phrase that fits "…get better at ___…" (e.g. "grip strength") |
| example | Prompt 1's sentence: "if my friend focuses too hard on {aspect}, they will miss out on things like…" |
| value | One item from prompt 2: `name` (2–4 words), `description` (one sentence), `relation` (how it relates to the activity) |
| order | The values in sequence around the polygon; neighbours are the most similar values |
| current vertex | The value the participant is focused on now, drawn at the top |
| hops | Number of steps around the polygon from the current vertex, which sets the colour and emphasis |
| hidden / final model | The model(s) for steps 0–2 / step 3 |

---

## Known limitations

- **The adjacency ordering is the model's judgement.** Nothing checks that neighbours really are the most similar values.
- **It's single-turn.** After the result there's no conversation, and nothing carries over between runs.
- **The website is local only.** `app.py` runs on your own machine; it isn't deployed anywhere.
- **Label layout is basic.** Very long value names or 12 crowded vertices can collide.
- **Small local models sometimes return broken JSON.** The extract step and prompt 2 each retry once and then stop with an error. If prompt 3's layout can't be parsed, the polygon falls back to prompt 2's order.
- **There's no evaluation yet.** We don't yet know whether a run actually expands anyone's conception of value.

---

## Roadmap (roughly in priority order)

1. **Principled ordering.**
   - Embed each value's name and description, then find the circular order that maximizes similarity between neighbours. That's a small travelling-salesman tour: exact Held–Karp over 12 items takes a few hundred thousand operations, which is instant. Alternatively, use greedy ordering plus 2-opt.
   - Log both the model's order and the embedding order so they can be compared.
2. **Conversation after the polygon.** Let the participant pick a vertex, talk about it, and come back later. Then move "you are here", or let the highlighted region grow as more vertices are explored. This is the step toward the multi-turn version described above.
3. **A better web UI.** A basic Streamlit version exists (`app.py`). Next: an interactive SVG polygon with clickable vertices to replace the PNG.
4. **Collect data for fine-tuning.** Turn `session.json` logs, and later multi-turn sessions, into training examples. Add a field for the participant's reaction so good examples can be filtered.
5. **Evaluation.** One possible measure: before and after, ask the participant what they value in the activity, then count and categorize the distinct values they name. Another: track which vertices they go on to explore.
6. **Tests and small cleanups.**
   - Add pytest for the helpers.
   - Split `value_search.py` into modules once it grows: `prompts.py`, `backends.py`, `pipeline.py`, `draw.py`.

---

## Background reading

- Talbot Brewer, *The Retrieval of Ethics* (Oxford University Press, 2009). See especially the discussion of dialectical activity and the critique of propositionalism.
- A summary of those ideas: [Notre Dame Philosophical Reviews: *The Retrieval of Ethics*](https://ndpr.nd.edu/reviews/the-retrieval-of-ethics/).
