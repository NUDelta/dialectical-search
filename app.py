"""
Author: Claude, for Travis
Date: 10/13/26

The website version of value_search.py (v2), built with Streamlit.

Run:   streamlit run app.py        # http://localhost:8501

This whole file re-runs from top to bottom every time the user clicks or types something.
Everything that has to survive those re-runs lives in st.session_state. The important
entry is st.session_state.run: the run dict from value_search.run_search(), which every
later step (deepen, chat, rename) updates in place and saves to runs/<...>/session.json.

What the page shows, top to bottom:
  1. the polygon image
  2. cards: the focus, the two values next to it, and (folded) the two further around;
     each card holds the value's invitations, "what people find there", and a box for
     the person's own word for the value
  3. a row of pills to look closer at any value (the focus moves there)
  4. the focused messages (latest open, earlier ones folded) and the first message
  5. the chat
The sidebar holds the backend settings, a way to reopen a past run, and researcher notes.
"""

import os
from pathlib import Path

import streamlit as st

import value_search as vs  # all the prompts and pipeline steps live there

st.set_page_config(page_title="Dialectical Activity Search", layout="wide")

BACKENDS = {"Ollama (local)": "local", "Claude (my plan, just me)": "claude", "Mock (no model, for testing)": "mock"}
DEFAULT_MODELS = {"claude": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
                  "local": os.getenv("LOCAL_MODEL", "qwen3:8b")}
ORDER_MODES = {"Embeddings (local or mock)": "embed", "The model's own order": "model"}
RUNS_DIR = os.getenv("RUNS_DIR", "runs")


def reset(keep_run=None) -> None:
    for key in ("run", "extracted", "answer", "pending_pick", "pick", "notes"):
        st.session_state.pop(key, None)
    if keep_run:
        st.session_state.run = keep_run
        st.session_state.notes = vs.load_notes(keep_run)


# ---- sidebar: which model runs the prompts, past runs, researcher notes ----------------
with st.sidebar:
    st.header("Setup")
    kind = BACKENDS[st.radio("Run with", list(BACKENDS))]
    model = st.text_input("Model", DEFAULT_MODELS[kind], key=f"model-{kind}") if kind != "mock" else None
    embed_model = None
    if kind == "local":
        st.caption("Make sure Ollama is running and the model name matches `ollama list`.")
        embed_model = st.text_input("Embedding model", os.getenv("EMBED_MODEL", "nomic-embed-text"),
                                    help="Used to order the polygon. With Ollama: `ollama pull nomic-embed-text`.")
    if kind == "claude":
        st.caption("Uses your own Claude login via the `claude` command. Not for other people.")
    order_mode = ORDER_MODES[st.radio("Order the polygon by", list(ORDER_MODES),
                                      help="Embeddings: neighbours are chosen by cosine similarity (greedy + 2-opt). "
                                           "Model: the order prompt 3 returns. Both are logged either way.")]
    if kind == "claude" and order_mode == "embed":
        st.caption("The `claude` command can't embed, so the model's order will be used.")

    st.divider()
    past = vs.list_runs(RUNS_DIR)
    if past:
        chosen = st.selectbox("Reopen a past run", ["—"] + [p.name for p in past])
        if chosen != "—" and st.button("Open"):
            reset(keep_run=vs.load_run(Path(RUNS_DIR) / chosen / "session.json"))
            st.rerun()

    if st.session_state.get("run"):
        st.divider()
        st.subheader("Researcher notes")
        st.caption("Saved to notes.md next to this run's session.json.")
        notes = st.text_area("Notes on this run", key="notes", height=180, label_visibility="collapsed")
        if st.button("Save notes"):
            vs.save_notes(st.session_state.run, notes)
            st.success("Saved.")
        st.caption(f"Run folder: `{st.session_state.run['run_dir']}`")

    st.divider()
    if st.button("Start over"):
        reset()
        st.rerun()


def backend():
    """Built when first needed and kept for these settings. Building it lazily means the page still
    opens (and says what's missing) if, say, the openai client isn't installed; keeping it lets the
    local client reuse its connection and the mock keep its call count."""
    key = (kind, model, embed_model)
    if st.session_state.get("backend_key") != key:
        st.session_state.backend = vs.make_backend(kind, model, embed_model)
        st.session_state.backend_key = key
    return st.session_state.backend



# ---- actions queued by widget callbacks run here, before any widget is drawn -------------
# (a widget's own key can't be changed after it's drawn, so the pills hand their choice to
#  pending_pick and we act on it, and clear the pills, at the top of the next run)
if st.session_state.get("pending_pick"):
    name = st.session_state.pop("pending_pick")
    st.session_state.pick = None
    with st.spinner(f"Looking closer at {name}…"):
        vs.deepen(st.session_state.run, backend(), name)


# ---- the opening question (shown until there's a run) ----------------------------------
st.title("Dialectical Activity Search")
run = st.session_state.get("run")

if not run:
    answer = st.text_area(vs.OPENING_QUESTION, height=130)
    if st.button("Search", type="primary") and answer.strip():
        with st.spinner("Reading your answer…"):
            st.session_state.extracted = vs.extract(backend(), answer)
            st.session_state.answer = answer

    # follow-up questions (only if the activity or goal was missing), then the search
    if "extracted" in st.session_state:
        activity, aspect = st.session_state.extracted
        if not activity:
            activity = st.text_input("What's the activity or hobby?")
        if not aspect:
            aspect = st.text_input(f"What's one thing you want to get better at in {activity or 'it'}?")
        if activity and aspect:
            with st.spinner("Thinking about what else this activity might hold for you…"):
                llm = backend()
                new_run = vs.run_search(kind, llm, llm, st.session_state.answer, activity, aspect, RUNS_DIR, order_mode)
            reset(keep_run=new_run)
            st.rerun()
    st.stop()


# ---- the result ------------------------------------------------------------------------
order, current = run["order"], run["current_vertex"]
by_name = {v["name"]: v for v in run["values"]}
hops = vs.hops_from(order, current)
left, right = vs.neighbours(order, current)
further = [n for n in order if hops[n] == 2]

st.image((Path(run["run_dir"]) / "polygon.png").read_bytes())


def card(name: str, heading: str) -> None:
    v = by_name[name]
    with st.container(border=True):
        title = vs.display_name(v) + (" ★" if name in run["starred"] else "")
        st.markdown(f"**{heading} · {title}**" + (f"  <small>was: {v['name']}</small>" if v.get("user_name") else ""),
                    unsafe_allow_html=True)
        st.caption(f"{v.get('description', '')} {v.get('relation', '')}".strip())
        for inv in v.get("invitations", []):
            st.markdown(f"`{inv['kind']}` {inv['invitation']}")
        if not v.get("invitations"):
            st.markdown("*No invitation yet. Look closer at this value to get some.*")
        if v.get("find"):
            st.markdown(f"**What people find there** — {v['find']}")
        if v.get("near"):
            st.markdown(f"**Next to your focus** — {v['near']}")
        with st.form(key=f"word-{name}", border=False):
            c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
            word = c1.text_input("Your word for it", value=v.get("user_name", ""),
                                 placeholder="after you've tried it: what would you call this?")
            if c2.form_submit_button("Keep"):
                vs.rename_value(run, name, word)
                st.rerun()


st.subheader("Your focus")
card(current, "Focus")

st.subheader("Next to you")
col_left, col_right = st.columns(2)
with col_left:
    card(left, "Next to you")
with col_right:
    card(right, "Next to you")

if further:
    with st.expander("Further around"):
        cols = st.columns(len(further))
        for col, n in zip(cols, further):
            with col:
                card(n, "Further around")

# ---- look closer at a value: focus moves there, two more invitations + a focused message ----
options = [left, right] + [n for n in sorted(order, key=lambda n: hops[n]) if n not in (left, right, current)]


def label(n: str) -> str:
    text = vs.display_name(by_name[n])
    if n == left:
        return f"← {text}"
    if n == right:
        return f"{text} →"
    return text + (" ✓" if n in run["explored"] else "")


def on_pick() -> None:
    st.session_state.pending_pick = st.session_state.pick


st.pills("Look closer at a value (your focus moves there)", options, format_func=label, key="pick",
         on_change=on_pick, selection_mode="single")

# ---- messages --------------------------------------------------------------------------
if run["focused"]:
    latest = run["focused"][-1]
    st.subheader(f"Looking closer at {vs.display_name(by_name.get(latest['value'], {'name': latest['value']}))}")
    st.markdown(latest["message"])
    if len(run["focused"]) > 1:
        with st.expander("Earlier"):
            for f in reversed(run["focused"][:-1]):
                st.markdown(f"**{f['value']}**\n\n{f['message']}")
                st.divider()

st.subheader("On your goal, and what's around it")
st.markdown(run["message"])

# ---- chat ------------------------------------------------------------------------------
st.subheader("Keep going")
st.caption("Say what resonates, push back, or bring up something about the activity that isn't on the polygon. "
           "The polygon updates when you do.")
for turn in run["chat"]:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])
        applied = turn.get("applied") or {}
        changes = []
        if applied.get("star"):
            changes.append("starred " + ", ".join(applied["star"]))
        for a in applied.get("add", []):
            changes.append(f"added {a['name']}" + (f" in place of {a['replaces']}" if a.get("replaces") else ""))
        for old, word in (applied.get("rename") or {}).items():
            changes.append(f"{old} is now “{word}”")
        if applied.get("current_vertex"):
            changes.append(f"focus moved to {applied['current_vertex']}")
        if changes:
            st.caption("Polygon updated: " + "; ".join(changes))

if text := st.chat_input("Your reply"):
    with st.spinner("…"):
        vs.chat_turn(run, backend(), text)
    st.rerun()
