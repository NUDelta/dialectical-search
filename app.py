"""
Author: Claude, for Travis
Date: 10/13/26

The website version of value_search.py (v3: moments), built with Streamlit.

Run:   streamlit run app.py        # http://localhost:8501

This whole file re-runs from top to bottom every time the user clicks or types something.
The only thing that has to survive those re-runs is which journal is open; the journal itself
lives on disk (journals/<slug>/journal.json) and is reloaded on every run, so closing the tab
loses nothing and a moment can stay open for weeks.

The page, top to bottom:
  1. title, and a menu bar of values: choosing one moves your focus (always allowed)
  2. the polygon image (only the polygon), a one-line caption, and an info popover
  3. "Your focus": the value, its invitations in plain words, the reflection box
  4. "Next to you": two cards of the same shape
  5. "Further around": folded, two cards, no reflection boxes
  6. "Close this moment": appears once there are enough reflections
  7. chat, with queued-change cards (Keep / Deny) under the replies they came from
  8. "Moments": the history, folded
The sidebar: backend settings, the journal picker, researcher notes.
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
JOURNALS_DIR = os.getenv("JOURNALS_DIR", "journals")

ABOUT = """**What this is.** You named something you want to get better at. That's a fine goal, and this app
takes it seriously. It also lays out the other things the activity offers, as a polygon: each point is one
value, and points next to each other are alike in what they ask of you. Your focus is at the top.

**Moments.** The app works in moments. A moment opens with three values: your focus and the two beside it,
each with something to try next time you do the activity. Go do it. When you come back, write a reflection
on each of the three (two is enough, three is better), then close the moment. Only then does the polygon
change, and the page tells you what changed and why. Moments can take days or weeks; nothing is lost when
you close the tab.

**Moving around.** The menu bar at the top moves your focus wherever you like, whenever you like. If you
haven't moved by the time you close a moment, the app suggests where to look next from what you wrote.

**Chat.** The chat is for talking through the activity. If something comes up that belongs on the polygon
(a value that isn't there yet, something that resonates, a better word for a value), the app queues it and
asks you to keep or deny it. Kept changes apply when you close the moment."""


# ---- state: which journal is open ------------------------------------------------------
def open_journal(d: str | None) -> None:
    st.session_state.journal_dir = d
    for key in ("extracted", "answer", "pending_focus", "confirm_close"):
        st.session_state.pop(key, None)


def journal() -> dict | None:
    d = st.session_state.get("journal_dir")
    if d and Path(d, "journal.json").exists():
        return vs.load_journal(d)
    return None


# ---- sidebar: which model runs the prompts, journals, researcher notes ------------------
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
                                      help="Embeddings: neighbours are alike in what the value asks of you "
                                           "(centered, concreteness removed, concrete and open values mixed). "
                                           "Model: the order prompt 3 returns.")]
    if kind == "claude" and order_mode == "embed":
        st.caption("The `claude` command can't embed, so the model's order will be used.")

    st.divider()
    st.subheader("Journals")
    found = vs.list_journals(JOURNALS_DIR)
    labels = {f["dir"]: f"{f['activity']} · {f['state']}" for f in found}
    options = ["Start something new"] + list(labels)
    current_dir = st.session_state.get("journal_dir")
    idx = options.index(current_dir) if current_dir in options else 0
    choice = st.radio("Open", options, index=idx, format_func=lambda d: labels.get(d, d), label_visibility="collapsed")
    if (choice if choice != "Start something new" else None) != current_dir:
        open_journal(None if choice == "Start something new" else choice)
        st.rerun()

    j_side = journal()
    if j_side:
        st.divider()
        st.subheader("Researcher notes")
        st.caption("Saved to notes.md next to this journal.")
        notes = st.text_area("Notes", value=vs.load_notes(j_side), key=f"notes-{j_side['slug']}", height=180,
                             label_visibility="collapsed")
        if st.button("Save notes"):
            vs.save_notes(j_side, notes)
            st.success("Saved.")
        st.caption(f"Folder: `{j_side['dir']}`")


def backend():
    """Built when first needed and kept for these settings. Building it lazily means the page still
    opens (and says what's missing) if, say, the openai client isn't installed."""
    key = (kind, model, embed_model)
    if st.session_state.get("backend_key") != key:
        st.session_state.backend = vs.make_backend(kind, model, embed_model)
        st.session_state.backend_key = key
    return st.session_state.backend


# ---- actions queued by widget callbacks run here, before any widget is drawn -------------
if st.session_state.get("pending_focus"):
    name = st.session_state.pop("pending_focus")
    j0 = journal()
    if j0 and name != j0["current_vertex"]:
        vs.move_focus(j0, name)


# ---- no journal open: the opening question ---------------------------------------------
st.title("Dialectical Activity Search")
j = journal()

if not j:
    answer = st.text_area(vs.OPENING_QUESTION, height=130)
    if st.button("Search", type="primary") and answer.strip():
        with st.spinner("Reading your answer…"):
            st.session_state.extracted = vs.extract(backend(), answer)
            st.session_state.answer = answer

    if "extracted" in st.session_state:
        activity, aspect = st.session_state.extracted
        if not activity:
            activity = st.text_input("What's the activity or hobby?")
        if not aspect:
            aspect = st.text_input(f"What's one thing you want to get better at in {activity or 'it'}?")
        if activity and aspect:
            with st.spinner("Thinking about what else this activity might hold for you…"):
                llm = backend()
                new = vs.open_journal(kind, llm, llm, st.session_state.answer, activity, aspect, JOURNALS_DIR, order_mode)
            open_journal(new["dir"])
            st.rerun()
    st.stop()


# ---- a journal is open ------------------------------------------------------------------
m = vs.current_moment(j)
order, current = j["order"], j["current_vertex"]
by_name = {v["name"]: v for v in j["values"]}
hops = vs.hops_from(order, current)
left, right = vs.neighbours(order, current)
further = [n for n in order if hops[n] == 2]
cards = m["cards"] if m else [current, left, right]


def label(n: str) -> str:
    text = vs.display_name(by_name[n])
    if n in j["starred"]:
        text = "★ " + text
    elif n in j["explored"]:
        text += " ✓"
    return text


def on_focus() -> None:
    st.session_state.pending_focus = st.session_state.focus_pick


st.segmented_control("Your focus (move it whenever you like)", order, format_func=label, key="focus_pick",
                     default=current, on_change=on_focus, selection_mode="single")

# ---- the polygon, its caption, and the info popover --------------------------------------
img_col, side_col = st.columns([3, 2], vertical_alignment="top")
with img_col:
    st.image((Path(j["dir"]) / "polygon.png").read_bytes())
    cap, info = st.columns([6, 1], vertical_alignment="center")
    cap.caption(f"Each point is something {j['activity']} offers. Points next to each other are alike. "
                f"Your focus is at the top; rings mark values you've had on a card, ★ marks what resonated.")
    with info.popover("", icon=":material/info:", help="What this is and how it works"):
        st.markdown(ABOUT)
with side_col:
    st.markdown(f"**Moment {m['number']}**" if m else "**No open moment**")
    if m and m.get("changed"):
        st.markdown(m["changed"])
    if m and m.get("note"):
        st.caption(m["note"])
    done = vs.reflections_done(j)
    st.caption(f"{done} of {vs.REFLECTIONS_RECOMMENDED} reflections written.")
    kept = [q for q in (m["queued"] if m else []) if q["status"] == "kept"]
    if kept:
        st.markdown("**Queued for the end of this moment**")
        for q in kept:
            st.markdown(f"- {vs.describe_change(q)}")


# ---- cards --------------------------------------------------------------------------------
def card(name: str, heading: str, with_reflection: bool) -> None:
    v = by_name[name]
    with st.container(border=True):
        title = vs.display_name(v) + (" ★" if name in j["starred"] else "")
        st.markdown(f"**{heading} · {title}**" + (f"  <small>was: {v['name']}</small>" if v.get("user_name") else ""),
                    unsafe_allow_html=True)
        st.caption(f"{v.get('description', '')} {v.get('relation', '')}".strip())
        invs = v.get("invitations", [])
        if invs:
            st.markdown("**Next time**")
            for inv in invs:
                st.markdown(f"- {inv['invitation']}")
        if v.get("find"):
            st.markdown(f"*{v['find']}*")
        if v.get("near"):
            st.markdown(f"*Next to your focus:* {v['near']}")
        if name == current:
            with st.expander("More on this"):
                if v.get("more"):
                    st.markdown(v["more"])
                elif st.button("Look closer", key=f"deepen-{name}"):
                    with st.spinner("…"):
                        vs.deepen(j, backend(), name)
                    st.rerun()
                if m and m["number"] == 1 and j.get("message"):
                    st.markdown(j["message"])
        if with_reflection and m:
            with st.form(key=f"reflect-{name}-{m['number']}", border=False):
                text = st.text_area("After you've tried this, reflect on what happened.",
                                    value=m["reflections"].get(name, ""), height=110,
                                    placeholder="What did you notice? What happened that you didn't expect?")
                if st.form_submit_button("Save reflection"):
                    vs.set_reflection(j, name, text)
                    st.rerun()


st.subheader("Your focus")
card(cards[0], "Focus", with_reflection=True)
if current != cards[0]:
    st.caption(f"You've moved your focus to {vs.display_name(by_name[current])}. This moment's three cards stay as "
               f"they were when it opened; the next moment will start from {vs.display_name(by_name[current])}.")

st.subheader("Next to you")
c1, c2 = st.columns(2)
with c1:
    card(cards[1], "Next to you", with_reflection=True)
with c2:
    card(cards[2], "Next to you", with_reflection=True)

if further:
    with st.expander("Further around"):
        cols = st.columns(len(further))
        for col, n in zip(cols, further):
            with col:
                card(n, "Further around", with_reflection=False)

# ---- close this moment ---------------------------------------------------------------------
ok, msg = vs.can_close(j)
if m:
    if not ok:
        st.caption(msg)
    elif msg and not st.session_state.get("confirm_close"):
        st.warning(msg)
        b1, b2 = st.columns([1, 1])
        if b1.button("Move on", type="primary"):
            st.session_state.confirm_close = True
            st.rerun()
        b2.caption("Or write the third reflection first.")
    else:
        if st.button(f"Close moment {m['number']}", type="primary"):
            with st.spinner("Reading your reflections…"):
                vs.close_moment(j, backend())
            st.session_state.pop("confirm_close", None)
            st.rerun()

# ---- chat ---------------------------------------------------------------------------------
st.subheader("Talk it through")
st.caption("Say what's going on with the activity, what resonates, or push back. If something belongs on the "
           "polygon, it gets queued here for you to keep or deny; nothing changes until you close the moment.")
queued_by_id = {q["id"]: q for q in (m["queued"] if m else [])}
for turn in j["chat"]:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])
        for qid in turn.get("queued", []):
            q = queued_by_id.get(qid)
            if not q or turn.get("moment") != (m["number"] if m else None):
                continue
            with st.container(border=True):
                reason = f" — {q['reason']}" if q.get("reason") else ""
                if q["status"] == "pending":
                    a, b, c = st.columns([5, 1, 1], vertical_alignment="center")
                    a.markdown(f"**Queued:** {vs.describe_change(q)}{reason}")
                    if b.button("Keep", key=f"keep-{qid}"):
                        vs.decide_queued(j, qid, True)
                        st.rerun()
                    if c.button("Deny", key=f"deny-{qid}"):
                        vs.decide_queued(j, qid, False)
                        st.rerun()
                else:
                    st.markdown(f"**{q['status'].capitalize()}:** {vs.describe_change(q)}{reason}")

if text := st.chat_input("Your message"):
    with st.spinner("…"):
        vs.chat_turn(j, backend(), text)
    st.rerun()

# ---- moments: the history -------------------------------------------------------------------
with st.expander("Moments", expanded=False):
    for past in reversed(j["moments"]):
        state = "open" if past["closed"] is None else f"closed {past['closed'][:10]}"
        st.markdown(f"**Moment {past['number']}** · {state} · focus {vs.display_name(by_name.get(past['current_vertex'], {'name': past['current_vertex']}))}")
        if past.get("changed"):
            st.markdown(past["changed"])
        for n in past["cards"]:
            r = past["reflections"].get(n)
            if r:
                st.markdown(f"- **{vs.display_name(by_name.get(n, {'name': n}))}:** {r}")
        if past.get("note"):
            st.caption(past["note"])
        st.divider()
