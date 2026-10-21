"""
Author: Claude, for Travis
Date: 10/20/26

The website version of value_search.py (v4: moves), built with Streamlit.

Run:   streamlit run app.py        # http://localhost:8501

This whole file re-runs from top to bottom every time the user clicks or types something.
The only thing that has to survive those re-runs is which journal is open; the journal itself
lives on disk (journals/<slug>/journal.json) and is reloaded on every run, so closing the tab
loses nothing and a moment can stay open for weeks.

The page, top to bottom:
  1. title line (activity · aspect), and a menu bar of values: choosing one moves your focus (always allowed)
  2. the polygon image (only the polygon), a one-line caption, and an info popover
  3. "Your focus": the value, the thing to try on its card (When / Try / Why), the reflection box
  4. "Next to you": two cards of the same shape
  5. "Further around": folded, two cards, no boxes
  6. queued changes that didn't come from chat (keep / deny)
  7. "Close this moment": appears once there are enough reflections
  8. chat, with queued-change cards (Keep / Deny) under the replies they came from
  9. "Moments": the history, folded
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
ORDER_MODES = {"Embeddings (local or mock)": "embed", "The model's own grouping and order": "model"}
JOURNALS_DIR = os.getenv("JOURNALS_DIR", "journals")

ABOUT = """**What this is.** You named something you want to get better at. That's a fine goal, and this app
takes it seriously. It also lays out the other things the activity offers, as a polygon: each point is one
value, and points next to each other are alike in what they ask of you. Your focus is at the top.

**Cards.** Each card shows one thing to try inside the activity, the way someone who has done it for years
would put it: the situation it comes up in, the thing to try, and the reason they'd give. Nothing to practise
apart from the activity, nothing to finish.

**Moments.** The app works in moments. A moment opens with three cards: your focus and the two beside it.
Go do the activity. When you come back, say whether a moment came up to try each one, write a reflection on
each (two is enough, three is better), then close the moment. Only then does the polygon change, and the
page tells you what changed and why. Moments can take days or weeks; nothing is lost when you close the tab.

**Moving around.** The menu bar at the top moves your focus wherever you like, whenever you like. If you
haven't moved by the time you close a moment, the app suggests where to look next from what you wrote.

**Chat.** The chat is for talking through the activity. If something comes up that belongs on the polygon
(something you do that isn't there yet, something that resonates, a better word for a value), the app queues
it and asks you to keep or deny it. Kept changes apply when you close the moment."""


# ---- state: which journal is open ------------------------------------------------------
def open_journal(d: str | None) -> None:
    st.session_state.journal_dir = d
    for key in ("extracted", "answer", "pending_focus", "pending_check", "confirm_close"):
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
                                    help="Used to cluster the moves and order the polygon. With Ollama: `ollama pull nomic-embed-text`.")
    if kind == "claude":
        st.caption("Uses your own Claude login via the `claude` command. Not for other people.")
    order_mode = ORDER_MODES[st.radio("Group and order by", list(ORDER_MODES),
                                      help="Embeddings: the things to try are clustered on what they ask of you, and "
                                           "neighbours on the polygon are the most alike clusters. Model: the naming "
                                           "prompt groups and orders them itself.")]
    if kind == "claude" and order_mode == "embed":
        st.caption("The `claude` command can't embed, so the model's grouping and order will be used.")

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
    if j_side and vs.journal_version(j_side) >= 4:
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
if st.session_state.get("pending_check"):
    mid, answer = st.session_state.pop("pending_check")
    j0 = journal()
    if j0 and answer:
        try:
            vs.check_move(j0, mid, answer)
        except ValueError as e:
            st.session_state["check_error"] = str(e)


# ---- no journal open: the opening question ---------------------------------------------
st.title("Dialectical Activity Search")
j = journal()

if j and vs.journal_version(j) < 4:
    st.warning(f"This journal was made with v{vs.journal_version(j)} of the app and can't be reopened here; "
               f"open it in the v3 folder.")
    st.stop()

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
by_name = {c["name"]: c for c in j["clusters"]}
cards = m["cards"] if m else vs.moment_cards(j)
further = vs.moment_fold(j, m)   # the next ring out from the live focus, never a cluster already on a card
done = vs.done_clusters(j)
for_now = bool(vs.aspect_note(j))   # a kept reframe away from the goal they came with


shown_names = [vs.display_name(by_name[n]) for n in order]


def label(n: str) -> str:
    text = vs.display_name(by_name[n])
    if shown_names.count(text) > 1 and by_name[n].get("user_name"):   # two vertices with one word: say which this is
        text = f"{text} (was: {by_name[n]['name']})"
    if n in j["starred"]:
        text = "★ " + text
    if n in done:
        text += " ✓"
    if by_name[n].get("later"):
        text += " · comes after"
    return text


def on_focus() -> None:
    pick = st.session_state.get("focus_pick")
    if pick:  # a tap on the highlighted option deselects it (None): nothing to move to
        st.session_state.pending_focus = pick


st.markdown(f"**{j['activity']} · {j['aspect']}**" + (" <small>for now</small>" if for_now else ""), unsafe_allow_html=True)
# A keyed widget keeps its own value across reruns and ignores a changed default, so when the focus moved outside the
# bar (a close, a kept focus or reframe) or a tap deselected it, the value is set here before the bar is drawn.
if st.session_state.get("focus_pick") != current:
    st.session_state["focus_pick"] = current
st.segmented_control("Your focus (move it whenever you like)", order, format_func=label, key="focus_pick",
                     on_change=on_focus, selection_mode="single")

# ---- the polygon, its caption, and the info popover --------------------------------------
img_col, side_col = st.columns([3, 2], vertical_alignment="top")
with img_col:
    st.image((Path(j["dir"]) / "polygon.png").read_bytes())
    cap, info = st.columns([6, 1], vertical_alignment="center")
    cap.caption(f"Each point is something {j['activity']} offers. Points next to each other are alike. "
                f"Your focus is at the top; rings mark values you've had on a card, ★ marks what resonated, "
                f"✓ marks a value with something you already do.")
    with info.popover("", icon=":material/info:", help="What this is and how it works"):
        st.markdown(ABOUT)
with side_col:
    st.markdown(f"**Moment {m['number']}**" if m else "**No open moment**")
    if m and m.get("changed"):
        st.markdown(m["changed"])
    if m and m.get("note"):
        st.caption(m["note"])
    st.caption(f"{vs.reflections_done(j)} of {vs.REFLECTIONS_RECOMMENDED} reflections written.")
    kept = [q for q in (m["queued"] if m else []) if q["status"] == "kept"]
    if kept:
        st.markdown("**Queued for the end of this moment**")
        for q in kept:
            st.markdown(f"- {vs.describe_change(q)}")


# ---- cards --------------------------------------------------------------------------------
def move_block(mv: dict) -> None:
    st.markdown(f"**When** {mv['when']}")
    st.markdown(f"**Try** {mv['try']}")
    st.markdown(f"**Why** {mv['why']}")


def check_block(mv: dict) -> None:
    """The three-answer check for a move on the page, then, for "Do it", the what's-it-been-like box."""
    ck = j["checks"].get(mv["id"]) or {}
    base = j["checks"].get(ck["of"]) if ck.get("of") else None   # a modifying move: the answer that put it here is the done move's
    if base:
        st.caption(f"Thought of this before? {vs.CHECK_LABELS.get(base.get('state'), vs.CHECK_LABELS['done'])}")
        if base.get("reflection_prior"):
            st.caption(f"{vs.PRIOR_QUESTION} {base['reflection_prior']}")
        return
    key = f"check-{mv['id']}-{m['number']}"
    if not ck.get("state"):
        def on_check(key=key, mid=mv["id"]):
            st.session_state.pending_check = (mid, st.session_state.get(key))

        st.segmented_control("Have you thought of this before?", list(vs.CHECK_LABELS.values()), key=key,
                             on_change=on_check, selection_mode="single")
        if st.session_state.get("check_error"):
            st.caption(st.session_state.pop("check_error"))
        return
    st.caption(f"Thought of this before? {vs.CHECK_LABELS[ck['state']]}")
    if ck["state"] == "done" and not ck.get("modified_by"):
        if ck.get("modify"):
            st.caption("Nothing came back to build on this one yet; the card keeps what you already do.")
        with st.form(key=f"prior-{mv['id']}", border=False):
            text = st.text_area(vs.PRIOR_QUESTION, value=ck.get("reflection_prior", ""), height=90,
                                placeholder="What have you noticed, doing this?")
            if st.form_submit_button("Try again" if ck.get("modify") else "Save"):
                with st.spinner("…"):
                    try:
                        vs.set_reflection_prior(j, mv["id"], text, backend())
                    except (ValueError, RuntimeError) as e:
                        st.session_state["check_error"] = str(e)
                st.rerun()
        if st.session_state.get("check_error"):
            st.caption(st.session_state.pop("check_error"))
    elif ck["state"] == "done" and ck.get("reflection_prior"):
        st.caption(f"{vs.PRIOR_QUESTION} {ck['reflection_prior']}")


def card(name: str, heading: str, live: bool) -> None:
    c = by_name[name]
    mv = vs.card_move(j, name)
    with st.container(border=True):
        title = vs.display_name(c) + (" ★" if name in j["starred"] else "")
        st.markdown(f"**{heading} · {title}**" + (f"  <small>was: {c['name']}</small>" if c.get("user_name") else "")
                    + ("  <small>· comes after</small>" if c.get("later") else ""), unsafe_allow_html=True)
        if mv:
            of = (j["checks"].get(mv["id"]) or {}).get("of")   # a modifying move points at the move they already do
            if of and vs.move_by_id(j, of):
                st.caption(f"✓ You already do: {vs.move_by_id(j, of)['try']}")
            move_block(mv)
            if live and m:
                check_block(mv)
            if not live:
                after = vs.move_by_id(j, mv.get("after"))
                if after:
                    st.caption(f"Comes after: {vs.short(after['try'], 70)}")
        if live and m:
            for mid in m.get("looked", {}).get(name, []):
                more = vs.move_by_id(j, mid)
                if more:
                    with st.container(border=True):
                        st.caption("Look closer")
                        move_block(more)
                        check_block(more)
            if name == cards[0]:
                if st.button("Look closer", key=f"look-{name}-{m['number']}", help="The next thing to try in this part"):
                    with st.spinner("…"):
                        try:
                            vs.look_closer(j, backend(), name)
                        except (ValueError, RuntimeError) as e:
                            st.session_state["look_error"] = str(e)
                    st.rerun()
                if st.session_state.get("look_error"):
                    st.caption(st.session_state.pop("look_error"))
        with st.expander("More on this"):
            if c.get("inside"):
                st.markdown(f"*{c['inside']}*")
            if c.get("find"):
                st.markdown(c["find"])
            if name == cards[0] and m and m["number"] == 1 and j.get("message"):
                st.markdown(j["message"])
        if live and m and vs.card_ready(j, name):
            with st.form(key=f"reflect-{name}-{m['number']}", border=False):
                t = m.get("transfer", {}).get(name)
                if any(sw.get("to") == mv["id"] and "transfer_before" in sw for sw in m.get("swaps", [])):
                    st.caption("The card changed after you answered; say again whether a moment came up for what it shows now.")
                answer = st.radio(vs.transfer_question(mv), ["Yes", "No"], index=None if t is None else (0 if t else 1),
                                  horizontal=True)
                text = st.text_area("After you've tried this, reflect on what happened.",
                                    value=m["reflections"].get(name, ""), height=110,
                                    placeholder="What did you notice? What happened that you didn't expect?")
                if st.form_submit_button("Save reflection"):
                    vs.set_reflection(j, name, text, transfer=None if answer is None else answer == "Yes")
                    st.rerun()
        elif live and m:
            st.caption("The reflection box opens once you've saved what it's been like, doing this." if mv and mv.get("state") == "done"
                       else "The reflection box opens once you've answered the question above.")


st.subheader("Your focus")
card(cards[0], "Focus", live=True)
if current != cards[0]:
    st.caption(f"You've moved your focus to {vs.display_name(by_name[current])}. This moment's three cards stay as "
               f"they were when it opened; the next moment will start from {vs.display_name(by_name[current])}.")

st.subheader("Next to you")
c1, c2 = st.columns(2)
with c1:
    card(cards[1], "Next to you", live=True)
with c2:
    card(cards[2], "Next to you", live=True)

if further:
    with st.expander("Further around"):
        cols = st.columns(len(further))
        for col, n in zip(cols, further):
            with col:
                card(n, "Further around", live=False)


# ---- queued changes that didn't come from a chat turn (the pipeline, the close, rollovers) ------
def queued_card(q: dict) -> None:
    with st.container(border=True):
        reason = f" — {q['reason']}" if q.get("reason") else ""
        text = q.get("text") or vs.describe_change(q)
        if q["status"] == "pending":
            a, b, c = st.columns([5, 1, 1], vertical_alignment="center")
            a.markdown(f"**Queued:** {text}{reason}")
            if b.button("Keep", key=f"keep-{q['id']}"):
                vs.decide_queued(j, q["id"], True, backend())
                st.rerun()
            if c.button("Deny", key=f"deny-{q['id']}"):
                vs.decide_queued(j, q["id"], False, backend())
                st.rerun()
        else:
            st.markdown(f"**{q['status'].capitalize()}:** {text}{reason}")


chat_qids = {qid for turn in j["chat"] for qid in turn.get("queued", []) if turn.get("moment") == (m["number"] if m else None)}
orphans = [q for q in (m["queued"] if m else []) if q["id"] not in chat_qids and q["status"] == "pending"]
if orphans:
    st.subheader("For you to keep or deny")
    for q in orphans:
        queued_card(q)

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
                try:
                    vs.close_moment(j, backend())
                except (ValueError, RuntimeError) as e:
                    st.session_state["close_error"] = str(e)
            st.session_state.pop("confirm_close", None)
            st.rerun()
        if st.session_state.get("close_error"):
            st.caption(st.session_state.pop("close_error"))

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
            queued_card(q)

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
            mv = vs.move_by_id(j, past.get("card_moves", {}).get(n))
            r = past["reflections"].get(n)
            t = past.get("transfer", {}).get(n)
            if r or t is not None:
                bits = [f"**{vs.display_name(by_name.get(n, {'name': n}))}**" + (f" ({vs.short(mv['try'], 60)})" if mv else "")]
                if t is not None:
                    bits.append(f"a moment came up: {'yes' if t else 'no'}")
                if r:
                    bits.append(r)
                st.markdown("- " + " · ".join(bits))
        if past.get("note"):
            st.caption(past["note"])
        st.divider()
