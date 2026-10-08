"""
Author: Claude
Date: 10/6/26

Uses Streamlit to make a website version of value_search.py.

Run:   streamlit run app.py # http://localhost:8501

This whole file re-runs from top to bottom every time the user clicks or types something. 
Anything we need to remember between those re-runs (the extracted activity/aspect, the 
finished result) goes in st.session_state, which is just a dictionary that survives re-runs.
"""

import os
import streamlit as st
import value_search as vs  # all the prompts and pipeline steps live there

st.set_page_config(page_title="Dialectical Activity Search")
st.title("Dialectical Activity Search")

# ---- sidebar: which model runs the prompts -----------------------------------------
BACKENDS = {"Ollama (local)": "local", "Claude (my plan, just me)": "claude", "Mock (no model, for testing)": "mock"}
DEFAULT_MODELS = {"claude": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
                  "local": os.getenv("LOCAL_MODEL", "qwen3:8b")}

with st.sidebar:
    kind = BACKENDS[st.radio("Run with", list(BACKENDS))]
    model = st.text_input("Model", DEFAULT_MODELS[kind], key=f"model-{kind}") if kind != "mock" else None
    if kind == "local":
        st.caption("Make sure Ollama is running and the model name matches `ollama list`.")
    if kind == "claude":
        st.caption("Uses your own Claude login via the `claude` command. Not for other people.")

# ---- the opening question ---------------------------------------------------------
answer = st.text_area(vs.OPENING_QUESTION)

if st.button("Search", type="primary") and answer.strip():
    st.session_state.result = None  # clear any previous result
    with st.spinner("Reading your answer…"):
        st.session_state.extracted = vs.extract(vs.make_backend(kind, model), answer)

# ---- follow-up questions (only if the activity or goal was missing), then the search ----
if "extracted" in st.session_state and not st.session_state.get("result"):
    activity, aspect = st.session_state.extracted
    if not activity:
        activity = st.text_input("What's the activity or hobby?")
    if not aspect:
        aspect = st.text_input(f"What's one thing you want to get better at in {activity or 'it'}?")

    if activity and aspect:
        with st.spinner("Thinking about what else this activity might hold for you…"):
            llm = vs.make_backend(kind, model)
            st.session_state.result = vs.run_search(kind, llm, llm, answer, activity, aspect)

# ---- show the result ----------------------------------------------------------------
if st.session_state.get("result"):
    message, image_path = st.session_state.result
    st.image(str(image_path))
    st.markdown(message)
