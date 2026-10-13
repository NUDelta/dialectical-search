"""
Dialectical activity value search, v2
Author: Claude, for Travis
Date: 10/13/26

What the participant sees: the opening question, then a polygon of values, a set of
"invitation" cards (their focus, the two values next to it, the two further around),
a short message, and a chat box they can keep talking in.

What they don't see: the hidden model calls. Each one is a fresh, stateless request
with no shared chat history (so each is effectively its own agent):

  hidden 0  EXTRACT      answer                       -> activity, aspect
  hidden 1  PROMPT 1     activity, aspect             -> example (one sentence, kept as a variable)
  hidden 2  PROMPT 2     activity, aspect             -> values (10-12); re-asked once if any are catch-alls
            ORDER        values                       -> polygon order from embeddings (local/mock) or the model
  hidden 3  PROMPT 3     activity, aspect, example, values -> polygon order + current vertex + message
  hidden 4  INVITATIONS  values + distance from focus -> one invitation per value (kind, invitation, find, near)
  then      draw the polygon locally and save the run to runs/<timestamp>-<activity>/

After the result, every interaction is one more stateless call that reads the saved run:

  DEEPEN    pick a vertex  -> two more invitations for it + a focused message; the focus moves there
  CHAT      one chat turn  -> a reply, plus an optional <polygon_update> (star / add / rename / move focus)
  REORDER   after a swap, when the polygon is ordered by the model rather than by embeddings

The prompt text in PROMPT_1_EXAMPLE, PROMPT_2_VALUES and PROMPT_3_POLYGON is Travis's wording,
unchanged from v1. Everything the code needs from the model is asked for in the *_FORMAT blocks,
and the new steps (INVITATIONS, DEEPEN, CHAT, REORDER) are new text. See CLAUDE.md for the
design and READING.md for where the ideas behind the invitation layer come from.

Run:
  python value_search.py                        # Claude via the `claude` command (your own subscription; personal testing only)
  python value_search.py --backend local        # local model via Ollama / LM Studio / any OpenAI-compatible server
  python value_search.py --backend mock         # no model at all; canned replies, for testing the flow
  python value_search.py --backend mock --chat  # ...then keep going in the terminal: pick vertices, rename, chat
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime
from pathlib import Path

try:  # optional: lets you keep keys/settings in a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


OPENING_QUESTION = (
    "Tell me about an activity or hobby you are newly exploring and/or are interested in "
    "and what you want to get better at in that activity."
)

# =============================================================================
# PROMPTS
# =============================================================================
# Travis's bracketed placeholders ({the activity}, {that one aspect}, {an activity}, ...)
# are all mapped to two variables:
#     {activity}  e.g. "bouldering", "playing the guitar"
#     {aspect}    e.g. "grip strength", "fingerpicking speed"
# The hidden EXTRACT step returns both as phrases that already fit the slots
# ("get better at {aspect} in {activity}"), which is what keeps the grammar right
# for any answer without rewriting the sentences.
#
# Placeholders that the MODEL is meant to fill in (like "[other aspects of ...]")
# are in square brackets so Python leaves them alone.
#
# The *_FORMAT blocks are appended after the prompt text. They tell the model how to
# package its answer so the code can read it, and (in v2) they carry the behavioural
# steering, so the prompt text itself stays Travis's wording apart from two typo fixes
# (focues -> focuses, inconceved -> unconceived).

EXTRACT_PROMPT = """A participant was asked: "{question}"

Their answer:
\"\"\"{answer}\"\"\"

Pull out two things:
- "activity": the activity or hobby, as a short noun or gerund phrase that reads naturally in the sentence "I have a friend who wants to get better at X in ___." Examples: "rock climbing", "playing the guitar", "chess".
- "aspect": the one thing they want to get better at, as a short noun phrase that reads naturally in "...wants to get better at ___ in [the activity]." Examples: "grip strength", "fingerpicking speed", "opening theory".
Keep their meaning; only adjust wording so it fits the sentence. If they did not mention one of these, use null.

Return only JSON, nothing else: {"activity": "...", "aspect": "..."}"""


PROMPT_1_EXAMPLE = (
    "Think of an example of a greater good in the activity of {activity} that might be ignored "
    "when one focuses too hard on only improving at the one aspect of {aspect} within {activity}. "
    "Frame it in the grammar of 'if that person focuses too hard on {aspect}, they will miss out "
    "on things like [other aspects of {activity}]'."
)
PROMPT_1_FORMAT = "\n\nReply with only that one sentence."


PROMPT_2_VALUES = """I have a friend who wants to get better at {aspect} in {activity}. I want to challenge the idea that the activity should be pursued within that desire to improve at one such aspect, or in other words, to challenge the consequentialist approach towards {activity}.

With the understanding that all activities have a myriad ways of providing value for the participant that are often unclear and unconceived of by new participants (e.g. Talbot Brewer and dialectical activities), can you help me articulate 10-12 values of {activity} ranging from consequential, concrete aspects (such as the one aspect my friend wants to improve at) to ideas that are beyond just "getting better"—I think this whole getting better thing is overdone and it takes away from getting the value from {activity} itself.

For the 10-12 values, I want one brief sentence describing that value and another sentence or two explaining how it relates to the activity."""

# v2: the last paragraph bans catch-all values (spec §1a). The code backstop is is_vague() + one retry.
PROMPT_2_FORMAT = """

Output format (my code reads your reply, so follow it exactly): return only a JSON array of 10-12 objects and no other text. Include {aspect} itself (or the value closest to it) as one of the items.
[{"name": "a 2-4 word label for the value", "description": "one brief sentence describing the value", "relation": "one or two sentences on how it relates to {activity}"}]

Every value must be something a person could notice or do during a session of {activity}. Do not use catch-all values that apply to every activity, such as "joy", "fun", "enjoyment", "passion", "love of the game", "growth mindset", or "the journey". If a value is about enjoyment, name what is enjoyed."""

PROMPT_2_RETRY_NOTE = """

Your previous list included these catch-all values, which don't belong: {rejected}. Replace each of them with a value specific to {activity} that a person could notice or do during a session, keep the rest, and return the full list again."""


PROMPT_3_POLYGON = """I have a friend who wants to get better at {aspect} in {activity}. I want to challenge the idea that the activity should be pursued within that desire to improve at one such aspect, or in other words, to challenge the consequentialist approach towards {activity}.

Although it is a valid goal to desire improvement in {aspect}, I feel that such a concrete desire limits the way my friend can more broadly appreciate the activity. For example, {example} However, it would be awesome if they could have more fun and experience {activity} where they are. I'm not saying that they should not desire improvement, but rather that there should be a way of engaging with all or more of what {activity} offers instead of having the sole consequential goal of improving at {aspect}.

I have attached to this prompt a list of values about {activity}. Some of them reflect more concrete, consequential values of {activity} (e.g. {aspect}) and others reflect values that may be harder to explore in the activity when focusing on improving at {aspect}.

I want you to represent this list of values into a polygon visualization where the polygon has the same number of edges as the number of values attached to this prompt. Then, arrange at each vertex one of the values. However, don't place the values randomly. Place them adjacently in such a way that each value-item is most adjacent to the two other most similar value-items from the list of {activity} values. The reason is, I want to use this visualization to expand my friend's conception of value in the activity. The goal is to suggest exploring the two adjacent vertices, or at least nearby vertices to the specific vertex that my friend is focusing on to try to expand their conception of value within the activity. My hope is that you can help me articulate some of the values that {activity} offers that my friend might be overlooking, especially including examples of things my friend could be doing or thinking about doing rather than just "getting better." I also hope you can generate an image of my friend's relationship to that activity explaining where they are at the moment and how they can start expanding their conception of value.

ATTACHED LIST OF VALUES ({n_values}):
{values_list}"""

# v2: the message is shorter and order-independent (spec §1b, revised). The "what to try" part now
# comes from the INVITATIONS step below, so the message and the cards never disagree about neighbours.
PROMPT_3_FORMAT = """

Output format: my code draws the polygon image from your answer, so don't try to make an image. Reply in exactly two parts:

<polygon>
{"order": [every value name from the list, exactly once, in the order they go around the polygon; neighbors in this list (and the last and first items) should be the most similar values],
 "current_vertex": "the name of the value my friend is focused on right now"}
</polygon>
<message>
Your response, written directly to my friend in the second person (I'll pass it along), in Markdown, under 300 words, in this order:
1. Under the heading "Your goal, done well": a short, practical take on getting better at {aspect} with a long-term view. Specific to {activity}; no stock phrases such as "it's a journey, not a destination" or "trust the process".
2. Under the heading "Why there's more here": in three to five sentences, what a broader conception of value in {activity} opens up for them, grounded in {activity} itself rather than in generalities about hobbies.
Don't describe the polygon or where they are on it, and don't list things to try; the picture and the cards that go with it do that.
</message>"""


# -----------------------------------------------------------------------------
# v2: the invitation layer. New text; see READING.md for the sources.
# -----------------------------------------------------------------------------
# The four kinds of invitation and where they come from:
#   inversion  - Nguyen, Games: Agency as Art (2020): in "striving play" you take on a goal for the sake
#                of the struggle it gives you, not for the result.
#   constraint - Newell (1986) and Davids, Button & Bennett (2008): the constraints-led approach to skill
#                learning changes the task's conditions so the learner explores rather than being told what
#                to do; Nguyen (2020) says games do the same, forcing "new postures of agency" with temporary rules.
#   attention  - Murdoch, The Sovereignty of Good (1970), after Weil: "a just and loving gaze directed upon
#                an individual reality"; her model for it is learning a language.
#   stance     - Callard, Aspiration (2018): the aspirant becomes someone by modelling herself on that person.
# Why invitations instead of steps: a step has a completion condition and a payoff, which pulls the person
# back into treating the activity as a means to an outcome (Nguyen 2024, "value capture"). An invitation
# can only be deepened, which is the "self-unveiling" character Brewer (2009) gives dialectical activities.
# Why "find" is tentative: MacIntyre, After Virtue (1981), ch. 14: goods internal to a practice can only be
# recognized by those with experience of it, so a label handed to a newcomer is empty until they've been
# there. Callard (2018): the newcomer can still act on "proleptic reasons", provisional versions of reasons
# they expect to grasp later. "find" is written as such a reason, and the "your word for it" field in the
# app lets the person replace the label with what they actually found.

INVITATION_KINDS = ("inversion", "constraint", "attention", "stance")

INVITATION_KINDS_TEXT = """KINDS OF INVITATION (each names a general form, never an outcome):
- inversion: keep the goal they already have, but for one session hold it differently: pursue it for what the pursuit makes them do, not for the result.
- constraint: do the activity with one restriction added or one condition changed. The restriction is concrete; what they find under it is left open.
- attention: while doing the activity, attend closely to one part of its material, its people, or their own experience, without trying to change anything.
- stance: for a while, do the activity the way someone who already cares about this value would do it."""

PROMPT_INVITATIONS = """Someone is getting into {activity}. They want to get better at {aspect}, and that is a fine thing to want. I have a polygon of values that {activity} offers, with the value closest to {aspect} as their focus and the others arranged so that neighbours are the most similar values. "Hops" below is each value's distance around the polygon from their focus.

For each value, write one invitation: something they could begin at their very next session of {activity}, with what they already have, that would put them in the way of that value. An invitation is not a step and not a drill. It has no completion condition: it can be done shallowly or deeply, it can't be finished, and doing it more shows more. It names no outcome, no benefit and no payoff, and it does not connect the value back to {aspect}.

{kinds}

Which kind to use: hops 0, inversion. Hops 1 and 2, constraint or attention (a suggestion is given for each). Hops 3 and beyond, stance. Pick a different kind only if it clearly fits the value better.

Also write, for each value, "find": one sentence on what people who have done {activity} for years tend to find in this value that newcomers can't see yet. Offer it as a provisional reason to try the invitation, not as a promise, and ground it in {activity} rather than in generalities. For values at hops 1 and 2, also write "near": one sentence on how this value sits beside their focus in {activity}, as a neighbour, not as a means to it. Leave "near" empty for the others.

Write to the person, in the second person, in plain words. No pep talk, no stock phrases about journeys or mindset, nothing that would read the same for any other activity.

VALUES ({n_values}):
{values_list}"""

PROMPT_INVITATIONS_FORMAT = """

Output format (my code reads your reply): return only a JSON array with exactly one object per value above, in the same order, and no other text.
[{"value": "the value's name exactly as given", "kind": "inversion|constraint|attention|stance", "invitation": "one sentence", "find": "one sentence", "near": "one sentence, or an empty string"}]"""


PROMPT_DEEPEN = """Someone getting into {activity} started out wanting to get better at {aspect}. They have now chosen to look closer at a neighbouring value on their polygon of values: {value}: {description} {relation}{user_word_note}
Its neighbours on the polygon are {left} and {right}.{existing_note}

{kinds}

Part 1. Write two new invitations for {value}, of two different kinds{kinds_note}. An invitation is something they could begin at their very next session of {activity}, with what they already have. It has no completion condition, names no outcome, benefit or payoff, and does not treat {value} as a way to get better at {aspect}.

Part 2. Write a short message to them, in the second person, in Markdown, under 180 words, in this order:
- what people who have done {activity} for years tend to notice about {value} that newcomers don't (two or three sentences, specific to {activity});
- what to pay attention to while they try the invitations;
- one sentence on how {value} sits beside {left} and {right}.
Plain words. No pep talk, no stock phrases about journeys or mindset."""

PROMPT_DEEPEN_FORMAT = """

Output format: reply in exactly two parts.
<invitations>
[{"kind": "inversion|constraint|attention|stance", "invitation": "one sentence"}, {"kind": "...", "invitation": "one sentence"}]
</invitations>
<message>
the Markdown message
</message>"""


PROMPT_CHAT = """You are continuing a short conversation with someone who is getting into {activity}. They started out wanting to get better at {aspect}. In their own words:
\"\"\"{answer}\"\"\"

They have a polygon of values that {activity} offers. Neighbours on it are the most similar values. Their focus right now is {current}.
VALUES, in polygon order:
{values_list}
Explored so far: {explored}. Marked as resonating: {starred}. On the far side of the polygon from their focus: {far}.

CONVERSATION SO FAR:
{transcript}

Write the next reply. Rules:
- Two to five sentences, plain and direct. Don't narrate their feelings back to them and don't thank them for sharing. Offer an experience or practice in {activity} that fits what they said.
- Wanting to improve at {aspect} is legitimate; never say otherwise. But if they make enjoyment conditional on improving ("I'll have fun once I'm good"), question that gently with one concrete counterexample from {activity}, not a lecture.
- If they describe something they value in {activity} that isn't on the polygon, name it as a value and propose adding it.
- {far_side}
- No stock phrases about journeys, mindset, or trusting the process."""

PROMPT_CHAT_FORMAT = """

Output format: write the reply as plain text. Then, only if one of these happened — they said a value resonates with them, they named a value of {activity} that isn't on the polygon, they gave their own word for a value, or they said where they want to focus now — end with this block (my code reads it; leave it out otherwise):
<polygon_update>
{"star": ["names of values they said resonate"],
 "add": [{"name": "a 2-4 word label", "description": "one brief sentence", "relation": "one or two sentences on how it relates to {activity}", "replaces": "the name of the existing value least like the rest, not their focus and not starred"}],
 "rename": {"existing value name": "their own word for it"},
 "current_vertex": "a value name, only if they said they want to focus there now"}
</polygon_update>
Use value names exactly as given above, and leave out any key you don't need."""


PROMPT_REORDER = """Here are {n_values} values of {activity}. Arrange them around a polygon so that each value sits next to the two values most similar to it (the last is next to the first).

VALUES:
{values_list}"""

PROMPT_REORDER_FORMAT = """

Output format: return only this, and no other text.
<polygon>
{"order": [every value name from the list, exactly once, in polygon order]}
</polygon>"""


# =============================================================================
# MODEL BACKENDS - each .complete() is one independent, stateless call
# =============================================================================
class ClaudeCodeBackend:
    """Sends each prompt through the `claude` command (Claude Code), which uses the Claude
    subscription you're logged into, not an API key. For testing on your own laptop only:
    Anthropic doesn't allow serving other people through a personal plan.
    """

    def __init__(self, model: str, embed_model: str | None = None):
        self.model = model

    def complete(self, prompt: str, step: str = "", max_tokens: int = 0) -> str:
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)  # if a key were set, claude would bill it instead of your plan
        env.pop("CLAUDECODE", None)         # lets this work even when launched from inside Claude Code
        env["MAX_THINKING_TOKENS"] = "0"    # no extended thinking: about 2x faster, same as a plain API call
        result = subprocess.run(
            ["claude", "-p",                      # -p: answer once and exit
             "--model", self.model,
             "--tools", "",                       # no tools: just answer the prompt
             "--system-prompt", "You are a helpful assistant.",  # replace Claude Code's coding prompt
             "--strict-mcp-config",               # skip your connectors (Gmail etc.); faster startup
             "--no-session-persistence"],         # each call is fresh and isn't saved
            input=prompt, capture_output=True, text=True, env=env,
            cwd=tempfile.gettempdir(),            # an empty folder, so it doesn't read this project's CLAUDE.md
        )
        if result.returncode != 0:
            raise RuntimeError(f"{step}: claude command failed:\n{result.stderr or result.stdout}")
        return result.stdout

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None  # the claude command has no embeddings endpoint; the polygon falls back to the model's order


class LocalBackend:
    """Any OpenAI-compatible local server.
    Ollama: http://localhost:11434/v1   LM Studio: http://localhost:1234/v1
    Embeddings (for the polygon order) use the same server; with Ollama: `ollama pull nomic-embed-text`.
    """

    def __init__(self, model: str, base_url: str, embed_model: str | None = None):
        from openai import OpenAI  # pip install openai (only used as a client for the local server)

        self.client = OpenAI(base_url=base_url, api_key=os.getenv("LOCAL_API_KEY", "not-needed"))
        self.model = model
        self.embed_model = embed_model or os.getenv("EMBED_MODEL", "nomic-embed-text")

    def complete(self, prompt: str, step: str = "", max_tokens: int = 4000) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
            reasoning_effort="none",  # turn off Qwen3's "thinking", which made each step take minutes
        )
        return resp.choices[0].message.content or ""

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        try:
            resp = self.client.embeddings.create(model=self.embed_model, input=texts)
            return [d.embedding for d in resp.data]
        except Exception as e:  # model not pulled, server without embeddings, etc.
            print(f"  [warn] embeddings unavailable ({e.__class__.__name__}); using the model's order", file=sys.stderr)
            return None


class MockBackend:
    """Canned replies so you can test the flow and the drawing without a model.
    Replies keyed by step name; a list is cycled through on repeated calls (used for chat).
    The "invite" and "reorder" replies are built from the prompt so they work for any value set,
    and embed() is a bag-of-words so the ordering code runs too."""

    def __init__(self, *_, **__):
        self.model = "mock"
        self.calls: dict[str, int] = {}

    def complete(self, prompt: str, step: str = "", max_tokens: int = 0) -> str:
        n = self.calls.get(step, 0)
        self.calls[step] = n + 1
        if step == "invite":
            return _mock_invitations(prompt)
        if step == "reorder":
            return _mock_reorder(prompt)
        reply = MOCK_REPLIES[step]
        if callable(reply):
            return reply(prompt)
        return reply[n % len(reply)] if isinstance(reply, list) else reply

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return bow_embed(texts)


def make_backend(kind: str, model: str | None, embed_model: str | None = None):
    if kind == "claude":
        return ClaudeCodeBackend(model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"))
    if kind == "local":
        return LocalBackend(
            model or os.getenv("LOCAL_MODEL", "qwen3:8b"),
            os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1"),
            embed_model,
        )
    if kind == "mock":
        return MockBackend()
    raise ValueError(f"unknown backend: {kind}")


# =============================================================================
# HELPERS
# =============================================================================
def fill(template: str, **variables) -> str:
    """Like an f-string, but only replaces {names} we pass in, so JSON examples
    like {"name": ...} inside the prompts don't need escaping."""
    return re.sub(
        r"\{(\w+)\}",
        lambda m: str(variables[m.group(1)]) if m.group(1) in variables else m.group(0),
        template,
    )


def strip_thinking(text: str) -> str:
    """Qwen3 and other reasoning models may include <think>...</think> in the output."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_json(text: str):
    text = strip_thinking(text)
    starts = [i for i in (text.find("["), text.find("{")) if i != -1]
    if not starts:
        raise ValueError("no JSON found")
    obj, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    return obj


def ask_json(backend, prompt: str, step: str, max_tokens: int = 4000, retries: int = 1):
    """Call the model and parse JSON; on a bad reply, ask once more more firmly."""
    raw = ""
    for attempt in range(retries + 1):
        p = prompt if attempt == 0 else prompt + "\n\nReturn ONLY valid JSON. No prose, no code fences."
        raw = backend.complete(p, step=step, max_tokens=max_tokens)
        try:
            return parse_json(raw), raw
        except (ValueError, json.JSONDecodeError):
            print(f"  [warn] {step}: couldn't parse JSON (attempt {attempt + 1})", file=sys.stderr)
    raise RuntimeError(f"{step}: model never returned valid JSON. Last reply:\n{raw}")


def tag(raw: str, name: str) -> str | None:
    """The text inside <name>...</name>, tolerant of a missing closing tag."""
    m = re.search(rf"<{name}>(.*?)(?:</{name}>|$)", raw, flags=re.S)
    return m.group(1).strip() if m else None


def tidy_example(text: str) -> str:
    """Make the one-sentence example slot cleanly into 'For example, {example}'."""
    s = re.sub(r"\s+", " ", strip_thinking(text)).strip().strip("\"'“”").strip()
    s = re.sub(r"\bthat person\b", "my friend", s, flags=re.I)  # prompt 3 talks about "my friend"
    if s[:2].lower() == "if":
        s = "i" + s[1:]
    if s and s[-1] not in ".!?":
        s += "."
    return s


def match_name(s, names: list[str]) -> str | None:
    lookup = {n.lower().strip(): n for n in names}
    key = str(s or "").lower().strip()
    if not key:
        return None
    if key in lookup:
        return lookup[key]
    close = difflib.get_close_matches(key, list(lookup), n=1, cutoff=0.6)
    return lookup[close[0]] if close else None


def repair_order(order, names: list[str]) -> list[str]:
    """Keep the model's ordering but guarantee every value appears exactly once."""
    out: list[str] = []
    for item in order or []:
        n = match_name(item, names)
        if n and n not in out:
            out.append(n)
    out += [n for n in names if n not in out]  # anything the model dropped goes at the end
    return out


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "run"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---- values and the polygon -------------------------------------------------------
# Catch-all values (spec §1a). A name is vague when every content word in it is one of these.
VAGUE_WORDS = {"joy", "fun", "enjoyment", "enjoying", "passion", "happiness", "pleasure", "love", "game",
               "journey", "growth", "mindset", "play", "playfulness", "spirit", "pure", "process", "experience",
               "wellbeing", "positivity"}
STOP_WORDS = {"and", "the", "of", "a", "an", "in", "for", "to", "with", "it", "its", "just", "being", "your", "own"}


def is_vague(name: str) -> bool:
    words = [w for w in re.findall(r"[a-z]+", name.lower()) if w not in STOP_WORDS]
    return bool(words) and all(w in VAGUE_WORDS for w in words)


def display_name(v: dict) -> str:
    """The person's own word for a value, once they've given one; otherwise the model's label."""
    return (v.get("user_name") or v["name"]).strip()


def hops_from(order: list[str], current: str) -> dict[str, int]:
    """Steps around the polygon from the current vertex, for every value."""
    n = len(order)
    i0 = order.index(current)
    return {name: min((k - i0) % n, (i0 - k) % n) for k, name in enumerate(order)}


def neighbours(order: list[str], current: str) -> tuple[str, str]:
    """(counter-clockwise neighbour, clockwise neighbour): the two vertices beside the current one."""
    n = len(order)
    i0 = order.index(current)
    return order[(i0 - 1) % n], order[(i0 + 1) % n]


def suggested_kind(order: list[str], current: str, name: str) -> str:
    """Which kind of invitation to suggest, by distance from the focus (see INVITATION_KINDS_TEXT).
    hops 0: inversion; hops 1-2: constraint on the clockwise side, attention on the other; further: stance."""
    n = len(order)
    i0, k = order.index(current), order.index(name)
    cw, ccw = (k - i0) % n, (i0 - k) % n
    h = min(cw, ccw)
    if h == 0:
        return "inversion"
    if h <= 2:
        return "constraint" if cw <= ccw else "attention"
    return "stance"


def norm_kind(k) -> str:
    return match_name(k, list(INVITATION_KINDS)) or str(k or "").strip().lower() or "constraint"


# ---- ordering by embeddings (spec §2) ----------------------------------------------
def bow_embed(texts: list[str]) -> list[list[float]]:
    """Bag-of-words vectors. Crude, but deterministic and dependency-free; used by the mock backend."""
    import numpy as np

    toks = [re.findall(r"[a-z]+", t.lower()) for t in texts]
    vocab = sorted({w for ws in toks for w in ws if len(w) > 2 and w not in STOP_WORDS})
    idx = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(texts), max(1, len(vocab))))
    for r, ws in enumerate(toks):
        for w in ws:
            if w in idx:
                X[r, idx[w]] += 1
    return X.tolist()


def cosine_matrix(vectors):
    import numpy as np

    X = np.asarray(vectors, dtype=float)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X @ X.T


def cycle_score(cycle: list[int], S) -> float:
    """Summed similarity of neighbouring vertices around the cycle (the last is next to the first)."""
    n = len(cycle)
    return float(sum(S[cycle[i], cycle[(i + 1) % n]] for i in range(n)))


def two_opt(cycle: list[int], S) -> list[int]:
    """Reverse segments while that raises the neighbour similarity (2-opt on a max-weight tour)."""
    n = len(cycle)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n if i > 0 else n - 1):
                a, b = cycle[i], cycle[i + 1]
                c, d = cycle[j], cycle[(j + 1) % n]
                if S[a, c] + S[b, d] > S[a, b] + S[c, d] + 1e-12:
                    cycle[i + 1:j + 1] = reversed(cycle[i + 1:j + 1])
                    improved = True
    return cycle


def best_cycle(S) -> tuple[list[int], float]:
    """Greedy nearest-neighbour from every start, each polished with 2-opt; keep the best.
    n is at most 12, so this is instant."""
    n = len(S)
    best, best_s = list(range(n)), -math.inf
    for start in range(n):
        cyc, left = [start], set(range(n)) - {start}
        while left:
            last = cyc[-1]
            nxt = max(left, key=lambda j: S[last, j])
            cyc.append(nxt)
            left.remove(nxt)
        cyc = two_opt(cyc, S)
        s = cycle_score(cyc, S)
        if s > best_s:
            best, best_s = cyc, s
    return best, best_s


def order_by_embeddings(values: list[dict], backend):
    """(order, score, S) from the backend's embeddings, or None if it can't embed."""
    embed = getattr(backend, "embed", None)
    if not embed:
        return None
    vecs = embed([f"{v['name']}: {v.get('description', '')} {v.get('relation', '')}".strip() for v in values])
    if not vecs or len(vecs) != len(values):
        return None
    S = cosine_matrix(vecs)
    cyc, score = best_cycle(S)
    return [values[i]["name"] for i in cyc], score, S


def score_order(order: list[str], names: list[str], S) -> float:
    idx = {n: i for i, n in enumerate(names)}
    return cycle_score([idx[n] for n in order], S)


# =============================================================================
# THE PIPELINE: the first search
# =============================================================================
def extract(backend, answer: str) -> tuple[str | None, str | None]:
    data, _ = ask_json(backend, fill(EXTRACT_PROMPT, question=OPENING_QUESTION, answer=answer), "extract", 500)
    return data.get("activity"), data.get("aspect")


def run_prompt_1(backend, activity: str, aspect: str) -> tuple[str, str]:
    prompt = fill(PROMPT_1_EXAMPLE + PROMPT_1_FORMAT, activity=activity, aspect=aspect)
    raw = backend.complete(prompt, step="example", max_tokens=1000)
    return tidy_example(raw), prompt


def _clean_values(data) -> list[dict]:
    values, seen = [], set()
    for v in data if isinstance(data, list) else []:
        if isinstance(v, dict) and v.get("name") and v["name"].lower() not in seen:
            seen.add(v["name"].lower())
            values.append({"name": v["name"].strip(), "description": (v.get("description") or "").strip(),
                           "relation": (v.get("relation") or "").strip()})
    return values


def run_prompt_2(backend, activity: str, aspect: str) -> tuple[list[dict], str]:
    """Prompt 2, with the v2 backstop: if any value is a catch-all, ask once more naming the rejects."""
    prompt = fill(PROMPT_2_VALUES + PROMPT_2_FORMAT, activity=activity, aspect=aspect)
    data, _ = ask_json(backend, prompt, "values", 4000)
    values = _clean_values(data)
    vague = [v["name"] for v in values if is_vague(v["name"])]
    if vague:
        print(f"  [warn] prompt 2 returned catch-all values {vague}; asking again", file=sys.stderr)
        retry = prompt + fill(PROMPT_2_RETRY_NOTE, rejected=", ".join(vague), activity=activity)
        data, _ = ask_json(backend, retry, "values", 4000)
        values = _clean_values(data)
        still = [v["name"] for v in values if is_vague(v["name"])]
        if still and len(values) - len(still) >= 8:
            values = [v for v in values if not is_vague(v["name"])]
        elif still:
            print(f"  [warn] keeping catch-all values {still}: too few others", file=sys.stderr)
    if len(values) < 3:
        raise RuntimeError("prompt 2 returned too few values to make a polygon")
    if not 10 <= len(values) <= 12:
        print(f"  [warn] prompt 2 returned {len(values)} values (asked for 10-12)", file=sys.stderr)
    return values, prompt


def values_list_text(values: list[dict], with_user_words: bool = False) -> str:
    lines = []
    for i, v in enumerate(values, 1):
        name = v["name"]
        if with_user_words and v.get("user_name"):
            name += f' (their own word for it: "{v["user_name"]}")'
        lines.append(f"{i}. {name}: {v.get('description', '')} {v.get('relation', '')}".strip())
    return "\n".join(lines)


def run_prompt_3(backend, activity, aspect, example, values) -> tuple[dict, str, str]:
    prompt = fill(PROMPT_3_POLYGON + PROMPT_3_FORMAT, activity=activity, aspect=aspect, example=example,
                  n_values=len(values), values_list=values_list_text(values))
    raw = strip_thinking(backend.complete(prompt, step="polygon", max_tokens=8000))

    poly = tag(raw, "polygon")
    try:
        layout = parse_json(poly) if poly else parse_json(raw)
        if not isinstance(layout, dict):
            layout = {}
    except (ValueError, json.JSONDecodeError):
        print("  [warn] polygon: couldn't parse layout; using prompt-2 order", file=sys.stderr)
        layout = {}
    message = tag(raw, "message") or re.sub(r"<polygon>.*?</polygon>", "", raw, flags=re.S).strip()

    names = [v["name"] for v in values]
    order = repair_order(layout.get("order"), names)
    current = (match_name(layout.get("current_vertex", ""), names)
               or match_name(aspect, names) or order[0])
    return {"order": order, "current_vertex": current, "message": message}, prompt, raw


def run_invitations(backend, run: dict, only: list[str] | None = None) -> str:
    """Hidden 4: one invitation per value (or per value in `only`), written into each value dict as
    v["invitations"] = [{kind, invitation}], v["find"], v["near"]. Returns the filled prompt."""
    order, current = run["order"], run["current_vertex"]
    hops = hops_from(order, current)
    targets = [v for v in run["values"] if only is None or v["name"] in only]
    targets.sort(key=lambda v: hops[v["name"]])
    lines = []
    for i, v in enumerate(targets, 1):
        kind = suggested_kind(order, current, v["name"])
        lines.append(f"{i}. {v['name']} (hops {hops[v['name']]}, suggested kind: {kind}): "
                     f"{v.get('description', '')} {v.get('relation', '')}".strip())
    prompt = fill(PROMPT_INVITATIONS + PROMPT_INVITATIONS_FORMAT, activity=run["activity"], aspect=run["aspect"],
                  kinds=INVITATION_KINDS_TEXT, n_values=len(targets), values_list="\n".join(lines))
    data, _ = ask_json(backend, prompt, "invite", 6000)
    names = [v["name"] for v in targets]
    by_name = {v["name"]: v for v in targets}
    filled = set()
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not item.get("invitation"):
            continue
        n = match_name(item.get("value", ""), names)
        if not n or n in filled:
            continue
        filled.add(n)
        v = by_name[n]
        v.setdefault("invitations", []).append({"kind": norm_kind(item.get("kind")),
                                                "invitation": str(item["invitation"]).strip()})
        if item.get("find"):
            v["find"] = str(item["find"]).strip()
        if item.get("near") and hops[n] in (1, 2):
            v["near"] = str(item["near"]).strip()
    missing = [n for n in names if n not in filled]
    if missing:
        print(f"  [warn] invitations missing for {missing}", file=sys.stderr)
    return prompt


def new_run(backend_name, final_llm, hidden_llm, answer, activity, aspect, out="runs") -> dict:
    """The run dict is the whole state of a session: it's what session.json holds, what the
    website keeps in st.session_state, and what every later step reads and updates."""
    run_dir = Path(out) / f"{datetime.now():%Y%m%d-%H%M%S}-{slugify(activity)}"
    return {
        "version": 2, "created": now(), "run_dir": str(run_dir),
        "backend": backend_name, "final_model": final_llm.model, "hidden_model": hidden_llm.model,
        "answer": answer, "activity": activity, "aspect": aspect, "example": "",
        "values": [], "order": [], "order_mode": "", "order_model": [], "order_embed": None, "similarity": {},
        "current_vertex": "", "explored": [], "starred": [],
        "message": "", "focused": [], "chat": [], "turns": [],
        "prompts": {}, "raw": {},
    }


def run_search(backend_name, final_llm, hidden_llm, answer, activity, aspect, out="runs",
               order_mode="auto") -> dict:
    """Hidden steps 1-4, then draw the polygon and save the run folder.
    Shared by the terminal version (main below) and the website (app.py). Returns the run dict.
    order_mode: "embed" (fall back to the model if the backend can't embed), "model", or "auto" (= embed)."""
    run = new_run(backend_name, final_llm, hidden_llm, answer, activity, aspect, out)

    # ---- hidden 1: prompt 1 -> example (kept as a variable for prompt 3) ----------
    run["example"], p1 = run_prompt_1(hidden_llm, activity, aspect)

    # ---- hidden 2: prompt 2 -> 10-12 values -----------------------------------------
    run["values"], p2 = run_prompt_2(hidden_llm, activity, aspect)
    names = [v["name"] for v in run["values"]]

    # ---- order by embeddings, if asked for and available ----------------------------
    emb = order_by_embeddings(run["values"], hidden_llm) if order_mode != "model" else None

    # ---- hidden 3: prompt 3 -> polygon order + current vertex + message -----------
    result, p3, raw3 = run_prompt_3(final_llm, activity, aspect, run["example"], run["values"])
    run["order_model"], run["current_vertex"], run["message"] = result["order"], result["current_vertex"], result["message"]
    if emb:
        order_embed, score_embed, S = emb
        run["order_embed"] = order_embed
        run["similarity"] = {"embed_order": round(score_embed, 4), "model_order": round(score_order(result["order"], names, S), 4)}
        run["order"], run["order_mode"] = order_embed, "embed"
    else:
        run["order"], run["order_mode"] = result["order"], "model"

    # ---- hidden 4: invitations for every value ------------------------------------
    p4 = run_invitations(final_llm, run)

    run["prompts"] = {"prompt_1": p1, "prompt_2": p2, "prompt_3": p3, "invitations": p4}
    run["raw"] = {"prompt_3": raw3}
    log_turn(run, "search", activity=activity, aspect=aspect, order_mode=run["order_mode"])
    save_run(run)
    return run


# =============================================================================
# AFTER THE RESULT: deepen, chat, rename
# =============================================================================
def log_turn(run: dict, kind: str, **fields) -> None:
    run.setdefault("turns", []).append({"time": now(), "type": kind, **fields})


def rename_value(run: dict, name: str, word: str) -> None:
    """'Your word for it': the person replaces the model's label with what they found there."""
    names = [v["name"] for v in run["values"]]
    n = match_name(name, names)
    if not n:
        raise ValueError(f"no value called {name!r}")
    v = next(v for v in run["values"] if v["name"] == n)
    word = (word or "").strip()
    old = v.get("user_name", "")
    if word:
        v["user_name"] = word
    else:
        v.pop("user_name", None)
    log_turn(run, "rename", value=n, word=word, previous=old)
    save_run(run)


def deepen(run: dict, backend, name: str) -> str:
    """The person picks a vertex: focus moves there (the order stays, so the polygon rotates rather
    than reshuffling), the vertex counts as explored, and one stateless call writes two more invitations
    for it plus a short focused message."""
    names = [v["name"] for v in run["values"]]
    n = match_name(name, names)
    if not n:
        raise ValueError(f"no value called {name!r}")
    run["current_vertex"] = n
    if n not in run["explored"]:
        run["explored"].append(n)
    v = next(v for v in run["values"] if v["name"] == n)
    left, right = neighbours(run["order"], n)
    have = v.get("invitations", [])
    kinds_left = [k for k in INVITATION_KINDS if k not in {i["kind"] for i in have}]
    prompt = fill(
        PROMPT_DEEPEN + PROMPT_DEEPEN_FORMAT,
        activity=run["activity"], aspect=run["aspect"], value=n, description=v.get("description", ""),
        relation=v.get("relation", ""), left=left, right=right, kinds=INVITATION_KINDS_TEXT,
        user_word_note=f' They call it "{v["user_name"]}".' if v.get("user_name") else "",
        existing_note=(" They already have these invitations for it: "
                       + " / ".join(f"({i['kind']}) {i['invitation']}" for i in have)) if have else "",
        kinds_note=f" (choose from: {', '.join(kinds_left)})" if 0 < len(kinds_left) < 4 else "",
    )
    raw = strip_thinking(backend.complete(prompt, step="deepen", max_tokens=3000))
    added = []
    try:
        items = parse_json(tag(raw, "invitations") or "[]")
    except (ValueError, json.JSONDecodeError):
        items = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("invitation"):
            inv = {"kind": norm_kind(item.get("kind")), "invitation": str(item["invitation"]).strip()}
            if inv["invitation"] not in {i["invitation"] for i in v.get("invitations", [])}:
                v.setdefault("invitations", []).append(inv)
                added.append(inv)
    message = tag(raw, "message") or re.sub(r"<invitations>.*?</invitations>", "", raw, flags=re.S).strip()
    run["focused"].append({"value": n, "message": message, "time": now()})
    log_turn(run, "deepen", value=n, invitations_added=added, message=message, prompt=prompt)
    save_run(run)
    return message


def far_side(run: dict) -> list[str]:
    hops = hops_from(run["order"], run["current_vertex"])
    return [n for n in run["order"] if hops[n] >= 3]


def build_chat_prompt(run: dict) -> str:
    by_name = {v["name"]: v for v in run["values"]}
    ordered = [by_name[n] for n in run["order"]]
    turns = run["chat"][-10:]
    transcript = "\n".join(f"{'Them' if t['role'] == 'user' else 'You'}: {t['text']}" for t in turns) or "(nothing yet)"
    far = far_side(run)
    user_text = " ".join(t["text"].lower() for t in run["chat"] if t["role"] == "user")
    mentioned_far = any(n.lower() in user_text for n in far)
    replies = sum(1 for t in run["chat"] if t["role"] == "assistant")
    if far and replies < 2 and not mentioned_far:
        far_side_rule = (f"End with one short question asking whether any value on the far side of the polygon "
                         f"({', '.join(far)}) catches their interest, even though it isn't near their focus.")
    else:
        far_side_rule = "Don't ask about the far side of the polygon again; respond to what they said."
    return fill(
        PROMPT_CHAT + PROMPT_CHAT_FORMAT,
        activity=run["activity"], aspect=run["aspect"], answer=run["answer"], current=run["current_vertex"],
        values_list=values_list_text(ordered, with_user_words=True),
        explored=", ".join(run["explored"]) or "none", starred=", ".join(run["starred"]) or "none",
        far=", ".join(far) or "none", transcript=transcript, far_side=far_side_rule,
    )


def apply_polygon_update(run: dict, update: dict, backend) -> dict:
    """Enforce the rules on a <polygon_update> from the chat step (spec §5):
    - star: only existing values
    - rename: only existing values, and the word must be non-empty
    - add: at most 2 per turn; each must replace an existing value, unless the polygon has fewer than
      12 vertices, in which case it is appended; the focus, starred and renamed values can't be replaced
    - current_vertex: only an existing value; moving there counts as exploring it
    After a swap the polygon is re-ordered (embeddings, or the model) and the new values get invitations.
    Returns what was actually applied."""
    applied = {"star": [], "add": [], "rename": {}, "current_vertex": None, "dropped": []}
    if not isinstance(update, dict):
        return applied
    names = [v["name"] for v in run["values"]]
    by_name = {v["name"]: v for v in run["values"]}

    for s in update.get("star") or []:
        n = match_name(s, names)
        if n and n not in run["starred"]:
            run["starred"].append(n)
            applied["star"].append(n)

    for old, word in (update.get("rename") or {}).items() if isinstance(update.get("rename"), dict) else []:
        n = match_name(old, names)
        if n and str(word or "").strip():
            by_name[n]["user_name"] = str(word).strip()
            applied["rename"][n] = by_name[n]["user_name"]

    protected = {run["current_vertex"], *run["starred"], *[v["name"] for v in run["values"] if v.get("user_name")]}
    for item in (update.get("add") or [])[:2]:
        if not isinstance(item, dict) or not str(item.get("name") or "").strip():
            continue
        new = {"name": str(item["name"]).strip(), "description": str(item.get("description") or "").strip(),
               "relation": str(item.get("relation") or "").strip()}
        if match_name(new["name"], names) or is_vague(new["name"]):
            applied["dropped"].append(new["name"])
            continue
        replaces = match_name(item.get("replaces", ""), names)
        if replaces in protected:
            replaces = None
        if replaces:
            i = names.index(replaces)
            run["values"][i] = new
            run["order"][run["order"].index(replaces)] = new["name"]
            names[i] = new["name"]
            applied["add"].append({"name": new["name"], "replaces": replaces})
            log_turn(run, "swap", old=replaces, new=new["name"])
        elif len(run["values"]) < 12:
            run["values"].append(new)
            run["order"].append(new["name"])
            names.append(new["name"])
            applied["add"].append({"name": new["name"], "replaces": None})
            log_turn(run, "swap", old=None, new=new["name"])
        else:
            applied["dropped"].append(new["name"])
        protected.add(new["name"])

    cv = match_name(update.get("current_vertex", ""), names)
    if cv and cv != run["current_vertex"]:
        run["current_vertex"] = cv
        applied["current_vertex"] = cv
        if cv not in run["explored"]:
            run["explored"].append(cv)

    if applied["add"]:
        reorder(run, backend)
        run_invitations(backend, run, only=[a["name"] for a in applied["add"]])
    return applied


def reorder(run: dict, backend) -> None:
    """Re-order the polygon after its values changed. Embeddings when that's how it was ordered
    (and the backend can embed); otherwise one small model call."""
    names = [v["name"] for v in run["values"]]
    current = run["current_vertex"]
    emb = order_by_embeddings(run["values"], backend) if run.get("order_mode") == "embed" else None
    if emb:
        order, score, _ = emb
        run["order"], run["order_embed"] = order, order
        run["similarity"]["embed_order"] = round(score, 4)
    else:
        prompt = fill(PROMPT_REORDER + PROMPT_REORDER_FORMAT, activity=run["activity"], n_values=len(names),
                      values_list=values_list_text(run["values"]))
        raw = strip_thinking(backend.complete(prompt, step="reorder", max_tokens=1500))
        try:
            layout = parse_json(tag(raw, "polygon") or raw)
        except (ValueError, json.JSONDecodeError):
            layout = {}
        run["order"] = repair_order(layout.get("order") if isinstance(layout, dict) else None, names)
        run["order_model"] = list(run["order"])
    if current not in run["order"]:
        run["current_vertex"] = run["order"][0]


def chat_turn(run: dict, backend, text: str) -> tuple[str, dict]:
    """One chat turn: a single stateless call built from the saved run. Returns (reply, applied update).
    The <polygon_update> block, if any, is stripped from the reply and applied with the rules above."""
    text = text.strip()
    run["chat"].append({"role": "user", "text": text, "time": now()})
    prompt = build_chat_prompt(run)
    raw = strip_thinking(backend.complete(prompt, step="chat", max_tokens=1500))
    reply = re.sub(r"<polygon_update>.*", "", raw, flags=re.S).strip()
    block = tag(raw, "polygon_update")
    update = {}
    if block:
        try:
            update = parse_json(block)
        except (ValueError, json.JSONDecodeError):
            print("  [warn] chat: couldn't parse <polygon_update>; ignoring it", file=sys.stderr)
            update = {}
    applied = apply_polygon_update(run, update, backend) if update else {}
    run["chat"].append({"role": "assistant", "text": reply, "applied": applied, "time": now()})
    log_turn(run, "chat", user=text, reply=reply, update=update, applied=applied)
    save_run(run)
    return reply, applied


# =============================================================================
# SAVING, LOADING, RENDERING TO MARKDOWN
# =============================================================================
def card_markdown(run: dict, name: str, heading: str) -> str:
    v = next(v for v in run["values"] if v["name"] == name)
    star = " ★" if name in run["starred"] else ""
    title = display_name(v) + (f" (was: {v['name']})" if v.get("user_name") else "")
    out = [f"**{heading} · {title}{star}**", f"{v.get('description', '')} {v.get('relation', '')}".strip()]
    for inv in v.get("invitations", []):
        out.append(f"- *{inv['kind']}* — {inv['invitation']}")
    if v.get("find"):
        out.append(f"*What people find there:* {v['find']}")
    if v.get("near"):
        out.append(f"*Next to your focus:* {v['near']}")
    return "\n\n".join(out)


def cards_markdown(run: dict) -> str:
    """The focus card, the two neighbours, and the two further around, as Markdown."""
    order, current = run["order"], run["current_vertex"]
    hops = hops_from(order, current)
    left, right = neighbours(order, current)
    parts = [card_markdown(run, current, "Your focus"),
             card_markdown(run, left, "Next to you"), card_markdown(run, right, "Next to you")]
    for n in order:
        if hops[n] == 2:
            parts.append(card_markdown(run, n, "Further around"))
    return "\n\n---\n\n".join(parts)


def message_markdown(run: dict) -> str:
    parts = [f"# Values in {run['activity']}", cards_markdown(run)]
    for f in reversed(run.get("focused", [])):
        parts.append(f"## Looking closer at {f['value']}\n\n{f['message']}")
    parts.append(run["message"])
    return "\n\n".join(parts)


def save_run(run: dict) -> Path:
    """Redraw the polygon and write message.md + session.json. Called after every change."""
    run_dir = Path(run["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    img = run_dir / "polygon.png"
    draw_polygon(run["values"], run["order"], run["current_vertex"], run["activity"], img,
                 explored=set(run["explored"]), starred=set(run["starred"]))
    (run_dir / "message.md").write_text(message_markdown(run), encoding="utf-8")
    (run_dir / "session.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return img


def load_run(path: str | Path) -> dict:
    """Reopen a saved run (session.json) so the conversation can continue later."""
    path = Path(path)
    run = json.loads(path.read_text(encoding="utf-8"))
    run["run_dir"] = str(path.parent)
    for key, default in (("explored", []), ("starred", []), ("focused", []), ("chat", []), ("turns", [])):
        run.setdefault(key, default)
    return run


def list_runs(out: str | Path = "runs") -> list[Path]:
    """Run folders that have a session.json, newest first."""
    root = Path(out)
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "session.json").exists()), key=lambda p: p.name, reverse=True)


def save_notes(run: dict, text: str) -> Path:
    """Researcher notes live next to the run they describe."""
    path = Path(run["run_dir"]) / "notes.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_notes(run: dict) -> str:
    path = Path(run["run_dir"]) / "notes.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


# =============================================================================
# DRAWING
# =============================================================================
# ordinal blue ramp: darker = closer to the focus
INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
RAMP = {0: "#104281", 1: "#2a78d6", 2: "#6da7ec"}
FAR = "#b9b8b2"


def draw_polygon(values: list[dict], order: list[str], current: str, activity: str, path: Path,
                 explored=(), starred=()) -> None:
    """One vertex per value; neighbours are the most similar values; the focus is rotated to the top.
    explored: vertices the person has looked closer at (drawn with a ring).
    starred: vertices the person said resonate (drawn with a star)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly

    explored, starred = set(explored), set(starred)
    by_name = {v["name"]: v for v in values}
    n = len(order)
    i0 = order.index(current)
    ring = order[i0:] + order[:i0]  # rotate so the focus sits at the top
    angles = [math.pi / 2 - 2 * math.pi * k / n for k in range(n)]
    pts = [(math.cos(a), math.sin(a)) for a in angles]
    hops = [min(k, n - k) for k in range(n)]  # steps around the polygon from the focus

    fig = plt.figure(figsize=(14, 8.2), facecolor=SURFACE)
    ax = fig.add_axes([0.02, 0.04, 0.56, 0.84])
    side = fig.add_axes([0.60, 0.04, 0.38, 0.84])
    for a in (ax, side):
        a.set_facecolor(SURFACE)
        a.axis("off")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.45, 1.6)
    ax.set_aspect("equal")

    # whole polygon = everything the activity offers; shaded wedge = the next ring to explore
    ax.add_patch(Poly(pts, closed=True, facecolor="#f0efec", edgecolor="#d6d5cf", lw=1.5, zorder=1))
    wedge = [pts[-1], pts[0], pts[1], (0, 0)]
    ax.add_patch(Poly(wedge, closed=True, facecolor=RAMP[1], alpha=0.14, edgecolor="none", zorder=2))
    for k in (1, n - 1):  # edges out from the focus to the two adjacent values
        ax.annotate("", xy=pts[k], xytext=pts[0], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=RAMP[1], lw=2.2, mutation_scale=16,
                                    shrinkA=10, shrinkB=12))
    for a, b in ((1, 2), (n - 1, n - 2)):  # then a dashed hint further around
        ax.annotate("", xy=pts[b], xytext=pts[a], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=RAMP[2], lw=1.6, ls="--", mutation_scale=13,
                                    shrinkA=9, shrinkB=10))

    for k, (name, (x, y), h) in enumerate(zip(ring, pts, hops)):
        color = RAMP.get(h, FAR)
        size = {0: 380, 1: 220, 2: 150}.get(h, 100)
        if name in explored:  # a ring around vertices the person has looked closer at
            ax.scatter([x], [y], s=size * 2.6, facecolors="none", edgecolors=color if h <= 2 else INK_2,
                       linewidths=1.4, zorder=3.5)
        ax.scatter([x], [y], s=size, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
        lx, ly = 1.17 * x, 1.17 * y
        ha = "left" if x > 0.2 else "right" if x < -0.2 else "center"
        va = "bottom" if y > 0.85 else "top" if y < -0.85 else "center"
        label = ("★ " if name in starred else "") + display_name(by_name[name])
        label = textwrap.fill(label, 18)
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=11.5 if h <= 1 else 10.5,
                fontweight="bold" if h == 0 else "normal", color=INK if h <= 2 else INK_2, zorder=5)

    fig.text(0.03, 0.95, f"Values in {activity}", fontsize=19, fontweight="bold", color=INK)
    fig.text(0.03, 0.915, "Neighbouring vertices are the most similar values. Start with the two next to your focus, then keep going around.",
             fontsize=11, color=INK_2)

    # side panel: what each highlighted vertex means, and its first invitation
    def block(y, heading, name, color, width=60):
        v = by_name[name]
        side.scatter([0.015], [y - 0.012], s=90, color=color, transform=side.transAxes, clip_on=False)
        title = display_name(v) + ("  ★" if name in starred else "")
        side.text(0.05, y, f"{heading}  ·  {title}", transform=side.transAxes, fontsize=12,
                  fontweight="bold", color=INK, va="top")
        if v.get("user_name"):  # their word replaced the label; keep the original visible, small
            side.text(0.98, y - 0.004, f"was: {v['name']}", transform=side.transAxes, fontsize=8.5,
                      color=INK_2, va="top", ha="right", style="italic")
        body = textwrap.fill(f"{v.get('description', '')} {v.get('relation', '')}".strip(), width)
        side.text(0.05, y - 0.045, body, transform=side.transAxes, fontsize=10, color=INK_2, va="top",
                  linespacing=1.35)
        y -= 0.045 + 0.032 * (body.count("\n") + 1)
        invs = v.get("invitations") or []
        if invs:
            inv = textwrap.fill(f"{invs[0]['kind']}: {invs[0]['invitation']}", width)
            side.text(0.05, y - 0.012, inv, transform=side.transAxes, fontsize=10, color=RAMP[0], va="top",
                      style="italic", linespacing=1.35)
            y -= 0.012 + 0.032 * (inv.count("\n") + 1)
        return y - 0.04

    y = 0.98
    y = block(y, "Your focus", ring[0], RAMP[0])
    y = block(y, "Next to you", ring[-1], RAMP[1])  # the vertex on the left of the picture first
    y = block(y, "Next to you", ring[1], RAMP[1])
    further = [display_name(by_name[ring[-2]]), display_name(by_name[ring[2]])] if n > 4 else []
    if further and y > 0.04:
        side.text(0.05, y, "Then further around:  " + ",  ".join(further), transform=side.transAxes,
                  fontsize=10.5, color=INK_2, va="top", style="italic")

    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


# =============================================================================
# CLI
# =============================================================================
def open_file(path: Path) -> None:
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def show_markdown(md: str) -> None:
    try:
        from rich.console import Console
        from rich.markdown import Markdown

        Console().print(Markdown(md))
    except ImportError:
        print(md)


def chat_loop(run: dict, backend, open_images: bool) -> None:
    """A tiny terminal version of the website's interactions, for testing without Streamlit."""
    names = [v["name"] for v in run["values"]]
    print("\nKeep going. Type a message to chat, or:\n"
          "  /pick <value>            look closer at a vertex (focus moves there)\n"
          "  /word <value> = <word>   your own word for a value\n"
          "  /cards                   show the cards again      /quit\n")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in ("/quit", "/q", "/exit"):
            return
        if line == "/cards":
            show_markdown(cards_markdown(run))
            continue
        if line.startswith("/pick "):
            n = match_name(line[6:], names)
            if not n:
                print(f"  no value called {line[6:]!r}; values: {', '.join(names)}")
                continue
            show_markdown(deepen(run, backend, n))
            show_markdown(cards_markdown(run))
        elif line.startswith("/word "):
            if "=" not in line:
                print("  usage: /word <value> = <your word>")
                continue
            value, word = line[6:].split("=", 1)
            n = match_name(value.strip(), names)
            if not n:
                print(f"  no value called {value.strip()!r}")
                continue
            rename_value(run, n, word)
            print(f"  {n} is now labelled {word.strip()!r}")
        else:
            reply, applied = chat_turn(run, backend, line)
            show_markdown(reply)
            if any(applied.get(k) for k in ("star", "add", "rename", "current_vertex")):
                print(f"  [polygon updated: {json.dumps(applied)}]")
            names = [v["name"] for v in run["values"]]
        if open_images:
            open_file(Path(run["run_dir"]) / "polygon.png")


def main() -> None:
    ap = argparse.ArgumentParser(description="Dialectical activity value search (v2)")
    ap.add_argument("--backend", choices=["claude", "local", "mock"], default=os.getenv("LLM_BACKEND", "claude"))
    ap.add_argument("--model", help="model for the participant-facing steps (and hidden steps unless --hidden-model)")
    ap.add_argument("--hidden-model", help="optional cheaper/faster model for the hidden steps")
    ap.add_argument("--embed-model", help="embedding model on the local server (default: nomic-embed-text)")
    ap.add_argument("--order", choices=["auto", "embed", "model"], default=os.getenv("ORDER_MODE", "auto"),
                    help="how to order the polygon: embeddings when available (auto/embed) or the model")
    ap.add_argument("--answer", help="skip the interactive question and use this answer")
    ap.add_argument("--out", default="runs", help="folder to save each run in")
    ap.add_argument("--no-open", action="store_true", help="don't open the polygon image automatically")
    ap.add_argument("--chat", action="store_true", help="after the result, keep going in the terminal")
    args = ap.parse_args()

    final_llm = make_backend(args.backend, args.model, args.embed_model)
    hidden_llm = make_backend(args.backend, args.hidden_model, args.embed_model) if args.hidden_model else final_llm

    # ---- visible: opening question ------------------------------------------------
    print(f"\n{OPENING_QUESTION}\n")
    answer = args.answer or input("> ").strip()
    if args.answer:
        print(f"> {answer}")

    # ---- hidden 0: pull out {activity} and {aspect} -------------------------------
    activity, aspect = extract(hidden_llm, answer)
    while not activity:
        activity = input("\nWhat's the activity or hobby?\n> ").strip()
    while not aspect:
        aspect = input(f"\nWhat's one thing you want to get better at in {activity}?\n> ").strip()

    print("\nThinking about what else this activity might hold for you…", flush=True)
    run = run_search(args.backend, final_llm, hidden_llm, answer, activity, aspect, args.out, args.order)

    print()
    show_markdown(cards_markdown(run))
    print()
    show_markdown(run["message"])
    img = Path(run["run_dir"]) / "polygon.png"
    print(f"\nPolygon saved to {img}  (order: {run['order_mode']}"
          + (f", neighbour similarity {run['similarity']}" if run["similarity"] else "") + ")")
    if not args.no_open:
        open_file(img)
    if args.chat:
        chat_loop(run, final_llm, open_images=not args.no_open)


# =============================================================================
# MOCK DATA (for --backend mock)
# =============================================================================
_MOCK_VALUES = [
    {"name": "Grip strength", "description": "The capacity to hold smaller and smaller holds for longer.",
     "relation": "Finger strength opens up harder problems, which is why it's the first thing most new boulderers chase."},
    {"name": "Tendon and body care", "description": "Listening to your body and training in a way you can sustain.",
     "relation": "Fingers adapt slowly; climbers who last learn rest, warm-ups and patience as part of the craft."},
    {"name": "Footwork", "description": "Placing your feet precisely and trusting them.",
     "relation": "Good feet take weight off your hands, so they quietly do much of the work grip gets credit for."},
    {"name": "Movement efficiency", "description": "Climbing with the least wasted effort.",
     "relation": "Hips close to the wall and straight arms let you climb longer and more smoothly."},
    {"name": "Flow", "description": "Full absorption in movement, where thinking falls away.",
     "relation": "On problems slightly below your limit, bouldering can become a kind of moving meditation."},
    {"name": "Movement aesthetics", "description": "Appreciating how a sequence looks and feels, not just whether it goes.",
     "relation": "Climbers talk about beautiful moves; style becomes its own reason to repeat a problem."},
    {"name": "Creative setting", "description": "Inventing your own problems and eliminates.",
     "relation": "Making up climbs on the spray wall turns you from consumer of problems into author of them."},
    {"name": "Route reading", "description": "Seeing the solution in the holds before you leave the ground.",
     "relation": "Reading a problem is a puzzle-solving pleasure that gets richer as your movement vocabulary grows."},
    {"name": "Connection to place", "description": "Relating to rock, landscape and the history of an area.",
     "relation": "Outdoor bouldering ties climbing to particular boulders, seasons and the people who climbed them first."},
    {"name": "Community and shared beta", "description": "Belonging to a group that works problems together.",
     "relation": "Sessions are social; spotting, cheering and trading beta are central to how bouldering is done."},
    {"name": "Facing fear", "description": "Committing to moves that feel scary and learning how to fall.",
     "relation": "Highballs and dynamic moves teach a practical courage that carries well beyond the gym."},
    {"name": "Projecting persistence", "description": "Returning to one hard problem over many sessions.",
     "relation": "Projecting teaches patience and the satisfaction of slow, hard-won understanding."},
]

_MOCK_INVITATION_BY_KIND = {
    "inversion": "Keep the goal you came with for one session, but hold it for what it makes you do: notice every hold where your fingers have to decide something.",
    "constraint": "For a session, you may only use the biggest holds you can find, and see what the climbing becomes.",
    "attention": "Pick one wall and watch what every other climber does with their feet before you touch it.",
    "stance": "Climb one session the way someone who comes for the people would: spot everyone, work every problem out loud, and leave when they leave.",
}


def _mock_invitations(prompt: str) -> str:
    """Build one invitation per value listed in the prompt, so the mock works after swaps too."""
    items = []
    for m in re.finditer(r"^\d+\. (.+?) \(hops (\d+), suggested kind: (\w+)\)", prompt, flags=re.M):
        name, hops, kind = m.group(1), int(m.group(2)), m.group(3)
        invitation = _MOCK_INVITATION_BY_KIND.get(kind, _MOCK_INVITATION_BY_KIND["constraint"])
        items.append({"value": name, "kind": kind, "invitation": invitation,
                      "find": f"People who have bouldered for years tend to say {name.lower()} is where the climbing started to feel like theirs.",
                      "near": f"{name} and your focus share the same holds; you meet it on the way." if hops in (1, 2) else ""})
    return json.dumps(items)


def _mock_chat(prompt: str) -> str:
    """Pick a canned chat reply from what the person just said (the last "Them:" line in the prompt)."""
    them = re.findall(r"^Them: (.*)$", prompt, flags=re.M)
    last = (them[-1] if them else "").lower()
    if "resonat" in last or "beta" in last:
        return _MOCK_CHAT["update"]
    if "once i'm good" in last or "once i am good" in last or "when i'm good" in last:
        return _MOCK_CHAT["pushback"]
    return _MOCK_CHAT["plain"]


_MOCK_CHAT = {
    "plain": (
        "That makes sense, and it's worth noticing how often the climbers who get passed the best beta are the ones "
        "who hang around after they fall off. Next session, try staying at the wall for the five minutes after your "
        "last attempt. Does anything on the far side of the polygon, like connection to place or facing fear, catch "
        "your interest even though it's nowhere near grip strength?"),
    "update": (
        "Then that's one to keep. If what you liked was the trading of beta, you've already found something that doesn't "
        "wait on your fingers. There's a value here that isn't on your polygon yet: teaching, the moment you explain a move "
        "to someone newer than you. I'll put it on.\n"
        "<polygon_update>\n"
        '{"star": ["Community and shared beta"],\n'
        ' "add": [{"name": "Teaching a move", "description": "Explaining a sequence to someone newer than you.",\n'
        '          "relation": "Bouldering gyms run on this; the first time you give beta that works, the problem becomes partly yours.",\n'
        '          "replaces": "Connection to place"}],\n'
        ' "rename": {"Community and shared beta": "the hang"}}\n'
        "</polygon_update>"),
    "pushback": (
        "Fair. A counterexample from the gym: the people laughing hardest on a Tuesday night are usually working a problem "
        "none of them can do. Enjoying it and being good at it don't seem to arrive in that order. What would a session "
        "where you fell off everything and still liked it look like?"),
}


def _mock_reorder(prompt: str) -> str:
    names = re.findall(r"^\d+\. (.+?): ", prompt, flags=re.M)
    return "<polygon>\n" + json.dumps({"order": names}) + "\n</polygon>"


MOCK_REPLIES = {
    "extract": '{"activity": "bouldering", "aspect": "grip strength"}',
    "example": ("If that person focuses too hard on grip strength, they will miss out on things like the quiet "
                "satisfaction of reading a problem, the flow of moving well on easier climbs, and the friendships "
                "built while spotting and trading beta."),
    "values": json.dumps(_MOCK_VALUES),
    "polygon": (
        "<polygon>\n" + json.dumps({"order": [v["name"] for v in _MOCK_VALUES], "current_vertex": "Grip strength"})
        + "\n</polygon>\n<message>\n"
        "## Your goal, done well\n\nGrip strength is a real and worthwhile goal. Built slowly, over months rather "
        "than weeks, it comes with healthy tendons and a habit of training you can keep. Hang less, climb more, "
        "and let the small holds come to you.\n\n"
        "## Why there's more here\n\nThe climbers who stay with bouldering for years tend to love several things "
        "about it at once: the puzzle in the holds, the way a sequence can feel like a sentence, the people who "
        "spot them. None of those wait for strong fingers. Most of them are already in the room on your next session.\n"
        "</message>"
    ),
    "deepen": (
        "<invitations>\n"
        '[{"kind": "attention", "invitation": "On your next easy problem, keep your eyes on your feet the whole way up and notice when your hands relax."},\n'
        ' {"kind": "stance", "invitation": "Climb one session as someone whose whole game is feet: pick problems for their footholds, not their handholds."}]\n'
        "</invitations>\n<message>\n"
        "People who have bouldered for years tend to say the feet came first and the fingers followed. They notice "
        "that a quiet foot placement changes what the hands have to do, and that the hardest moves are often footwork "
        "problems in disguise.\n\nWhile you try these, pay attention to the sound your feet make on the holds.\n\n"
        "Footwork sits between grip strength and movement efficiency: it is where the two meet.\n</message>"
    ),
    "chat": _mock_chat,
}


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nbye")
