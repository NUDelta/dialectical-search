"""
Dialectical activity value search, v3: moments
Author: Claude, for Travis
Date: 10/13/26

A JOURNAL is one person's history with one activity. It holds a polygon of values and a
sequence of MOMENTS. A moment opens with three cards (the focus and the two values beside
it on the polygon), each carrying invitations in plain language. The person goes and does
the activity, comes back, writes a reflection on each card, and closes the moment. Only
then does the polygon change: one stateless call reads the reflections together, with any
changes queued from chat, and opens the next moment. Chat is the main way of working with
the app in between; it facilitates, and when something relevant to the polygon comes up it
QUEUES a change for the person to keep or deny.

Everything lives in one JSON file per journal (journals/<slug>/journal.json), rewritten
after every change, so moments can unfold over weeks and across tab closes.

Hidden model calls (each a fresh, stateless request):

  EXTRACT       answer                          -> activity, aspect
  PROMPT 1      activity, aspect                -> example (one sentence, kept as a variable)
  PROMPT 2      activity, aspect                -> values (10-12) with level + inside; re-asked once
                                                   if any are catch-alls or the level spread is off
  ORDER         values                          -> polygon order from embeddings of `inside`
                                                   (centered, concreteness removed, mixing enforced)
  PROMPT 3      activity, aspect, example, vals -> model order + current vertex + message
  INVITATIONS   the three cards (+ further)     -> plain-language invitations, find, near
  CHAT          one turn                        -> reply + optional <polygon_update>, which is QUEUED
  CLOSE         three reflections + kept queue  -> next focus (unless the person moved), stars,
                                                   up to two slot changes, and what changed, in words
  REORDER       after a slot change, when not ordering by embeddings

Travis's prompt text (PROMPT_1_EXAMPLE, PROMPT_2_VALUES, PROMPT_3_POLYGON) is unchanged from v1.
Everything the code needs is asked for in the *_FORMAT blocks; the other prompts are new text.
See CLAUDE.md for the design and READING.md for where the ideas come from.

Run:
  python value_search.py                          # Claude via the `claude` command (your own subscription; personal testing only)
  python value_search.py --backend local          # local model via Ollama / LM Studio / any OpenAI-compatible server
  python value_search.py --backend mock           # no model at all; canned replies, for testing the flow
  python value_search.py --backend mock --chat    # ...then keep going in the terminal: reflect, chat, close moments
  python value_search.py --journal bouldering     # reopen a journal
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

# How many reflections a moment needs before it can close.
REFLECTIONS_RECOMMENDED = 3
REFLECTIONS_MINIMUM = 2
# How many value slots may change when a moment closes.
MAX_SLOT_CHANGES = 2
# Level spread for the values (level 1-2 concrete skill ... 4-5 open-ended), see PROMPT_2_FORMAT.
SPREAD = {"low": (2, 3), "mid": (6, 8), "high": (1, 2)}
TOTAL_VALUES = (10, 12)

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
# package its answer so the code can read it, and they carry the behavioural steering,
# so the prompt text itself stays Travis's wording apart from two typo fixes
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

# v2: the catch-all ban. v3: a concreteness level with a required spread, and the "inside" sentence
# that the polygon is ordered by (spec v3 §2-3). The code checks both and re-asks once.
PROMPT_2_FORMAT = """

Output format (my code reads your reply, so follow it exactly): return only a JSON array of 10-12 objects and no other text. Include {aspect} itself (or the value closest to it) as one of the items.
[{"name": "a 2-4 word label for the value", "description": "one brief sentence describing the value", "relation": "one or two sentences on how it relates to {activity}", "level": 1-5, "inside": "one sentence"}]

"level" is how concrete the value is: 1-2 is a concrete, consequential skill (the kind a coach would drill, such as {aspect}); 3 is a quality of doing {activity} that someone can still name from the outside; 4-5 is open-ended, only visible from inside the activity. I want a spread: 2-3 values at level 1-2 (including {aspect}), 6-8 at level 3, and 1-2 at level 4-5.

"inside" is what the person attends to or feels while this value is in play: one sentence, written without naming the skill and without training words (practice, drill, technique, improve, reps). It should read the same whether the value is a skill or something open-ended, because I use it to see which values are alike in what they ask of the person. For example, a skill like accurate shooting in basketball might be "feeling where your body is and repeating a motion until it belongs to you"; passing might be "seeing where everyone is and giving the ball up so someone else can finish"; dribbling might be "keeping options open under pressure, choosing which way the play goes".

Every value must be something a person could notice or do during a session of {activity}. Do not use catch-all values that apply to every activity, such as "joy", "fun", "enjoyment", "passion", "love of the game", "growth mindset", or "the journey". If a value is about enjoyment, name what is enjoyed."""

PROMPT_2_RETRY_NOTE = """

Your previous list had these problems: {problems}. Fix them, keep everything else, and return the full list again."""


PROMPT_3_POLYGON = """I have a friend who wants to get better at {aspect} in {activity}. I want to challenge the idea that the activity should be pursued within that desire to improve at one such aspect, or in other words, to challenge the consequentialist approach towards {activity}.

Although it is a valid goal to desire improvement in {aspect}, I feel that such a concrete desire limits the way my friend can more broadly appreciate the activity. For example, {example} However, it would be awesome if they could have more fun and experience {activity} where they are. I'm not saying that they should not desire improvement, but rather that there should be a way of engaging with all or more of what {activity} offers instead of having the sole consequential goal of improving at {aspect}.

I have attached to this prompt a list of values about {activity}. Some of them reflect more concrete, consequential values of {activity} (e.g. {aspect}) and others reflect values that may be harder to explore in the activity when focusing on improving at {aspect}.

I want you to represent this list of values into a polygon visualization where the polygon has the same number of edges as the number of values attached to this prompt. Then, arrange at each vertex one of the values. However, don't place the values randomly. Place them adjacently in such a way that each value-item is most adjacent to the two other most similar value-items from the list of {activity} values. The reason is, I want to use this visualization to expand my friend's conception of value in the activity. The goal is to suggest exploring the two adjacent vertices, or at least nearby vertices to the specific vertex that my friend is focusing on to try to expand their conception of value within the activity. My hope is that you can help me articulate some of the values that {activity} offers that my friend might be overlooking, especially including examples of things my friend could be doing or thinking about doing rather than just "getting better." I also hope you can generate an image of my friend's relationship to that activity explaining where they are at the moment and how they can start expanding their conception of value.

ATTACHED LIST OF VALUES ({n_values}):
{values_list}"""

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
# The invitation layer. New text; see READING.md for the sources.
# -----------------------------------------------------------------------------
# The four KINDS are an internal tag. The page never shows them (spec v3 §6); the person reads
# a plain sentence. Where each kind comes from, and how solid that is:
#   inversion  - Nguyen, Games: Agency as Art (2020): in "striving play" you take on a goal for the sake
#                of the struggle it gives you, not for the result. Philosophical account, not tested.
#   constraint - Newell (1986); Davids, Button & Bennett (2008): the constraints-led approach changes the
#                task's conditions so the learner explores rather than being told what to do. This one has
#                an empirical literature in motor learning (about skill, not about what people value).
#   attention  - Murdoch, The Sovereignty of Good (1970), after Weil: "a just and loving gaze directed upon
#                an individual reality". Empirical neighbour: perceptual attunement (Gibson 1979; Fajen,
#                Riley & Turvey 2009; Mann et al. 2007): experts see more opportunities for action in the
#                same situation. NOT Wulf (2013): that work is about where to point attention while executing
#                a movement (a different construct), and its main effect mostly disappears after correcting
#                for publication bias (McKay et al. 2024). Philosophical + adjacent evidence.
#   stance     - Callard, Aspiration (2018): the aspirant becomes someone by modelling herself on that
#                person. Philosophical account, not tested.
# Assigning kinds by distance from the focus (inversion at 0, constraint/attention at 1-2, stance further)
# is this project's own synthesis and a hypothesis; the journals are how to check it.
# Why invitations instead of steps: a step has a completion condition and a payoff, which pulls the person
# back into treating the activity as a means to an outcome (Nguyen 2024, "value capture"). An invitation
# can only be deepened, which is the "self-unveiling" character Brewer (2009) gives dialectical activities.
# Why "find" is tentative: MacIntyre, After Virtue (1981), ch. 14: goods internal to a practice can only be
# recognized by those with experience of it. Callard (2018): the newcomer can still act on "proleptic
# reasons", provisional versions of reasons they expect to grasp later. "find" is written as one.

INVITATION_KINDS = ("inversion", "constraint", "attention", "stance")

INVITATION_KINDS_TEXT = """FOUR SHAPES AN INVITATION CAN TAKE (for you, not for them; never use these words in what you write):
- inversion: keep the goal they already have, but for one session hold it differently: pursue it for what the pursuit makes them do, not for the result.
- constraint: do the activity with one restriction added or one condition changed. The restriction is concrete; what they find under it is left open.
- attention: while doing the activity, attend closely to one part of its material, its people, or their own experience, without trying to change anything.
- stance: for a while, do the activity the way someone who already cares about this value would do it."""

PLAIN_LANGUAGE_RULE = """Write each invitation as one plain sentence someone might say to a friend, in the second person, starting in a natural way ("Next time you play, ...", "For one game, ...", "Keep an eye on ...", "Try a session where ..."). Never use the words invitation, inversion, constraint, attention or stance, and never label the sentence with a category. No pep talk, no stock phrases about journeys or mindset, nothing that would read the same for any other activity."""

PROMPT_INVITATIONS = """Someone is getting into {activity}. They want to get better at {aspect}, and that is a fine thing to want. I have a polygon of values that {activity} offers, with the value closest to {aspect} as their focus and the others arranged so that neighbours are the most similar values. "Hops" below is each value's distance around the polygon from their focus.

For each value, write one invitation: something they could begin at their very next session of {activity}, with what they already have, that would put them in the way of that value. An invitation is not a step and not a drill. It has no completion condition: it can be done shallowly or deeply, it can't be finished, and doing it more shows more. It names no outcome, no benefit and no payoff, and it does not connect the value back to {aspect}.

{kinds}

Which shape to use: hops 0, inversion. Hops 1 and 2, constraint or attention (a suggestion is given for each). Hops 3 and beyond, stance. Pick a different shape only if it clearly fits the value better.

{plain}

Also write, for each value, "find": one sentence on what people who have done {activity} for years tend to find in this value that newcomers can't see yet, starting "People who've done this for years often say" or similar. Offer it as a provisional reason to try the invitation, not as a promise, and ground it in {activity}. For values at hops 1 and 2, also write "near": one sentence on how this value sits beside their focus in {activity}, as a neighbour, not as a means to it. Leave "near" empty for the others.

VALUES ({n_values}):
{values_list}"""

PROMPT_INVITATIONS_FORMAT = """

Output format (my code reads your reply): return only a JSON array with exactly one object per value above, in the same order, and no other text.
[{"value": "the value's name exactly as given", "kind": "inversion|constraint|attention|stance", "invitation": "one sentence", "find": "one sentence", "near": "one sentence, or an empty string"}]"""


PROMPT_DEEPEN = """Someone getting into {activity} started out wanting to get better at {aspect}. Their focus on their polygon of values is now: {value}: {description} {relation}{user_word_note}
Its neighbours on the polygon are {left} and {right}.{existing_note}

{kinds}

{plain}

Part 1. Write two new invitations for {value}, of two different shapes{kinds_note}. An invitation is something they could begin at their very next session of {activity}, with what they already have. It has no completion condition, names no outcome, benefit or payoff, and does not treat {value} as a way to get better at {aspect}.

Part 2. Write a short note to them, in the second person, in Markdown, under 180 words, in this order:
- what people who have done {activity} for years tend to notice about {value} that newcomers don't (two or three sentences, specific to {activity});
- what to pay attention to while they try the invitations;
- one sentence on how {value} sits beside {left} and {right}."""

PROMPT_DEEPEN_FORMAT = """

Output format: reply in exactly two parts.
<invitations>
[{"kind": "inversion|constraint|attention|stance", "invitation": "one sentence"}, {"kind": "...", "invitation": "one sentence"}]
</invitations>
<message>
the Markdown note
</message>"""


PROMPT_CHAT = """You are the facilitator in an ongoing conversation with someone who is getting into {activity}. They started out wanting to get better at {aspect}. In their own words:
\"\"\"{answer}\"\"\"

They have a polygon of values that {activity} offers; neighbours on it are the most similar values. Their focus right now is {current}. They work in moments: a moment opens with three values to try (the focus and its two neighbours), they go and do the activity, come back, write a reflection on each, and close the moment; only then does the polygon change.
VALUES, in polygon order:
{values_list}
Explored so far: {explored}. Marked as resonating: {starred}. On the far side of the polygon from their focus: {far}.
{moments_summary}
Changes already queued for the end of this moment: {queued}. Changes they denied this moment (don't propose again): {denied}.

CONVERSATION SO FAR:
{transcript}

Write the next reply. Rules:
- You facilitate; you don't coach and you don't counsel. Stay inside {activity}: offer an experience or practice in it that fits what they said, or ask one question that sends them back to the activity with something to notice.
- Two to five sentences, plain and direct. Don't narrate their feelings back to them and don't thank them for sharing.
- Wanting to improve at {aspect} is legitimate; never say otherwise. But if they make enjoyment conditional on improving ("I'll have fun once I'm good"), question that gently with one concrete counterexample from {activity}, not a lecture.
- If they describe something they value in {activity} that isn't on the polygon, name it as a value and say you'll queue it for the end of the moment. If they say a value resonates, or give a better word for one, or say where they want to focus, do the same. Say "queued", not "added" or "changed": nothing changes until they close the moment, and they can keep or deny each queued change.
- {far_side}
- No stock phrases about journeys, mindset, or trusting the process."""

PROMPT_CHAT_FORMAT = """

Output format: write the reply as plain text. Then, only if one of these happened — they said a value resonates with them, they named a value of {activity} that isn't on the polygon, they gave their own word for a value, or they said where they want to focus now — end with this block (my code reads it and queues each item; leave the block out otherwise):
<polygon_update>
{"star": [{"value": "a value name", "reason": "one short clause quoting or paraphrasing what they said"}],
 "add": [{"name": "a 2-4 word label", "description": "one brief sentence", "relation": "one or two sentences on how it relates to {activity}", "level": 1-5, "inside": "one sentence on what the person attends to while it's in play", "replaces": "the name of the existing value least like the rest, not their focus and not starred", "reason": "one short clause"}],
 "rename": [{"value": "existing value name", "word": "their own word for it", "reason": "one short clause"}],
 "focus": {"value": "a value name", "reason": "one short clause"}}
</polygon_update>
Use value names exactly as given above, and leave out any key you don't need."""


PROMPT_CLOSE = """Someone getting into {activity} (they started out wanting to get better at {aspect}) is closing a moment. A moment is a stretch of real time in which they tried three values on their polygon of values and came back to reflect. Here is what they tried and what they wrote.

FOCUS: {focus}
  Invitations they had: {focus_invitations}
  Their reflection: \"\"\"{focus_reflection}\"\"\"
NEXT TO IT: {left}
  Invitations they had: {left_invitations}
  Their reflection: \"\"\"{left_reflection}\"\"\"
NEXT TO IT: {right}
  Invitations they had: {right_invitations}
  Their reflection: \"\"\"{right_reflection}\"\"\"

THE WHOLE POLYGON, in order (neighbours are alike):
{values_list}
Marked as resonating so far: {starred}. Explored so far: {explored}.
{focus_rule}
Changes they kept from chat, which will be applied now whatever you say: {kept}.

Decide, from the reflections:
1. "next_focus": {next_focus_instruction}
2. "star": values (on the polygon) that their reflections show resonated: something they noticed, liked, or wanted more of. Only from what they wrote; an empty list is fine.
3. "add": at most {slots_left} new value(s) of {activity} that their reflections point at and the polygon lacks, each replacing the existing value least like the rest (never the focus, never a starred value). Prefer no change: the polygon should stay the same unless a reflection clearly calls for something new. Each new value needs name, description, relation, level (1-5), inside (see below).
4. "changed": two to four sentences to them, in the second person, saying what changes and why, quoting their own words where that's the reason. If nothing changes but the focus, say that.
5. "note": two to four sentences to them, in the second person, about what their reflections show, grounded in {activity}. No praise, no therapy, no stock phrases.

"inside" for a new value: one sentence on what the person attends to or feels while the value is in play, without naming a skill or using training words."""

PROMPT_CLOSE_FORMAT = """

Output format: return only JSON, no other text.
{"next_focus": "a value name, or null", "star": ["value names"], "add": [{"name": "...", "description": "...", "relation": "...", "level": 3, "inside": "...", "replaces": "existing value name"}], "changed": "...", "note": "..."}"""


PROMPT_REORDER = """Here are {n_values} values of {activity}. Arrange them around a polygon so that each value sits next to the two values most similar to it in what they ask of the person (the "inside" sentence), not in how concrete they are; the last is next to the first. Don't put two concrete skills (level 1-2) next to each other, and don't put the open-ended values (level 4-5) next to each other.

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
    Replies keyed by step name; a callable builds its reply from the prompt, so the mock keeps
    working after the value set changes. embed() is a bag of words so the ordering code runs."""

    def __init__(self, *_, **__):
        self.model = "mock"
        self.calls: dict[str, int] = {}

    def complete(self, prompt: str, step: str = "", max_tokens: int = 0) -> str:
        self.calls[step] = self.calls.get(step, 0) + 1
        reply = MOCK_REPLIES[step]
        return reply(prompt) if callable(reply) else reply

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
    text = text[min(starts):]
    decode = json.JSONDecoder().raw_decode
    try:
        return decode(text)[0]
    except json.JSONDecodeError:
        pass
    text = repair_json(text)
    try:
        return decode(text)[0]
    except json.JSONDecodeError:
        if not text.startswith("["):
            raise
    # A list with one broken (or cut-off) object: keep the objects that do parse.
    items, i = [], text.find("{")
    while i != -1:
        try:
            obj, end = decode(text, i)
            items.append(obj)
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
    if not items:
        raise ValueError("no JSON found")
    print(f"  [warn] reply wasn't valid JSON; kept the {len(items)} items that parsed", file=sys.stderr)
    return items


def repair_json(text: str) -> str:
    """Fix the slips small local models make: a doubled quote around a key, a trailing comma."""
    text = re.sub(r'([{,]\s*)"{2,}(?=\w)', r'\1"', text)
    text = re.sub(r'(?<=\w)"{2,}(\s*:)', r'"\1', text)
    return re.sub(r",(\s*[}\]])", r"\1", text)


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


def same_name(a: str, b: str) -> bool:
    """Exact match, ignoring case and spacing: for duplicate checks, where fuzziness would drop real values."""
    return re.sub(r"\s+", " ", str(a or "").strip().lower()) == re.sub(r"\s+", " ", str(b or "").strip().lower())


def has_name(name: str, names: list[str]) -> bool:
    return any(same_name(name, n) for n in names)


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


def short(s: str, n: int = 90) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# ---- values ---------------------------------------------------------------------------
# Catch-all values. A name is vague when every content word in it is one of these.
VAGUE_WORDS = {"joy", "fun", "enjoyment", "enjoying", "passion", "happiness", "pleasure", "love", "game",
               "journey", "growth", "mindset", "play", "playfulness", "spirit", "pure", "process", "experience",
               "wellbeing", "positivity"}
STOP_WORDS = {"and", "the", "of", "a", "an", "in", "for", "to", "with", "it", "its", "just", "being", "your", "own"}
TRAINING_WORDS = {"practice", "practise", "drill", "drills", "technique", "improve", "improving", "reps", "training"}


def is_vague(name: str) -> bool:
    words = [w for w in re.findall(r"[a-z]+", name.lower()) if w not in STOP_WORDS]
    return bool(words) and all(w in VAGUE_WORDS for w in words)


def display_name(v: dict) -> str:
    """The person's own word for a value, once they've given one; otherwise the model's label."""
    return (v.get("user_name") or v["name"]).strip()


def level_of(v: dict) -> int:
    try:
        return max(1, min(5, int(round(float(v.get("level", 3))))))
    except (TypeError, ValueError):
        return 3


def band(level: int) -> str:
    return "low" if level <= 2 else "high" if level >= 4 else "mid"


def spread_problems(values: list[dict], aspect: str | None = None) -> list[str]:
    """Why the level spread is off, in words the retry note can use. Empty when it fits."""
    counts = {"low": 0, "mid": 0, "high": 0}
    for v in values:
        counts[band(level_of(v))] += 1
    problems = []
    for b, label in (("low", "level 1-2"), ("mid", "level 3"), ("high", "level 4-5")):
        lo, hi = SPREAD[b]
        if not lo <= counts[b] <= hi:
            problems.append(f"{counts[b]} values at {label} (I want {lo}-{hi})")
    if not TOTAL_VALUES[0] <= len(values) <= TOTAL_VALUES[1]:
        problems.append(f"{len(values)} values in total (I want {TOTAL_VALUES[0]}-{TOTAL_VALUES[1]})")
    if aspect:
        n = match_name(aspect, [v["name"] for v in values])
        if n and band(level_of(next(v for v in values if v["name"] == n))) != "low":
            problems.append(f'"{n}" must be level 1-2, since it is the concrete thing they want to get better at')
    return problems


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
    """Which shape of invitation to suggest, by distance from the focus (see INVITATION_KINDS_TEXT).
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


KIND_WORDS = re.compile(r"\b(invitation|inversion|constraint|attention|stance)\b", re.I)


def plain(text: str) -> str:
    """Strip any category label the model put in front of an invitation ("constraint: ...")."""
    s = re.sub(r"^\s*(?:\*\*)?(?:invitation|inversion|constraint|attention|stance)(?:\*\*)?\s*[:\-–—]\s*", "",
               (text or "").strip(), flags=re.I)
    return s[:1].upper() + s[1:] if s else s


# ---- ordering by embeddings (spec v3 §3) ----------------------------------------------
EMBED_PREFIX = "clustering: "  # nomic-embed-text needs a task prefix and Ollama doesn't add one
MIX_PENALTY = 0.5              # similarity units; large, so two concrete (or two open) values aren't neighbours


def embed_text(activity: str, v: dict) -> str:
    """What gets embedded: what the value is like from the inside, not what it is."""
    inside = (v.get("inside") or "").strip() or f"{v.get('description', '')} {v.get('relation', '')}".strip()
    return f"{EMBED_PREFIX}In {activity}: {inside}"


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


def similarity_matrix(vectors, levels: list[int] | None = None):
    """Cosine similarity after (1) centering, so the shared activity component drops out, and
    (2) projecting out the concreteness direction (mean of level 1-2 vectors minus mean of 4-5),
    so adjacency follows what values are like rather than how concrete they are."""
    import numpy as np

    X = np.asarray(vectors, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    if levels:
        lv = np.asarray(levels)
        low, high = X[lv <= 2], X[lv >= 4]
        if len(low) and len(high):
            d = low.mean(axis=0) - high.mean(axis=0)
            norm = np.linalg.norm(d)
            if norm > 1e-9:
                d = d / norm
                X = X - np.outer(X @ d, d)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X @ X.T


def mixing_penalties(levels: list[int] | None, n: int, penalty: float = MIX_PENALTY):
    """P[i, j] = penalty when i and j are both concrete (level 1-2) or both open (level 4-5)."""
    import numpy as np

    P = np.zeros((n, n))
    if not levels:
        return P
    for i in range(n):
        for j in range(n):
            if i != j and band(levels[i]) == band(levels[j]) and band(levels[i]) != "mid":
                P[i, j] = penalty
    return P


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


def order_by_embeddings(values: list[dict], backend, activity: str = ""):
    """(order, score, S) from the backend's embeddings, or None if it can't embed.
    S is the penalized similarity (centered, concreteness removed, mixing enforced)."""
    embed = getattr(backend, "embed", None)
    if not embed:
        return None
    vecs = embed([embed_text(activity, v) for v in values])
    if not vecs or len(vecs) != len(values):
        return None
    levels = [level_of(v) for v in values]
    S = similarity_matrix(vecs, levels) - mixing_penalties(levels, len(values))
    cyc, score = best_cycle(S)
    return [values[i]["name"] for i in cyc], score, S


def score_order(order: list[str], names: list[str], S) -> float:
    idx = {n: i for i, n in enumerate(names)}
    return cycle_score([idx[n] for n in order], S)


def adjacent_same_band(order: list[str], values: list[dict]) -> list[tuple[str, str]]:
    """Neighbouring pairs that are both concrete or both open: what the mixing rule forbids."""
    lv = {v["name"]: band(level_of(v)) for v in values}
    n = len(order)
    return [(order[i], order[(i + 1) % n]) for i in range(n)
            if lv[order[i]] == lv[order[(i + 1) % n]] and lv[order[i]] != "mid"]


# =============================================================================
# THE PIPELINE: opening a journal
# =============================================================================
def extract(backend, answer: str) -> tuple[str | None, str | None]:
    data, _ = ask_json(backend, fill(EXTRACT_PROMPT, question=OPENING_QUESTION, answer=answer), "extract", 500)
    return data.get("activity"), data.get("aspect")


def run_prompt_1(backend, activity: str, aspect: str) -> tuple[str, str]:
    prompt = fill(PROMPT_1_EXAMPLE + PROMPT_1_FORMAT, activity=activity, aspect=aspect)
    raw = backend.complete(prompt, step="example", max_tokens=1000)
    return tidy_example(raw), prompt


def _clean_value(v) -> dict | None:
    if not isinstance(v, dict) or not str(v.get("name") or "").strip():
        return None
    out = {"name": str(v["name"]).strip(), "description": str(v.get("description") or "").strip(),
           "relation": str(v.get("relation") or "").strip(), "level": level_of(v),
           "inside": str(v.get("inside") or "").strip()}
    return out


def _clean_values(data) -> list[dict]:
    values, seen = [], set()
    for v in data if isinstance(data, list) else []:
        c = _clean_value(v)
        if c and c["name"].lower() not in seen:
            seen.add(c["name"].lower())
            values.append(c)
    return values


def run_prompt_2(backend, activity: str, aspect: str) -> tuple[list[dict], str]:
    """Prompt 2, with two backstops: catch-all values and the level spread. One retry naming the problems."""
    prompt = fill(PROMPT_2_VALUES + PROMPT_2_FORMAT, activity=activity, aspect=aspect)
    data, _ = ask_json(backend, prompt, "values", 5000)
    values = _clean_values(data)

    def problems_of(vals):
        vague = [v["name"] for v in vals if is_vague(v["name"])]
        out = [f'catch-all values that don\'t belong: {", ".join(vague)}'] if vague else []
        return out + spread_problems(vals, aspect)

    problems = problems_of(values)
    if problems:
        print(f"  [warn] prompt 2: {'; '.join(problems)}; asking again", file=sys.stderr)
        retry = prompt + fill(PROMPT_2_RETRY_NOTE, problems="; ".join(problems))
        data, _ = ask_json(backend, retry, "values", 5000)
        values2 = _clean_values(data)
        if len(values2) >= 3 and len(problems_of(values2)) <= len(problems):
            values = values2
        still = problems_of(values)
        if still:
            vague = [v["name"] for v in values if is_vague(v["name"])]
            if vague and len(values) - len(vague) >= 8:
                values = [v for v in values if not is_vague(v["name"])]
            print(f"  [warn] prompt 2, keeping the list anyway: {'; '.join(problems_of(values))}", file=sys.stderr)
    if len(values) < 3:
        raise RuntimeError("prompt 2 returned too few values to make a polygon")
    return values, prompt


def values_list_text(values: list[dict], with_user_words: bool = False, with_levels: bool = False) -> str:
    lines = []
    for i, v in enumerate(values, 1):
        name = v["name"]
        if with_user_words and v.get("user_name"):
            name += f' (their own word for it: "{v["user_name"]}")'
        extra = f" [level {level_of(v)}; inside: {v['inside']}]" if with_levels and v.get("inside") else ""
        lines.append(f"{i}. {name}: {v.get('description', '')} {v.get('relation', '')}{extra}".strip())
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


def run_invitations(backend, j: dict, only: list[str] | None = None) -> str:
    """One invitation per value (or per value in `only`), written into each value dict as
    v["invitations"] = [{kind, invitation}], v["find"], v["near"]. Returns the filled prompt."""
    order, current = j["order"], j["current_vertex"]
    hops = hops_from(order, current)
    targets = [v for v in j["values"] if only is None or v["name"] in only]
    targets.sort(key=lambda v: hops[v["name"]])
    lines = []
    for i, v in enumerate(targets, 1):
        kind = suggested_kind(order, current, v["name"])
        lines.append(f"{i}. {v['name']} (hops {hops[v['name']]}, suggested shape: {kind}): "
                     f"{v.get('description', '')} {v.get('relation', '')}".strip())
    prompt = fill(PROMPT_INVITATIONS + PROMPT_INVITATIONS_FORMAT, activity=j["activity"], aspect=j["aspect"],
                  kinds=INVITATION_KINDS_TEXT, plain=PLAIN_LANGUAGE_RULE, n_values=len(targets),
                  values_list="\n".join(lines))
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
                                                "invitation": plain(str(item["invitation"]))})
        if item.get("find"):
            v["find"] = str(item["find"]).strip()
        if item.get("near") and hops[n] in (1, 2):
            v["near"] = str(item["near"]).strip()
    missing = [n for n in names if n not in filled]
    if missing:
        print(f"  [warn] invitations missing for {missing}", file=sys.stderr)
    return prompt


def new_journal(backend_name, final_llm, hidden_llm, answer, activity, aspect, out="journals") -> dict:
    """The journal dict is the whole state of one person's history with one activity: it's what
    journal.json holds, what the website keeps in st.session_state, and what every step reads
    and updates in place before save_journal() rewrites it."""
    slug = slugify(activity)
    root = Path(out)
    d = root / slug
    k = 2
    while d.exists():  # a second journal for the same activity gets its own folder
        d = root / f"{slug}-{k}"
        k += 1
    return {
        "version": 3, "created": now(), "updated": now(), "dir": str(d), "slug": d.name,
        "backend": backend_name, "final_model": final_llm.model, "hidden_model": hidden_llm.model,
        "answer": answer, "activity": activity, "aspect": aspect, "example": "",
        "values": [], "order": [], "order_mode": "", "order_model": [], "order_embed": None, "similarity": {},
        "current_vertex": "", "explored": [], "starred": [],
        "message": "",                 # prompt 3's message: the goal done well, why there's more
        "moments": [],                 # closed and open moments, oldest first; the last one is open
        "chat": [],                    # the whole transcript, across moments
        "denied": [],                  # queued changes the person denied (so they aren't re-proposed)
        "prompts": {}, "raw": {},
    }


def open_journal(backend_name, final_llm, hidden_llm, answer, activity, aspect, out="journals",
                 order_mode="auto") -> dict:
    """The first search: hidden steps, the polygon, invitations, and the first open moment.
    Shared by the terminal version and the website. Returns the journal dict.
    order_mode: "embed" (fall back to the model if the backend can't embed), "model", or "auto" (= embed)."""
    j = new_journal(backend_name, final_llm, hidden_llm, answer, activity, aspect, out)

    j["example"], p1 = run_prompt_1(hidden_llm, activity, aspect)
    j["values"], p2 = run_prompt_2(hidden_llm, activity, aspect)
    names = [v["name"] for v in j["values"]]

    emb = order_by_embeddings(j["values"], hidden_llm, activity) if order_mode != "model" else None

    result, p3, raw3 = run_prompt_3(final_llm, activity, aspect, j["example"], j["values"])
    j["order_model"], j["current_vertex"], j["message"] = result["order"], result["current_vertex"], result["message"]
    if emb:
        order_embed, score_embed, S = emb
        j["order_embed"] = order_embed
        j["similarity"] = {"embed_order": round(score_embed, 4), "model_order": round(score_order(result["order"], names, S), 4)}
        j["order"], j["order_mode"] = order_embed, "embed"
    else:
        j["order"], j["order_mode"] = result["order"], "model"
    if adjacent_same_band(j["order"], j["values"]):
        print(f"  [warn] order has same-band neighbours: {adjacent_same_band(j['order'], j['values'])}", file=sys.stderr)

    p4 = run_invitations(final_llm, j)
    j["prompts"] = {"prompt_1": p1, "prompt_2": p2, "prompt_3": p3, "invitations": p4}
    j["raw"] = {"prompt_3": raw3}

    start_moment(j, changed="This is where you start: the value closest to what you asked about, with the two values beside it.")
    save_journal(j)
    return j


# =============================================================================
# MOMENTS
# =============================================================================
def current_moment(j: dict) -> dict | None:
    """The open moment (always the last one, if it's open)."""
    if j["moments"] and j["moments"][-1].get("closed") is None:
        return j["moments"][-1]
    return None


def moment_cards(j: dict) -> list[str]:
    """The three values a moment is about: the focus, then its two neighbours (left of the picture first)."""
    left, right = neighbours(j["order"], j["current_vertex"])
    return [j["current_vertex"], left, right]


def start_moment(j: dict, changed: str = "", note: str = "") -> dict:
    """Open a new moment on the current focus. Snapshots the polygon as it is now."""
    cards = moment_cards(j)
    m = {
        "number": len(j["moments"]) + 1, "opened": now(), "closed": None,
        "cards": cards, "order": list(j["order"]), "current_vertex": j["current_vertex"],
        "moved_by_user": False,          # did the person move the focus themselves during this moment?
        "reflections": {},               # value name -> text
        "queued": [],                    # changes proposed in chat, each {id, type, ..., reason, status}
        "applied": [],                   # what happened at close, as data
        "changed": changed,              # what happened at close (or at open, for the first), in words
        "note": note,                    # the model's note on the reflections, at close
    }
    for n in cards:
        if n not in j["explored"]:
            j["explored"].append(n)
    j["moments"].append(m)
    return m


def set_reflection(j: dict, name: str, text: str) -> None:
    m = current_moment(j)
    if not m:
        raise ValueError("no open moment")
    n = match_name(name, m["cards"])
    if not n:
        raise ValueError(f"{name!r} is not one of this moment's cards")
    text = (text or "").strip()
    if text:
        m["reflections"][n] = text
    else:
        m["reflections"].pop(n, None)
    save_journal(j)


def reflections_done(j: dict) -> int:
    m = current_moment(j)
    return len([t for t in m["reflections"].values() if t.strip()]) if m else 0


def can_close(j: dict) -> tuple[bool, str]:
    """(allowed, what to say). Three is recommended, two allowed with a confirmation, fewer: no."""
    k = reflections_done(j)
    if k >= REFLECTIONS_RECOMMENDED:
        return True, ""
    if k >= REFLECTIONS_MINIMUM:
        return True, (f"{k} of {REFLECTIONS_RECOMMENDED}. Move on, or try the third first? "
                      f"Trying all {REFLECTIONS_RECOMMENDED} is recommended.")
    return False, f"Reflect on at least {REFLECTIONS_MINIMUM} of the {REFLECTIONS_RECOMMENDED} before closing this moment."


def move_focus(j: dict, name: str, by_user: bool = True) -> str:
    """The person (or a kept 'focus' change) moves around the polygon. Allowed at any time;
    the open moment's cards don't change (its reflections are about what it opened with), but the
    picture rotates and the model won't override a move the person made when the moment closes."""
    names = [v["name"] for v in j["values"]]
    n = match_name(name, names)
    if not n:
        raise ValueError(f"no value called {name!r}")
    j["current_vertex"] = n
    if n not in j["explored"]:
        j["explored"].append(n)
    m = current_moment(j)
    if m and by_user:
        m["moved_by_user"] = True
    save_journal(j)
    return n


def deepen(j: dict, backend, name: str | None = None) -> str:
    """Two more invitations for a value (default: the focus) plus a short note, as one stateless call.
    Stored on the value and in the open moment's notes so the focus card can show it."""
    names = [v["name"] for v in j["values"]]
    n = match_name(name or j["current_vertex"], names)
    if not n:
        raise ValueError(f"no value called {name!r}")
    v = next(v for v in j["values"] if v["name"] == n)
    left, right = neighbours(j["order"], n)
    have = v.get("invitations", [])
    kinds_left = [k for k in INVITATION_KINDS if k not in {i["kind"] for i in have}]
    prompt = fill(
        PROMPT_DEEPEN + PROMPT_DEEPEN_FORMAT,
        activity=j["activity"], aspect=j["aspect"], value=n, description=v.get("description", ""),
        relation=v.get("relation", ""), left=left, right=right, kinds=INVITATION_KINDS_TEXT,
        plain=PLAIN_LANGUAGE_RULE,
        user_word_note=f' They call it "{v["user_name"]}".' if v.get("user_name") else "",
        existing_note=(" They already have these invitations for it: "
                       + " / ".join(i["invitation"] for i in have)) if have else "",
        kinds_note=f" (choose from: {', '.join(kinds_left)})" if 0 < len(kinds_left) < 4 else "",
    )
    raw = strip_thinking(backend.complete(prompt, step="deepen", max_tokens=3000))
    try:
        items = parse_json(tag(raw, "invitations") or "[]")
    except (ValueError, json.JSONDecodeError):
        items = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("invitation"):
            inv = {"kind": norm_kind(item.get("kind")), "invitation": plain(str(item["invitation"]))}
            if inv["invitation"] not in {i["invitation"] for i in v.get("invitations", [])}:
                v.setdefault("invitations", []).append(inv)
    message = tag(raw, "message") or re.sub(r"<invitations>.*?</invitations>", "", raw, flags=re.S).strip()
    v["more"] = message
    save_journal(j)
    return message


# ---- chat with queued changes -----------------------------------------------------------
def far_side(j: dict) -> list[str]:
    hops = hops_from(j["order"], j["current_vertex"])
    return [n for n in j["order"] if hops[n] >= 3]


def moments_summary(j: dict) -> str:
    closed = [m for m in j["moments"] if m.get("closed")]
    if not closed:
        return "No moments closed yet; this is their first."
    lines = ["Earlier moments (focus, and a line from each reflection):"]
    for m in closed[-4:]:
        refl = "; ".join(f"{k}: {short(t, 70)}" for k, t in m["reflections"].items())
        lines.append(f"- Moment {m['number']}, focus {m['current_vertex']}. {refl}")
    return "\n".join(lines)


def queued_text(j: dict) -> str:
    m = current_moment(j)
    kept = [q for q in (m["queued"] if m else []) if q["status"] == "kept"]
    return ", ".join(describe_change(q) for q in kept) or "none"


def denied_text(j: dict) -> str:
    m = current_moment(j)
    den = [q for q in (m["queued"] if m else []) if q["status"] == "denied"]
    return ", ".join(describe_change(q) for q in den) or "none"


def describe_change(q: dict) -> str:
    t = q["type"]
    if t == "star":
        return f"mark {q['value']} as resonating"
    if t == "add":
        return f"add {q['name']}" + (f" in place of {q['replaces']}" if q.get("replaces") else "")
    if t == "rename":
        return f"call {q['value']} “{q['word']}”"
    if t == "focus":
        return f"move the focus to {q['value']}"
    return t


def build_chat_prompt(j: dict) -> str:
    by_name = {v["name"]: v for v in j["values"]}
    ordered = [by_name[n] for n in j["order"]]
    turns = j["chat"][-12:]
    transcript = "\n".join(f"{'Them' if t['role'] == 'user' else 'You'}: {t['text']}" for t in turns) or "(nothing yet)"
    far = far_side(j)
    user_text = " ".join(t["text"].lower() for t in j["chat"] if t["role"] == "user")
    mentioned_far = any(n.lower() in user_text for n in far)
    replies = sum(1 for t in j["chat"] if t["role"] == "assistant")
    if far and replies < 2 and not mentioned_far:
        far_side_rule = (f"End with one short question asking whether any value on the far side of the polygon "
                         f"({', '.join(far)}) catches their interest, even though it isn't near their focus.")
    else:
        far_side_rule = "Don't ask about the far side of the polygon; respond to what they said."
    return fill(
        PROMPT_CHAT + PROMPT_CHAT_FORMAT,
        activity=j["activity"], aspect=j["aspect"], answer=j["answer"], current=j["current_vertex"],
        values_list=values_list_text(ordered, with_user_words=True),
        explored=", ".join(j["explored"]) or "none", starred=", ".join(j["starred"]) or "none",
        far=", ".join(far) or "none", moments_summary=moments_summary(j),
        queued=queued_text(j), denied=denied_text(j), transcript=transcript, far_side=far_side_rule,
    )


def queue_from_update(j: dict, update: dict) -> list[dict]:
    """Turn a <polygon_update> block into queued changes on the open moment. Nothing is applied here.
    Validation now: names must exist (or not, for add), words non-empty, no catch-alls, no duplicates of
    something already queued or denied this moment."""
    m = current_moment(j)
    if not m or not isinstance(update, dict):
        return []
    names = [v["name"] for v in j["values"]]
    existing = {(q["type"], q.get("value") or q.get("name")) for q in m["queued"]}
    denied = {(q["type"], q.get("value") or q.get("name")) for q in j["denied"]}
    out = []

    def push(q: dict):
        key = (q["type"], q.get("value") or q.get("name"))
        if key in existing or key in denied:
            return
        existing.add(key)
        q["id"] = f"q{len(m['queued']) + 1}"
        q["status"] = "pending"
        q["time"] = now()
        m["queued"].append(q)
        out.append(q)

    for s in update.get("star") or []:
        s = s if isinstance(s, dict) else {"value": s}
        n = match_name(s.get("value"), names)
        if n and n not in j["starred"]:
            push({"type": "star", "value": n, "reason": str(s.get("reason") or "").strip()})
    for r in update.get("rename") or []:
        if not isinstance(r, dict):
            continue
        n = match_name(r.get("value"), names)
        word = str(r.get("word") or "").strip()
        if n and word:
            push({"type": "rename", "value": n, "word": word, "reason": str(r.get("reason") or "").strip()})
    for a in update.get("add") or []:
        c = _clean_value(a)
        if not c or has_name(c["name"], names) or is_vague(c["name"]):
            continue
        replaces = match_name(a.get("replaces", ""), names)
        push({"type": "add", "name": c["name"], "new": c, "replaces": replaces,
              "reason": str(a.get("reason") or "").strip()})
    f = update.get("focus")
    if isinstance(f, dict):
        n = match_name(f.get("value"), names)
        if n and n != j["current_vertex"]:
            push({"type": "focus", "value": n, "reason": str(f.get("reason") or "").strip()})
    return out


def decide_queued(j: dict, qid: str, keep: bool) -> dict | None:
    """Keep or deny a queued change. Kept changes wait for close, except 'focus', which applies now
    (moving around the polygon is always the person's to do)."""
    m = current_moment(j)
    if not m:
        return None
    q = next((q for q in m["queued"] if q["id"] == qid), None)
    if not q or q["status"] != "pending":
        return q
    q["status"] = "kept" if keep else "denied"
    q["decided"] = now()
    if not keep:
        j["denied"].append({"type": q["type"], "value": q.get("value") or q.get("name"), "moment": m["number"]})
    elif q["type"] == "focus":
        move_focus(j, q["value"], by_user=True)
        q["status"] = "applied"
    save_journal(j)
    return q


def chat_turn(j: dict, backend, text: str) -> tuple[str, list[dict]]:
    """One chat turn: a single stateless call built from the journal. Returns (reply, newly queued changes).
    A <polygon_update> block is stripped from the reply and QUEUED, never applied."""
    text = text.strip()
    j["chat"].append({"role": "user", "text": text, "time": now()})
    prompt = build_chat_prompt(j)
    raw = strip_thinking(backend.complete(prompt, step="chat", max_tokens=1500))
    reply = re.sub(r"<polygon_update>.*", "", raw, flags=re.S).strip()
    block = tag(raw, "polygon_update")
    update = {}
    if block:
        try:
            update = parse_json(block)
        except (ValueError, json.JSONDecodeError):
            print("  [warn] chat: couldn't parse <polygon_update>; ignoring it", file=sys.stderr)
    queued = queue_from_update(j, update) if update else []
    j["chat"].append({"role": "assistant", "text": reply, "queued": [q["id"] for q in queued],
                      "moment": current_moment(j)["number"] if current_moment(j) else None, "time": now()})
    save_journal(j)
    return reply, queued


# ---- closing a moment ---------------------------------------------------------------------
def _apply_star(j: dict, name: str) -> bool:
    if name in j["starred"]:
        return False
    j["starred"].append(name)
    return True


def _apply_rename(j: dict, name: str, word: str) -> bool:
    v = next((v for v in j["values"] if v["name"] == name), None)
    if not v or not word:
        return False
    v["user_name"] = word
    return True


def _apply_add(j: dict, new: dict, replaces: str | None, protected: set[str]) -> str | None:
    """Add a value, replacing `replaces` (or the least-connected unprotected value if that isn't allowed,
    or appending if there's room). Returns the replaced name ("" for appended) or None if dropped."""
    names = [v["name"] for v in j["values"]]
    if has_name(new["name"], names) or is_vague(new["name"]):
        return None
    if replaces in protected:
        replaces = None
    if not replaces and len(j["values"]) >= TOTAL_VALUES[1]:
        candidates = [n for n in names if n not in protected]
        replaces = candidates[-1] if candidates else None
        if not replaces:
            return None
    if replaces:
        i = names.index(replaces)
        j["values"][i] = new
        j["order"][j["order"].index(replaces)] = new["name"]
        return replaces
    j["values"].append(new)
    j["order"].append(new["name"])
    return ""


def close_moment(j: dict, backend) -> dict:
    """Close the open moment: one stateless call reads the reflections (with the kept queue), then the
    code applies, in this order and within MAX_SLOT_CHANGES slot changes: kept queued changes (oldest
    first), then the model's stars and adds; moves the focus (the person's own move wins over the model);
    re-orders if slots changed; writes invitations for new values; opens the next moment. Returns the
    closed moment."""
    m = current_moment(j)
    if not m:
        raise ValueError("no open moment")
    ok, _ = can_close(j)
    if not ok:
        raise ValueError("not enough reflections to close this moment")
    by_name = {v["name"]: v for v in j["values"]}
    focus, left, right = m["cards"]

    def invs(n):
        return " / ".join(i["invitation"] for i in by_name.get(n, {}).get("invitations", [])) or "(none)"

    kept = [q for q in m["queued"] if q["status"] == "kept"]
    slots_from_kept = sum(1 for q in kept if q["type"] == "add")
    slots_left = max(0, MAX_SLOT_CHANGES - slots_from_kept)
    moved = m["moved_by_user"] or j["current_vertex"] != m["current_vertex"]
    prompt = fill(
        PROMPT_CLOSE + PROMPT_CLOSE_FORMAT,
        activity=j["activity"], aspect=j["aspect"],
        focus=focus, focus_invitations=invs(focus), focus_reflection=m["reflections"].get(focus, "(not written)"),
        left=left, left_invitations=invs(left), left_reflection=m["reflections"].get(left, "(not written)"),
        right=right, right_invitations=invs(right), right_reflection=m["reflections"].get(right, "(not written)"),
        values_list=values_list_text([by_name[n] for n in j["order"]], with_user_words=True, with_levels=True),
        starred=", ".join(j["starred"]) or "none", explored=", ".join(j["explored"]) or "none",
        focus_rule=(f"They moved their focus themselves during this moment, to {j['current_vertex']}; that stands."
                    if moved else "They haven't moved their focus during this moment."),
        kept=", ".join(describe_change(q) for q in kept) or "none",
        slots_left=slots_left,
        next_focus_instruction=("null (they chose their own focus)" if moved else
                                "the value on the polygon their reflections suggest they should look at next: "
                                "usually one of the three they tried, or a neighbour of it, whichever their words "
                                "point at; or null to stay where they are"),
    )
    data, raw = ask_json(backend, prompt, "close", 3000)
    if not isinstance(data, dict):
        data = {}

    applied: list[dict] = []
    slots_used = 0
    protected = {j["current_vertex"], *j["starred"], *[v["name"] for v in j["values"] if v.get("user_name")]}
    names = [v["name"] for v in j["values"]]

    # 1. kept queued changes, oldest first
    for q in kept:
        if q["type"] == "star" and _apply_star(j, q["value"]):
            applied.append({"type": "star", "value": q["value"], "from": "chat"})
        elif q["type"] == "rename" and _apply_rename(j, q["value"], q["word"]):
            applied.append({"type": "rename", "value": q["value"], "word": q["word"], "from": "chat"})
        elif q["type"] == "add":
            if slots_used >= MAX_SLOT_CHANGES:
                q["status"] = "rolled"  # rolls over to the next moment
                continue
            rep = _apply_add(j, dict(q["new"]), q.get("replaces"), protected)
            if rep is not None:
                slots_used += 1
                protected.add(q["name"])
                applied.append({"type": "add", "name": q["name"], "replaces": rep or None, "from": "chat"})
        if q["status"] == "kept":
            q["status"] = "applied"

    # 2. the model's reading of the reflections
    names = [v["name"] for v in j["values"]]
    for s in data.get("star") or []:
        n = match_name(s, names)
        if n and _apply_star(j, n):
            applied.append({"type": "star", "value": n, "from": "reflections"})
    for a in (data.get("add") or []):
        if slots_used >= MAX_SLOT_CHANGES:
            break
        c = _clean_value(a)
        if not c:
            continue
        rep = _apply_add(j, c, match_name(a.get("replaces", ""), names), protected)
        if rep is not None:
            slots_used += 1
            protected.add(c["name"])
            names = [v["name"] for v in j["values"]]
            applied.append({"type": "add", "name": c["name"], "replaces": rep or None, "from": "reflections"})

    # 3. the focus: the person's move stands; otherwise the model's suggestion
    if not moved:
        nf = match_name(data.get("next_focus"), [v["name"] for v in j["values"]])
        if nf and nf != j["current_vertex"]:
            move_focus(j, nf, by_user=False)
            applied.append({"type": "focus", "value": nf, "from": "reflections"})

    # 4. re-order if slots changed, and write invitations for the new values
    new_names = [a["name"] for a in applied if a["type"] == "add"]
    if new_names:
        reorder(j, backend)
        run_invitations(backend, j, only=new_names)

    # roll pending (undecided) queued changes over to the next moment, as still pending
    rolled = [dict(q, status="pending") for q in m["queued"] if q["status"] in ("pending", "rolled")]

    m["closed"] = now()
    m["applied"] = applied
    m["changed"] = str(data.get("changed") or "").strip() or _changed_text(applied)
    m["note"] = str(data.get("note") or "").strip()
    m["prompt"] = prompt
    m["raw"] = raw

    nxt = start_moment(j, changed=m["changed"], note=m["note"])
    for q in rolled:
        q["id"] = f"q{len(nxt['queued']) + 1}"
        nxt["queued"].append(q)
    save_journal(j)
    return m


def _changed_text(applied: list[dict]) -> str:
    if not applied:
        return "Nothing on the polygon changed. Your focus stays where it is."
    parts = []
    for a in applied:
        if a["type"] == "focus":
            parts.append(f"Your focus moved to {a['value']}.")
        elif a["type"] == "star":
            parts.append(f"{a['value']} is now marked as something that resonates.")
        elif a["type"] == "add":
            parts.append(f"{a['name']} was added" + (f" in place of {a['replaces']}." if a.get("replaces") else "."))
        elif a["type"] == "rename":
            parts.append(f"{a['value']} is now called “{a['word']}”.")
    return " ".join(parts)


def reorder(j: dict, backend) -> None:
    """Re-order the polygon after its values changed. Embeddings when that's how it was ordered
    (and the backend can embed); otherwise one small model call."""
    names = [v["name"] for v in j["values"]]
    current = j["current_vertex"]
    emb = order_by_embeddings(j["values"], backend, j["activity"]) if j.get("order_mode") == "embed" else None
    if emb:
        order, score, _ = emb
        j["order"], j["order_embed"] = order, order
        j["similarity"]["embed_order"] = round(score, 4)
    else:
        prompt = fill(PROMPT_REORDER + PROMPT_REORDER_FORMAT, activity=j["activity"], n_values=len(names),
                      values_list=values_list_text(j["values"], with_levels=True))
        raw = strip_thinking(backend.complete(prompt, step="reorder", max_tokens=1500))
        try:
            layout = parse_json(tag(raw, "polygon") or raw)
        except (ValueError, json.JSONDecodeError):
            layout = {}
        j["order"] = repair_order(layout.get("order") if isinstance(layout, dict) else None, names)
        j["order_model"] = list(j["order"])
    if current not in j["order"]:
        j["current_vertex"] = j["order"][0]


# =============================================================================
# SAVING, LOADING, RENDERING TO MARKDOWN
# =============================================================================
def card_markdown(j: dict, name: str, heading: str, with_reflection: bool = True) -> str:
    v = next(v for v in j["values"] if v["name"] == name)
    star = " ★" if name in j["starred"] else ""
    title = display_name(v) + (f" (was: {v['name']})" if v.get("user_name") else "")
    out = [f"**{heading} · {title}{star}**", f"{v.get('description', '')} {v.get('relation', '')}".strip()]
    for inv in v.get("invitations", []):
        out.append(f"- {inv['invitation']}")
    if v.get("find"):
        out.append(f"*{v['find']}*")
    if v.get("near"):
        out.append(f"*Next to your focus:* {v['near']}")
    m = current_moment(j)
    if with_reflection and m and name in m["cards"]:
        r = m["reflections"].get(name)
        out.append(f"*Your reflection:* {r}" if r else "*Your reflection:* (after you've tried this, reflect on what happened)")
    return "\n\n".join(out)


def cards_markdown(j: dict) -> str:
    """The focus card, the two neighbours, and the two further around, as Markdown."""
    order, current = j["order"], j["current_vertex"]
    hops = hops_from(order, current)
    left, right = neighbours(order, current)
    parts = [card_markdown(j, current, "Your focus"),
             card_markdown(j, left, "Next to you"), card_markdown(j, right, "Next to you")]
    for n in order:
        if hops[n] == 2:
            parts.append(card_markdown(j, n, "Further around", with_reflection=False))
    return "\n\n---\n\n".join(parts)


def moments_markdown(j: dict) -> str:
    parts = []
    for m in j["moments"]:
        state = "open" if m["closed"] is None else f"closed {m['closed'][:10]}"
        parts.append(f"### Moment {m['number']} · {state} · focus {m['current_vertex']}")
        if m.get("changed"):
            parts.append(m["changed"])
        for n in m["cards"]:
            r = m["reflections"].get(n)
            if r:
                parts.append(f"- **{n}:** {r}")
        if m.get("note"):
            parts.append(f"*{m['note']}*")
    return "\n\n".join(parts)


def journal_markdown(j: dict) -> str:
    m = current_moment(j)
    head = f"# {j['activity']} · Moment {m['number'] if m else len(j['moments'])}"
    return "\n\n".join([head, cards_markdown(j), j["message"], "## Moments", moments_markdown(j)])


def save_journal(j: dict) -> Path:
    """Redraw the polygon and write journal.md + journal.json. Called after every change."""
    d = Path(j["dir"])
    d.mkdir(parents=True, exist_ok=True)
    j["updated"] = now()
    img = d / "polygon.png"
    draw_polygon(j["values"], j["order"], j["current_vertex"], img,
                 explored=set(j["explored"]), starred=set(j["starred"]))
    (d / "journal.md").write_text(journal_markdown(j), encoding="utf-8")
    (d / "journal.json").write_text(json.dumps(j, indent=2, ensure_ascii=False), encoding="utf-8")
    return img


def load_journal(path: str | Path) -> dict:
    """Reopen a saved journal (journal.json or its folder) so the moments can continue."""
    path = Path(path)
    if path.is_dir():
        path = path / "journal.json"
    j = json.loads(path.read_text(encoding="utf-8"))
    j["dir"] = str(path.parent)
    for key, default in (("explored", []), ("starred", []), ("moments", []), ("chat", []), ("denied", [])):
        j.setdefault(key, default)
    return j


def list_journals(out: str | Path = "journals") -> list[dict]:
    """Journals on disk, newest-updated first, with a one-line state for the picker."""
    root = Path(out)
    if not root.exists():
        return []
    found = []
    for p in root.iterdir():
        f = p / "journal.json"
        if not f.exists():
            continue
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        m = j["moments"][-1] if j.get("moments") else None
        if m and m.get("closed") is None:
            k = len([t for t in m["reflections"].values() if t.strip()])
            state = f"Moment {m['number']} · open since {m['opened'][:10]} · {k} of {REFLECTIONS_RECOMMENDED} reflections"
        else:
            state = "no open moment"
        found.append({"dir": str(p), "slug": p.name, "activity": j.get("activity", p.name), "state": state,
                      "updated": j.get("updated", "")})
    return sorted(found, key=lambda x: x["updated"], reverse=True)


def save_notes(j: dict, text: str) -> Path:
    """Researcher notes live next to the journal they describe."""
    path = Path(j["dir"]) / "notes.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_notes(j: dict) -> str:
    path = Path(j["dir"]) / "notes.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


# =============================================================================
# DRAWING: the polygon only (the page carries everything else)
# =============================================================================
INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
RAMP = {0: "#104281", 1: "#2a78d6", 2: "#6da7ec"}
FAR = "#b9b8b2"


def draw_polygon(values: list[dict], order: list[str], current: str, path: Path,
                 explored=(), starred=()) -> None:
    """One vertex per value; neighbours are the most similar values; the focus is rotated to the top.
    explored: vertices the person has had on a card (drawn with a ring).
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

    fig = plt.figure(figsize=(8.6, 7.4), facecolor=SURFACE)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    ax.set_xlim(-1.78, 1.78)
    ax.set_ylim(-1.5, 1.5)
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
        if name in explored:  # a ring around vertices the person has had on a card
            ax.scatter([x], [y], s=size * 2.6, facecolors="none", edgecolors=color if h <= 2 else INK_2,
                       linewidths=1.4, zorder=3.5)
        ax.scatter([x], [y], s=size, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
        lx, ly = 1.17 * x, 1.17 * y
        ha = "left" if x > 0.2 else "right" if x < -0.2 else "center"
        va = "bottom" if y > 0.85 else "top" if y < -0.85 else "center"
        label = ("★ " if name in starred else "") + display_name(by_name[name])
        label = textwrap.fill(label, 18)
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=12 if h <= 1 else 11,
                fontweight="bold" if h == 0 else "normal", color=INK if h <= 2 else INK_2, zorder=5)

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


def chat_loop(j: dict, backend, open_images: bool) -> None:
    """A tiny terminal version of the website's interactions, for testing without Streamlit."""
    print("\nKeep going. Type a message to chat, or:\n"
          "  /reflect <value> = <text>   write your reflection on one of this moment's three cards\n"
          "  /close                      close this moment (after at least two reflections)\n"
          "  /focus <value>              move around the polygon yourself\n"
          "  /keep <id>  /deny <id>      decide a queued change        /cards   /moments   /quit\n")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        names = [v["name"] for v in j["values"]]
        m = current_moment(j)
        if line in ("/quit", "/q", "/exit"):
            return
        if line == "/cards":
            show_markdown(cards_markdown(j))
        elif line == "/moments":
            show_markdown(moments_markdown(j))
        elif line.startswith("/reflect "):
            if "=" not in line:
                print("  usage: /reflect <value> = <text>")
                continue
            value, text = line[9:].split("=", 1)
            try:
                set_reflection(j, value.strip(), text)
                print(f"  reflection saved ({reflections_done(j)} of {REFLECTIONS_RECOMMENDED}); cards: {', '.join(m['cards'])}")
            except ValueError as e:
                print(f"  {e}")
        elif line == "/close":
            ok, msg = can_close(j)
            if not ok:
                print(f"  {msg}")
                continue
            if msg:
                print(f"  {msg}")
                if input("  close anyway? [y/N] ").strip().lower() != "y":
                    continue
            closed = close_moment(j, backend)
            print(f"\n  Moment {closed['number']} closed. {closed['changed']}\n")
            if closed.get("note"):
                print(f"  {closed['note']}\n")
            show_markdown(cards_markdown(j))
        elif line.startswith("/focus "):
            try:
                n = move_focus(j, line[7:])
                print(f"  focus is now {n}")
            except ValueError as e:
                print(f"  {e}; values: {', '.join(names)}")
        elif line.startswith("/keep ") or line.startswith("/deny "):
            q = decide_queued(j, line[6:].strip(), keep=line.startswith("/keep"))
            print(f"  {q['id']} {q['status']}: {describe_change(q)}" if q else "  no such queued change")
        else:
            reply, queued = chat_turn(j, backend, line)
            show_markdown(reply)
            for q in queued:
                print(f"  [queued {q['id']}: {describe_change(q)} — {q.get('reason', '')}]  /keep {q['id']} or /deny {q['id']}")
        if open_images:
            open_file(Path(j["dir"]) / "polygon.png")


def main() -> None:
    ap = argparse.ArgumentParser(description="Dialectical activity value search (v3: moments)")
    ap.add_argument("--backend", choices=["claude", "local", "mock"], default=os.getenv("LLM_BACKEND", "claude"))
    ap.add_argument("--model", help="model for the participant-facing steps (and hidden steps unless --hidden-model)")
    ap.add_argument("--hidden-model", help="optional cheaper/faster model for the hidden steps")
    ap.add_argument("--embed-model", help="embedding model on the local server (default: nomic-embed-text)")
    ap.add_argument("--order", choices=["auto", "embed", "model"], default=os.getenv("ORDER_MODE", "auto"),
                    help="how to order the polygon: embeddings when available (auto/embed) or the model")
    ap.add_argument("--answer", help="skip the interactive question and use this answer")
    ap.add_argument("--journal", help="reopen a journal by its folder name under --out")
    ap.add_argument("--out", default=os.getenv("JOURNALS_DIR", "journals"), help="folder that holds the journals")
    ap.add_argument("--no-open", action="store_true", help="don't open the polygon image automatically")
    ap.add_argument("--chat", action="store_true", help="after the result, keep going in the terminal")
    args = ap.parse_args()

    final_llm = make_backend(args.backend, args.model, args.embed_model)
    hidden_llm = make_backend(args.backend, args.hidden_model, args.embed_model) if args.hidden_model else final_llm

    if args.journal:
        j = load_journal(Path(args.out) / args.journal)
        print(f"\nReopened {j['activity']} · {list_journals(args.out)[0]['state'] if list_journals(args.out) else ''}\n")
    else:
        print(f"\n{OPENING_QUESTION}\n")
        answer = args.answer or input("> ").strip()
        if args.answer:
            print(f"> {answer}")
        activity, aspect = extract(hidden_llm, answer)
        while not activity:
            activity = input("\nWhat's the activity or hobby?\n> ").strip()
        while not aspect:
            aspect = input(f"\nWhat's one thing you want to get better at in {activity}?\n> ").strip()
        print("\nThinking about what else this activity might hold for you…", flush=True)
        j = open_journal(args.backend, final_llm, hidden_llm, answer, activity, aspect, args.out, args.order)
        print()
        show_markdown(j["message"])

    print()
    show_markdown(cards_markdown(j))
    img = Path(j["dir"]) / "polygon.png"
    print(f"\nPolygon saved to {img}  (order: {j['order_mode']}"
          + (f", neighbour similarity {j['similarity']}" if j["similarity"] else "") + ")")
    if not args.no_open:
        open_file(img)
    if args.chat:
        chat_loop(j, final_llm, open_images=not args.no_open)


# =============================================================================
# MOCK DATA (for --backend mock)
# =============================================================================
_MOCK_VALUES = [
    {"name": "Grip strength", "level": 1, "description": "The capacity to hold smaller and smaller holds for longer.",
     "relation": "Finger strength opens up harder problems, which is why it's the first thing most new boulderers chase.",
     "inside": "feeling where your weight sits in your hands and how long you can trust them"},
    {"name": "Tendon and body care", "level": 3, "description": "Listening to your body and training in a way you can sustain.",
     "relation": "Fingers adapt slowly; climbers who last learn rest, warm-ups and patience as part of the craft.",
     "inside": "noticing the small signals your body sends before anything hurts"},
    {"name": "Footwork", "level": 2, "description": "Placing your feet precisely and trusting them.",
     "relation": "Good feet take weight off your hands, so they quietly do much of the work grip gets credit for.",
     "inside": "feeling where your body is and letting your feet decide what your hands have to do"},
    {"name": "Movement efficiency", "level": 3, "description": "Climbing with the least wasted effort.",
     "relation": "Hips close to the wall and straight arms let you climb longer and more smoothly.",
     "inside": "feeling the wall through your hips and finding the line where nothing is forced"},
    {"name": "Flow", "level": 5, "description": "Full absorption in movement, where thinking falls away.",
     "relation": "On problems slightly below your limit, bouldering can become a kind of moving meditation.",
     "inside": "losing the sense of deciding, so one move simply follows the last"},
    {"name": "Movement aesthetics", "level": 4, "description": "Appreciating how a sequence looks and feels, not just whether it goes.",
     "relation": "Climbers talk about beautiful moves; style becomes its own reason to repeat a problem.",
     "inside": "caring about how a sequence looks and feels, and wanting to do it again for that"},
    {"name": "Creative setting", "level": 3, "description": "Inventing your own problems and eliminates.",
     "relation": "Making up climbs on the spray wall turns you from consumer of problems into author of them.",
     "inside": "seeing the wall as material and choosing which way a line could go"},
    {"name": "Route reading", "level": 2, "description": "Seeing the solution in the holds before you leave the ground.",
     "relation": "Reading a problem is a puzzle-solving pleasure that gets richer as your movement vocabulary grows.",
     "inside": "seeing the whole problem at once and choosing which way the sequence goes before you touch it"},
    {"name": "Connection to place", "level": 3, "description": "Relating to rock, landscape and the history of an area.",
     "relation": "Outdoor bouldering ties climbing to particular boulders, seasons and the people who climbed them first.",
     "inside": "feeling that this rock has a history and that you are now part of it"},
    {"name": "Community and shared beta", "level": 3, "description": "Belonging to a group that works problems together.",
     "relation": "Sessions are social; spotting, cheering and trading beta are central to how bouldering is done.",
     "inside": "seeing where everyone is and giving what you know so someone else can finish"},
    {"name": "Facing fear", "level": 3, "description": "Committing to moves that feel scary and learning how to fall.",
     "relation": "Highballs and dynamic moves teach a practical courage that carries well beyond the gym.",
     "inside": "noticing the moment you hesitate and what it takes to go anyway"},
    {"name": "Projecting persistence", "level": 3, "description": "Returning to one hard problem over many sessions.",
     "relation": "Projecting teaches patience and the satisfaction of slow, hard-won understanding.",
     "inside": "coming back to the same few moves and seeing them differently each time"},
]

_MOCK_INVITATION_BY_KIND = {
    "inversion": "Next time you climb, keep the goal you came with, but notice every hold where your fingers have to decide something.",
    "constraint": "For one session, only use the biggest holds you can find, and see what the climbing becomes.",
    "attention": "Pick one wall and watch what every other climber does with their feet before you touch it.",
    "stance": "Climb one session the way someone who comes for the people would: spot everyone, work every problem out loud, and leave when they leave.",
}


def _mock_values(prompt: str) -> str:
    return json.dumps(_MOCK_VALUES)


def _mock_invitations(prompt: str) -> str:
    """Build one invitation per value listed in the prompt, so the mock works after swaps too."""
    items = []
    for m in re.finditer(r"^\d+\. (.+?) \(hops (\d+), suggested shape: (\w+)\)", prompt, flags=re.M):
        name, hops, kind = m.group(1), int(m.group(2)), m.group(3)
        inv = _MOCK_INVITATION_BY_KIND.get(kind, _MOCK_INVITATION_BY_KIND["constraint"])
        items.append({"value": name, "kind": kind, "invitation": inv,
                      "find": f"People who've bouldered for years often say {name.lower()} is where the climbing started to feel like theirs.",
                      "near": f"{name} and your focus share the same holds; you meet it on the way." if hops in (1, 2) else ""})
    return json.dumps(items)


def _mock_reorder(prompt: str) -> str:
    names = re.findall(r"^\d+\. (.+?): ", prompt, flags=re.M)
    return "<polygon>\n" + json.dumps({"order": names}) + "\n</polygon>"


def _mock_chat(prompt: str) -> str:
    """Pick a canned chat reply from what the person just said (the last "Them:" line in the prompt)."""
    them = re.findall(r"^Them: (.*)$", prompt, flags=re.M)
    last = (them[-1] if them else "").lower()
    if "teach" in last:
        return _MOCK_CHAT["add"]
    if "resonat" in last:
        return _MOCK_CHAT["star"]
    if "focus on" in last:
        return _MOCK_CHAT["focus"]
    if "call it" in last:
        return _MOCK_CHAT["rename"]
    if "once i'm good" in last or "once i am good" in last or "when i'm good" in last:
        return _MOCK_CHAT["pushback"]
    return _MOCK_CHAT["plain"]


_MOCK_CHAT = {
    "plain": (
        "The climbers who get passed the best beta are usually the ones who hang around after they fall off. "
        "Next session, try staying at the wall for the five minutes after your last attempt and see who talks to you. "
        "Does anything on the far side of the polygon, like connection to place or facing fear, catch your interest "
        "even though it's nowhere near grip strength?"),
    "add": (
        "That's a value of its own: the moment you explain a move to someone newer than you. It isn't on your polygon. "
        "I've queued it for the end of this moment, in place of connection to place; keep it or deny it below.\n"
        "<polygon_update>\n"
        '{"add": [{"name": "Teaching a move", "description": "Explaining a sequence to someone newer than you.", '
        '"relation": "Bouldering gyms run on this; the first time you give beta that works, the problem becomes partly yours.", '
        '"level": 3, "inside": "seeing a problem through someone else\'s eyes and finding words for what your body knows", '
        '"replaces": "Connection to place", "reason": "you said the best part of last session was showing someone the heel hook"}]}\n'
        "</polygon_update>"),
    "star": (
        "Then that's one to keep. If what you liked was the trading of beta, you've found something that doesn't wait on "
        "your fingers. I've queued a mark on community and shared beta for the end of this moment.\n"
        "<polygon_update>\n"
        '{"star": [{"value": "Community and shared beta", "reason": "you said the beta trading resonates"}]}\n'
        "</polygon_update>"),
    "focus": (
        "You can move there whenever you like; I've queued it, and if you keep it the focus moves now.\n"
        "<polygon_update>\n"
        '{"focus": {"value": "Route reading", "reason": "you said you want to focus on reading problems"}}\n'
        "</polygon_update>"),
    "rename": (
        "That's a better word for it than mine. I've queued the rename for the end of this moment.\n"
        "<polygon_update>\n"
        '{"rename": [{"value": "Community and shared beta", "word": "the hang", "reason": "you call it the hang"}]}\n'
        "</polygon_update>"),
    "pushback": (
        "Fair. A counterexample from the gym: the people laughing hardest on a Tuesday night are usually working a problem "
        "none of them can do. Enjoying it and being good at it don't seem to arrive in that order. What would a session "
        "where you fell off everything and still liked it look like?"),
}


def _mock_close(prompt: str) -> str:
    """Read the reflections out of the prompt: star what was liked, move the focus if the model may."""
    refl = re.findall(r'^(FOCUS|NEXT TO IT): (.+?)\n.*?Their reflection: """(.*?)"""', prompt, flags=re.M | re.S)
    star = [name for _, name, text in refl if re.search(r"\b(liked|loved|resonat|more of)\b", text, re.I)]
    may_move = "null (they chose their own focus)" not in prompt
    next_focus = None
    if may_move:
        best = max(refl, key=lambda r: len(r[2]), default=None)
        if best and best[0] == "NEXT TO IT":
            next_focus = best[1]
    return json.dumps({
        "next_focus": next_focus, "star": star, "add": [],
        "changed": (f"Your focus moves to {next_focus}, because that's the reflection you had most to say about. "
                    if next_focus else "Your focus stays where it is. ") + (
                    f"{', '.join(star)} now counts as something that resonates." if star else "Nothing else changes."),
        "note": "Your reflections point at the feet more than the fingers. Keep an eye on what your hands do when your feet are quiet.",
    })


MOCK_REPLIES = {
    "extract": '{"activity": "bouldering", "aspect": "grip strength"}',
    "example": ("If that person focuses too hard on grip strength, they will miss out on things like the quiet "
                "satisfaction of reading a problem, the flow of moving well on easier climbs, and the friendships "
                "built while spotting and trading beta."),
    "values": _mock_values,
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
    "invite": _mock_invitations,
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
    "close": _mock_close,
    "reorder": _mock_reorder,
}


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nbye")
