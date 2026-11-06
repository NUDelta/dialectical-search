"""
Dialectical activity value search, v4: moves
Author: Claude, for Travis
Date: 10/20/26

A JOURNAL is one person's history with one activity. It holds a polygon whose vertices are
CLUSTERS of MOVES and a sequence of MOMENTS. A move is one thing an experienced practitioner
would tell a beginner to try inside the activity as it is actually done: a situation (when),
the thing to try (try) and the reason people who do this give (why). The polygon is built from
the moves: 20-30 moves are clustered on their embeddings, each cluster is named afterward, and
the clusters are arranged so neighbours are alike. A moment opens with three cards (the focus
cluster and the two beside it), each showing one move. The person asks themselves whether
they'd thought of it before (the check), goes and does the activity, comes back, says whether
a moment came up to try it (transfer), writes a reflection on each card, and closes the moment.
Only then does the polygon change: one stateless call reads the reflections together, with any
changes queued from chat, and opens the next moment. Chat facilitates and, when something
relevant comes up, QUEUES a change for the person to keep or deny.

Everything lives in one JSON file per journal (journals/<slug>/journal.json), rewritten after
every change, so moments can unfold over weeks and across tab closes.

Hidden model calls (each a fresh, stateless request):

  EXTRACT       answer                          -> activity, aspect
  PROMPT 1      activity, aspect                -> example (one sentence, kept as a variable)
  PROMPT MOVES  activity, aspect, answer        -> phases, 20-30 moves, the first three; re-asked once
                                                   when move_problems() finds something
  CLUSTER       moves                           -> 8-12 clusters on centered embeddings (numpy only);
                                                   the cluster nearest the aspect is the first focus
  PROMPT NAME   clusters of moves               -> name, inside, find per cluster (+ the message);
                                                   groups and orders too when the backend can't embed
  ORDER         cluster centroids               -> polygon order (greedy + 2-opt cycle, as v3)
  MORE          one cluster                     -> one more move, when "look closer" exhausts a cluster
  MODIFY        a move the person already does  -> a condition / loosen / pair on it (v4 §3)
  CHAT          one turn                        -> reply + optional <polygon_update>, which is QUEUED
  CLOSE         reflections, transfer, checks   -> next focus (unless the person moved), stars, up to
                + kept queue                       two vertex changes, an optional reframe, what changed
  REORDER       after a vertex change, when not ordering by embeddings

Travis's prompt text (PROMPT_1_EXAMPLE, PROMPT_2_VALUES, PROMPT_3_POLYGON) is unchanged from v1;
PROMPT_2_VALUES is no longer used (PROMPT MOVES took its place) and PROMPT_3_POLYGON now carries
the PROMPT NAME format block. Everything the code needs is asked for in the *_FORMAT blocks; the
other prompts are new text. Rules live in code: which ops each prompt may use, what a target may
point at, the vertex limit, the join threshold, the advance rule, the reframe cooldown.
See CLAUDE.md for the design and READING.md for where the ideas come from.

Run:
  python value_search.py                          # Claude via the `claude` command (your own subscription; personal testing only)
  python value_search.py --backend local          # local model via Ollama / LM Studio / any OpenAI-compatible server
  python value_search.py --backend mock           # no model at all; templated replies, for testing the flow
  python value_search.py --backend mock --chat    # ...then keep going in the terminal: check, reflect, chat, close moments
  python value_search.py --journal <slug>         # reopen a journal
"""
from __future__ import annotations

import argparse
import difflib
import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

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
# How many vertices (clusters) may be added or replaced when a moment closes. A move that joins an
# existing cluster, and a card advancing to its cluster's next move, are not vertex changes.
MAX_SLOT_CHANGES = 2
# PROMPT MOVES asks for this many moves, this many of them about the aspect itself.
MOVES_RANGE = (20, 30)
ASPECT_TARGETS = (3, 6)   # v5: 3-6 (v4: 3-5), since there are now more things they already do to modify
# Clustering: k = clamp(round(n / CLUSTER_DIVISOR), *CLUSTERS_RANGE); a cluster may be a single move.
CLUSTERS_RANGE = (8, 12)
CLUSTER_DIVISOR = 2.5
MAX_CLUSTERS = CLUSTERS_RANGE[1]
# A kept add joins the nearest cluster when its centered cosine to the centroid is at least this;
# otherwise it becomes a new vertex. A guess until there are real embeddings to look at (spec v4 §7).
JOIN_THRESHOLD = 0.5
# A card whose move got transfer: no this many moments running advances to the cluster's next move.
MISSES_TO_ADVANCE = 2
# A denied reframe isn't proposed again for this many moments.
REFRAME_COOLDOWN = 3

# The hidden tags on a move (spec v4 §4-5). The page never shows them.
ASPECT_ID = "aspect"                                    # the reserved target: the thing they came in wanting
KINDS = ("do", "notice", "say", "be")
WHO = ("solo", "one other", "the group", "the other side")
OPS = ("extend", "condition", "loosen", "substitute", "pair", "name")
TARGET_OPS = ("condition", "loosen", "pair")            # these modify something: they need a target
MOVES_OPS = ("extend", "substitute", "name", "condition", "loosen")   # what PROMPT MOVES may use
MODIFY_OPS = ("condition", "loosen", "pair")            # what PROMPT MODIFY may use
MORE_OPS = ("extend", "substitute", "name")             # what "look closer" generation may use
CHAT_OPS = ("extend", "substitute")                     # what a chat (or close) add may use
STATES = ("unchecked", "new", "known", "done")
# The check (spec v4 §3), in Travis's v5 wording. Same three states as v4; the page shows them in this order.
CHECK_QUESTION = "Have you thought about this before?"
CHECK_LABELS = {"done": "Yes, I have, and I actively engage in this part of the activity.",
                "known": "Yes, I have, but I don't engage in it actively.",
                "new": "No, I haven't thought about it at all."}
# v5: the person read (PROMPT PERSON). At most this many short follow-up questions, each at most this many words.
MAX_PERSON_QUESTIONS = 2
# v5: one value per moment. The polygon's values are hidden from the person; a moment shows three specific things
# to try from one value, written up at moment time (PROMPT EXPAND). PER_VALUE is the default for new journals;
# v4 journals (and the tests that exercise v4's neighbour moment) use the v4 moment.
PER_VALUE = True
VALUE_MOVES = (3, 4)                                     # specifics per value asked of PROMPT MOVES (VALUES)
VALUE_MOVES_RANGE = (24, 48)                             # 8-12 values x 3-4 specifics
CARD_STEPS = (3, 5)
CARD_LINES_MAX = 4
SCENE_LINES = (3, 6)                                     # v5: "Imagine you're ..." plus 2-5 lines of who is where
WHEN_MIN_WORDS = 8                                       # v5: a move's situation is a moment, not a category ("On defense")
PERSON_QUESTION_WORDS = 18
PERSON_ID = re.compile(r"p\d+")
FOR_THEM = ("gap", "already", "goal", "other")           # v5: what a value is for this person (a tag on each of its moves)
FOR_WHOM = ("self", "other")                              # v5: whose next moment a move mostly changes                         # ids of the things the person said they already do (p1, p2, ...)
# The transfer question above the reflection box, worded by the move's kind (spec v4 §3).
TRANSFER_QUESTIONS = {
    "do": "Did a moment come up where you could try this?",
    "notice": "Did you see it?",
    "say": "Did you say it — and did anyone respond?",
    "be": "Was there a stretch where you were doing it this way?",
}
# The two worked examples in PROMPT_MOVES_FORMAT come from these activities and no others (spec v4 §10,
# rule 2): one solo, one group, far from sport. They must never get a ground-truth file; a test checks.
EXAMPLE_ACTIVITIES = ("playing a piece on an instrument", "singing in a choir")

# =============================================================================
# PROMPTS
# =============================================================================
# Travis's bracketed placeholders ({the activity}, {that one aspect}, {an activity}, ...)
# are all mapped to two variables:
#     {activity}  e.g. "playing a piece on an instrument", "singing in a choir"
#     {aspect}    e.g. "the fast passage", "holding my part"
# The hidden EXTRACT step returns both as phrases that already fit the slots
# ("get better at {aspect} in {activity}"), which is what keeps the grammar right
# for any answer without rewriting the sentences.
#
# Placeholders that the MODEL is meant to fill in (like "[other aspects of ...]")
# are in square brackets so Python leaves them alone.
#
# The *_FORMAT blocks are appended after the prompt text. They tell the model how to
# package its answer so the code can read it, and they carry the behavioural steering,
# so Travis's prompt text stays his wording apart from two typo fixes
# (focues -> focuses, inconceved -> unconceived). The prompts that are new in v3/v4
# (moves, more, modify, chat, close, reorder) are Claude's wording and may be rewritten.

EXTRACT_PROMPT = """A participant was asked: "{question}"

Their answer:
\"\"\"{answer}\"\"\"

Pull out two things:
- "activity": the activity or hobby, as a short noun or gerund phrase that reads naturally in the sentence "I have a friend who wants to get better at X in ___." Examples: "{example_solo}", "{example_group}".
- "aspect": the one thing they want to get better at, as a short noun phrase that reads naturally in "...wants to get better at ___ in [the activity]." Examples: "the fast passage", "holding my part when the other section comes in".
Keep their meaning; only adjust wording so it fits the sentence. If they did not mention one of these, use null.

Return only JSON, nothing else: {"activity": "...", "aspect": "..."}"""


# -----------------------------------------------------------------------------
# PROMPT PERSON (v5): what an experienced friend finds out first. New text, Claude's wording.
# -----------------------------------------------------------------------------
PROMPT_PERSON = """Someone getting into {activity} was asked: "{question}"
Their answer:
\"\"\"{answer}\"\"\"
{qa}
You have done {activity} for years. Before you suggest anything, you want to know where they are, the way a friend who does it would size someone up from a sentence or two. From their words (and nothing you'd have to invent):
- "level": how far along they seem, as a short guess ("brand new", "played as a kid, back for a few weeks"). Make a modest guess: someone who only talks about {aspect} is usually new, but don't decide more than their words support.
- "evidence": the words of theirs that point there.
- "does": the things they already do or know in {activity}, each as a short phrase in their words where you can: what they said, or what their words clearly imply (if they say they're bad at {aspect}, they still take part through {aspect}). Not things you'd guess they might do, and not things they want or hope for: wanting something to happen is not doing anything.
- "defaults": the parts of {activity} that anyone taking part the way they do literally has to do whether they think about it or not, because the activity forces them (the turn comes to you; someone has to be dealt with; the thing in front of you has to be started). Someone this new does these, badly or well, without seeing them as choices. Two or three short phrases, only what is truly forced: not things a beginner could easily be standing around not doing.
- "idle": the kind of moment in {activity}, done the way they do it, when nothing is required of them and, from what they've said, they most likely stand and wait, watch, or carry on with the one thing they named. Give the biggest one first, as "when ...", described from where they stand and as broadly as is honest: one description that covers every time it happens, however {activity} divides those times up (a coach's chart may split it into several parts; to them it is all "nothing for me to do right now"). Add a second only if it is a genuinely different kind of moment. This is usually where the biggest gap is: a part of {activity} that experienced people are busy in and they haven't noticed is there.
- "context": how, where and with whom they do it, if they said; otherwise "".
- "enough": true if this is enough to know what to tell them first. false only if one or two facts would change your suggestions a lot: usually how long and how often they've done it, the setting and who they do it with, or what else they already do besides {aspect}.
- "questions": only when "enough" is false: one or two short questions about exactly those facts, each under 15 words and answerable in a few words. Never ask about technique, what they want, or anything their answer already says. Otherwise [].

Return only JSON, nothing else:
{"level": "...", "evidence": "...", "does": ["..."], "defaults": ["..."], "idle": ["when ..."], "context": "...", "enough": true, "questions": []}"""

PROMPT_PERSON_QA = """
They also answered:
{pairs}
That's all you'll get from them: set "enough" to true and "questions" to [].
"""


PROMPT_1_EXAMPLE = (
    "Think of an example of a greater good in the activity of {activity} that might be ignored "
    "when one focuses too hard on only improving at the one aspect of {aspect} within {activity}. "
    "Frame it in the grammar of 'if that person focuses too hard on {aspect}, they will miss out "
    "on things like [other aspects of {activity}]'."
)
PROMPT_1_FORMAT = "\n\nReply with only that one sentence."


# v3's PROMPT 2 (Travis's wording), retired in v4: PROMPT MOVES took its place. Kept, unused, so the wording isn't lost.
PROMPT_2_VALUES = """I have a friend who wants to get better at {aspect} in {activity}. I want to challenge the idea that the activity should be pursued within that desire to improve at one such aspect, or in other words, to challenge the consequentialist approach towards {activity}.

With the understanding that all activities have a myriad ways of providing value for the participant that are often unclear and unconceived of by new participants (e.g. Talbot Brewer and dialectical activities), can you help me articulate 10-12 values of {activity} ranging from consequential, concrete aspects (such as the one aspect my friend wants to improve at) to ideas that are beyond just "getting better"—I think this whole getting better thing is overdone and it takes away from getting the value from {activity} itself.

For the 10-12 values, I want one brief sentence describing that value and another sentence or two explaining how it relates to the activity."""


# -----------------------------------------------------------------------------
# PROMPT MOVES (spec v4 §2.1). New text, Claude's wording; the format block is what the code reads.
# -----------------------------------------------------------------------------
PROMPT_MOVES = """You have done {activity} for years. You're watching someone who has just started and who, right now, cares only about {aspect}. In their own words: \"\"\"{answer}\"\"\"

What you can tell about them so far:
{person}

Over the next few times they do it, you'd tell them things to try: not things to practise on their own, but things to do inside {activity} as it's actually done, when a particular situation comes up.

First, list the parts {activity} divides into, the way people who do it would divide it (3-6 short phrases).

Then list 20-30 things you'd tell them to try. For each: the situation it applies in, the thing to try, and the reason you'd give, the reason people who've done this a long time actually give, in the words they use. Include:
- things they haven't thought of yet, in parts of {activity} they aren't looking at;
- things they already do that you'd have them do differently: add a condition, relax a rule they over-apply, do less of one thing and more of another;
- words people who do this use that a beginner wouldn't know, and what they mean;
- how people who do this treat each other, and what makes someone good to do it with;
- 3-5 that are about {aspect} itself, done differently.

Then say which three you'd say first. Pick them the way a friend who has done {activity} for years picks for this person, from what they already do and how new they are: the three that would open up the most of {activity} for them right now. That means a part of {activity} where, right now, they'd have nothing to do or nothing to look at; a situation that comes up often; something that makes sense to them from one short explanation; and something they could do the first time the situation comes up, without first getting better at anything. Build on what they already do: add one new decision or one new thing to look at to something they already do. If something needs them to read a complicated situation they can't read yet, it's too far for now; pick the simpler thing that leads toward it. Don't pick something they already do, and don't make the first three about {aspect} itself, or about getting what they want {aspect} for: a quicker route to their goal keeps them looking at {activity} the way they already do. Pick things that give them something to do, or something to look at, in a part of {activity} their goal doesn't point them at.

For any that only makes sense after another, say which."""

PROMPT_MOVES_FORMAT = """

Output format (my code reads your reply, so follow it exactly): return only one JSON object and no other text.
{"phases": ["3-6 short phrases: the parts {activity} divides into"],
 "moves": [{"id": "m01", "when": "the situation it applies in, in the words people who do {activity} use; one clause", "try": "the thing to try, in plain words: one sentence, or 2-3 short steps on separate lines (1. ... 2. ...) they could remember in the middle of {activity}", "why": "what's going on in {activity} that makes this work (what the others do, what changes), in one or two short sentences, the way an experienced person would explain it", "kind": "do|notice|say|be", "who": "solo|one other|the group|the other side", "phase": "one of the phases above", "op": "extend|substitute|name, or condition|loosen for a move about something they already do", "targets": "only on a move about something they already do: exactly the word aspect (for {aspect}) or that thing's id (p1, p2, ...); never a topic or a skill; leave it out of every other move", "after": "optional: the id of a move this one only makes sense after", "to": "only for a substitute about {aspect} itself: 2-4 words naming what they'd work on for now"}],
 "first": ["the three ids you'd say first"]}

The tags are for my code, never for them:
- "kind": do (something to do), notice (something to see or hear), say (something to say, or a word of the practice), be (how to carry yourself, how to treat the others).
- "who": whom the move involves: solo, one other, the group, or the other side.
- "op": extend (something to try in a part of {activity} they aren't looking at); substitute (less of this, more of that, where they'd normally do the first); name (a word people who do this use, and what it means); condition (a when attached to something they already do); loosen (a rule they over-apply, relaxed: "you don't have to ... unless ...").
- What we know they already do is {aspect} and the things listed with ids above ({known_ids}), including what {activity} forces on them. A condition or a loosen is always about one of those and carries "targets": "aspect" or that id; other do-it-differently advice is a substitute (with "targets": "aspect" when it is about {aspect} itself, otherwise without targets) or an extend. 3-5 moves carry targets in all.
- 20-30 moves, each a different thing to try (never the same "try" twice). "first" names three ids from the list. "after" only points at ids in the list, never in a circle.

Each move is done inside {activity} as they actually do it, without pausing it, not in a practice set apart from it. No counts, no reps, no sets, no "practise this", and nothing that is finished once it's done. The "why" says what happens in {activity} when you do or don't do the move; it never promises anything about {aspect} or about getting better, and it never sells the move. Nothing that would read the same for any other activity, and no catch-alls ("have fun", "enjoy the moment").

If {activity} is done alone, "who": "solo" is normal and the rule still holds: the move happens inside a real session of it, not in an exercise with reps. If {activity} is itself a kind of practice, the session is the activity, and the move is something to do inside a session when a situation comes up.

Two examples of the shape, from other activities (the shape only; the content for {activity} is yours):
- {example_solo}: when "You reach the passage you always stumble on", try "Keep going at the same speed and let the wrong notes happen; don't stop to fix them.", why "Stopping teaches your hands that the passage is a place to stop. Players who perform learn to arrive on the other side of it."
- {example_group}: when "You can't hear your own voice in the chord", try "Sing a touch quieter and listen for the person beside you instead.", why "A choir tunes to its neighbours, not to itself; the moment you can hear yourself is usually the moment you've stopped blending.\""""

PROMPT_MOVES_VALUES = """You have done {activity} for years. You're watching someone who has just started and who, right now, cares only about {aspect}. In their own words: \"\"\"{answer}\"\"\"

What you can tell about them so far:
{person}

Over the next few weeks you'll give them things to try: not things to practise on their own, but things to do inside {activity} as it's actually done, when a particular situation comes up.

First, list the parts {activity} divides into, the way people who do it would divide it (3-6 short phrases).

Then list 8-12 values of {activity}: the broad things people who have done it for years care about in it (one of them is {aspect} itself). Name each one the way a friend would point out a part of {activity} to this person: by the kind of moment it happens in, or by what people who do it call that part. Make sure the things experienced people are busy with in the moment listed above where they have nothing to do are in the list, under whichever values they belong to: the big, plain ones, and, where they do {activity} with others, the ones done for someone else (making room, blocking, setting something up, backing someone up) as well as the ones that get them the next turn, because doing something for someone else is the part of {activity} a beginner can't see from inside their own goal. Under each value, give exactly 3 specific things to try that make that value happen: the big, plain ones that come up in nearly every session and that a friend would tell a beginner in their first weeks, not refinements, special cases or rules. Each one is one concrete action in one concrete situation that comes up again and again when they do {activity} the way they do it: not the name of a technique, but that technique in a particular moment, the way a friend who has done {activity} for years would say it to them. In a choir, "stagger your breathing" is a name; "in the long phrase before the chorus, when the singer beside you breathes, hold on and take your breath a beat after them" is a thing to try. The situation says where they are, where the others (or the things that matter, if they do it alone) are, and what just happened, so they would recognise it the instant it comes up. A general principle ("stay aware", "move more", "communicate", "keep it moving") is a value, not a thing to try; a bare technique is a name, not a thing to try; under each value, give the actions in their moments. For each: the everyday name for the action, if people who do {activity} have one that a beginner hears in their first weeks (so they can think about it and talk about it with others who do it; most things have no name, and then the name is empty), a short title that says the action and its moment in plain words, the situation, the thing to try, and the reason people who've done this a long time actually give, in the words they use. Plain words throughout: if explaining a thing to try would need more than one word of {activity}'s own vocabulary, it's too far for now; pick the simpler thing. Include among them:
- things in parts of {activity} they aren't looking at yet, above all in the moments where they have nothing to do;
- things they already do that you'd have them do differently: add a condition, relax a rule they over-apply, do less of one thing and more of another;
- how people who do this treat each other, and what makes someone good to do it with.

Then say which three things you'd say first. Pick them the way a friend who has done {activity} for years picks for this person, from what they already do and how new they are: the three that would open up the most of {activity} for them right now. That means the three things for the moment where they have nothing to do, wherever in the list you filed them (they need not share a value); otherwise, a part of {activity} where, right now, they'd have nothing to do or nothing to look at; a situation that comes up often; for these first three, things to do rather than things to notice, each with a moment that announces itself (something just happened, so they know it's now) rather than a state to keep up all the time; each a definite action on a definite person, thing or spot (stand here, turn your back to them, step in front of him) rather than "go toward" or "move to"; the thing that makes them a participant in what happens next rather than the thing that only gets them out of its way; where others are involved, at least one of the three done for someone else; none from a value that is their goal or a part they already take part in; something that makes sense to them from one short explanation; and something they could do the first time the situation comes up, without first getting better at anything. Build on what they already do: add one new decision or one new thing to look at to something they already do. If something needs them to read a complicated situation they can't read yet, it's too far for now; pick the simpler thing that leads toward it. Don't pick something they already do, and don't make the first three about {aspect} itself, or about getting what they want {aspect} for: a quicker route to their goal keeps them looking at {activity} the way they already do. Pick things that give them something to do, or something to look at, in a part of {activity} their goal doesn't point them at.

For any that only makes sense after another, say which."""

PROMPT_MOVES_VALUES_FORMAT = """

Output format (my code reads your reply, so follow it exactly): return only one JSON object and no other text.
{"phases": ["3-6 short phrases: the parts {activity} divides into"],
 "values": [{"name": "2-5 words: the value, named by its moment or by what people who do {activity} call that part", "for_them": "goal if its things are mostly ways to get {aspect} itself; already if they already take part in it (something they named, or something {activity} forces on anyone doing it their way); gap if it is a part of {activity} where, right now, they have nothing to do or nothing to look at; else other", "moves": [{"id": "m01", "term": "the everyday name for this action, if a beginner would hear one in their first weeks (one or two words); otherwise ''", "title": "the action and its moment in plain words, 4-9 words: the shape 'Do X when Y'", "when": "the concrete situation: where they are, where the others are, what just happened; one or two sentences they'd recognise the instant it comes up", "try": "the thing to try, in plain words: one sentence, or 2-3 short steps on separate lines (1. ... 2. ...) they could remember in the middle of {activity}", "why": "what's going on in {activity} that makes this work (what the others do, what changes), in one or two short sentences, the way an experienced person would explain it", "kind": "do|notice|say|be", "who": "solo|one other|the group|the other side", "for_whom": "self if what it mostly changes is what they themselves get next; other if it mostly changes what someone else can do", "phase": "one of the phases above", "op": "extend|substitute|name, or condition|loosen for a move about something they already do", "targets": "only on a move about something they already do: exactly the word aspect (for {aspect}) or that thing's id (p1, p2, ...); never a topic or a skill; leave it out of every other move", "after": "optional: the id of a move this one only makes sense after", "to": "only for a substitute about {aspect} itself: 2-4 words naming what they'd work on for now"}]}],
 "first": ["the three ids you'd say first"]}

The tags are for my code, never for them:
- "kind": do (something to do), notice (something to see or hear), say (something to say, or a word of the practice), be (how to carry yourself, how to treat the others).
- "who": whom the move involves: solo, one other, the group, or the other side. "for_whom": whose next moment it mostly changes, theirs (self) or someone else's (other).
- "op": extend (something to try in a part of {activity} they aren't looking at); substitute (less of this, more of that, where they'd normally do the first); name (a word people who do this use, and what it means); condition (a when attached to something they already do); loosen (a rule they over-apply, relaxed: "you don't have to ... unless ...").
- What we know they already do is {aspect} and the things listed with ids above ({known_ids}). A condition or a loosen is always about one of those and carries "targets": "aspect" or that id; other do-it-differently advice is a substitute (with "targets": "aspect" when it is about {aspect} itself, otherwise without targets) or an extend. 3-5 moves carry targets in all.
- 8-12 values, each with exactly 3 moves; ids are unique across all values (m01, m02, ... in order). Each move a different thing to try (never the same "try" twice). "first" names three ids from anywhere in the list. "after" only points at ids in the list, never in a circle.

Each move is done inside {activity} as they actually do it, without pausing it, not in a practice set apart from it. No counts, no reps, no sets, no "practise this", and nothing that is finished once it's done. The "why" says what happens in {activity} when you do or don't do the move; it never promises anything about {aspect} or about getting better, and it never sells the move. Nothing that would read the same for any other activity, and no catch-alls ("have fun", "enjoy the moment").

If {activity} is done alone, "who": "solo" is normal and the rule still holds: the move happens inside a real session of it, not in an exercise with reps. If {activity} is itself a kind of practice, the session is the activity, and the move is something to do inside a session when a situation comes up.

Two examples of the shape, from other activities (the shape only; the content for {activity} is yours):
- {example_solo}: title "Play through the passage you always stop at", when "You reach the passage you always stumble on", try "Keep going at the same speed and let the wrong notes happen; don't stop to fix them.", why "Stopping teaches your hands that the passage is a place to stop. Players who perform learn to arrive on the other side of it."
- {example_group}: title "Sing quieter when you can't hear yourself", when "You can't hear your own voice in the chord", try "Sing a touch quieter and listen for the person beside you instead.", why "A choir tunes to its neighbours, not to itself; the moment you can hear yourself is usually the moment you've stopped blending.\""""

# -----------------------------------------------------------------------------
# PROMPT FIRST (v5, 10/26): the first moment's three, as its own call. The criteria are the ones Travis's friend gave for
# why one suggestion beats another for a beginner (easy to do, easy to explain, opens a whole new way of taking part,
# explorable alone), ranked. A pick buried at the end of PROMPT MOVES VALUES came out bland (an eval showed it).
# -----------------------------------------------------------------------------
PROMPT_FIRST = """You have done {activity} for years. A friend who's newer to it told you: \"\"\"{answer}\"\"\"

What you can tell about them:
{person}

You've listed the things you'd tell them to try over the coming weeks, each with the value of {activity} it belongs to:
{listing}

Pick the three to give them first, the way a friend who knows {activity} well picks for this person. In order of importance:
1. They are for the moment where they have nothing to do (listed above): the moment that comes up most and that they haven't noticed is a part of {activity} at all.
2. Each one gives them a new job in that moment, every time it comes up: something they do, with a definite action (stand here, turn your back to them, step in front of him), in a moment that announces itself. Not getting out of the way, not waiting better, not something they already do or {activity} makes them do anyway.
3. Together the three open up different sides of that moment (what they can do for someone else, what they can do against someone, what they can do with the thing itself), not three versions of one idea. Where they do {activity} with others (partners, a group, people on their side), at least one is done for someone else: that is the part of {activity} a beginner can't see from inside their own goal. Where they do it alone, or only against an opponent, don't reach for company; the three are about the thing itself.
4. Easy to do the first time it comes up, without first getting better at anything, and easy to explain why it works in one short explanation at their level. If one needs them to read something they can't read yet, pick the simpler thing that leads toward it.
5. None is their goal, {aspect}, or a quicker route to it.

Prefer the plain, named thing people have told beginners for years over a clever refinement."""

PROMPT_FIRST_FORMAT = """

Output format: return only JSON, no other text.
{"first": ["three ids from the list, best first"], "why": "two or three sentences on why these three, for this person, now"}"""


# -----------------------------------------------------------------------------
# PROMPT EXPAND (v5): the three cards of a moment, written up the way the 10/24 ChatGPT reply was. New text.
# -----------------------------------------------------------------------------
PROMPT_EXPAND = """You have done {activity} for years, and you're helping a friend who's newer to it (they started out wanting to get better at {aspect}{aspect_note}).{person_note}
{history}
This week you're giving them these things to try:
{items}

Write each one up the way you'd explain it to a friend so they could do it the next time they do {activity} without asking you anything: plain words, short sentences, one idea per line. Everyday words for everything; the only word of {activity}'s own vocabulary on a card is the one its action is called, if it has one, and it is explained once in one sentence. No second one.
- "title": what to do and when, as a short instruction in plain words (under 10 words).
- "builds_on": one sentence to them, starting with "You", naming something they already do or said (or wrote last time) that this builds on.
- "scene": set up one specific moment, the way you'd draw it for them: start with "Imagine you're" and the way they actually do {activity}, then 3-5 short lines saying exactly where they are, what's around them (where each other person is, or, if they do it alone, what's in front of them and where they are in it), and what just happened. Refer to other people by their role in that moment (the one who has it right now; the one you're up against; the person beside you; the one across from you), never by an invented name.
- "normally": one sentence on what someone at their level would normally do in that moment ("Normally, you might ...").
- "steps": what to do in that scene, 3-5 short numbered steps that refer to the people (by role), things and places in it, each something they could remember in the middle of {activity}.
- "called": if the action has an everyday name in {activity} (the one given above, when there is one), one sentence that gives it and says what it is in plain words: "This is called a X: ..." Otherwise "". Never more than one name, and no other special words anywhere on the card.
- "enough": one sentence on what doesn't have to go right for the try to count ("You don't need to ... for this to be useful."). It's about trying it, not succeeding.
- "why": why it works in that scene: what's going on (what the others do, or what the material, the body or the instrument does) and what changes when they do this, 2-4 short lines, so they could work it out for themselves.
- "key": one sentence naming the single thing that's different about this, compared with what they'd normally do (it will be shown in bold).
- "experiment": 2-3 other moments to try the same thing in, or one thing to change about it, each a line ("Try it when ..."), so they can see which moments it works in and start to recognise new ones; then one line saying what to watch for across them.
- "watch": one line on when not to, or the one thing that commonly goes wrong; or "".
Don't name the value or theme these belong to. Don't tell them what they'll feel, enjoy or value, and don't promise they'll get better: explain what to do and how {activity} works, and let them find out what it's like. No counts, no reps, nothing to finish."""

PROMPT_EXPAND_FORMAT = """

Output format: return only JSON, no other text.
{"cards": [{"id": "the id given above", "title": "...", "builds_on": "...", "scene": ["Imagine you're ...", "..."], "normally": "Normally, you might ...", "steps": ["..."], "called": "This is called a ...: ..." or "", "enough": "You don't need to ...", "why": ["..."], "key": "...", "experiment": ["Try it when ...", "..."], "watch": "..."}]}"""

PROMPT_MOVES_RETRY_NOTE = """

A previous attempt at this had these problems: {problems}. Return a whole new answer that avoids them."""


# -----------------------------------------------------------------------------
# PROMPT NAME: PROMPT 3's slot (spec v4 §2.3). Travis's text, verbatim, followed by a new format block.
# The {values_list} slot carries the clusters as numbered groups of moves (or, when the backend can't
# embed, the flat list of moves, and the model groups them too).
# -----------------------------------------------------------------------------
PROMPT_3_POLYGON = """I have a friend who wants to get better at {aspect} in {activity}. I want to challenge the idea that the activity should be pursued within that desire to improve at one such aspect, or in other words, to challenge the consequentialist approach towards {activity}.

Although it is a valid goal to desire improvement in {aspect}, I feel that such a concrete desire limits the way my friend can more broadly appreciate the activity. For example, {example} However, it would be awesome if they could have more fun and experience {activity} where they are. I'm not saying that they should not desire improvement, but rather that there should be a way of engaging with all or more of what {activity} offers instead of having the sole consequential goal of improving at {aspect}.

I have attached to this prompt a list of values about {activity}. Some of them reflect more concrete, consequential values of {activity} (e.g. {aspect}) and others reflect values that may be harder to explore in the activity when focusing on improving at {aspect}.

I want you to represent this list of values into a polygon visualization where the polygon has the same number of edges as the number of values attached to this prompt. Then, arrange at each vertex one of the values. However, don't place the values randomly. Place them adjacently in such a way that each value-item is most adjacent to the two other most similar value-items from the list of {activity} values. The reason is, I want to use this visualization to expand my friend's conception of value in the activity. The goal is to suggest exploring the two adjacent vertices, or at least nearby vertices to the specific vertex that my friend is focusing on to try to expand their conception of value within the activity. My hope is that you can help me articulate some of the values that {activity} offers that my friend might be overlooking, especially including examples of things my friend could be doing or thinking about doing rather than just "getting better." I also hope you can generate an image of my friend's relationship to that activity explaining where they are at the moment and how they can start expanding their conception of value.

ATTACHED LIST OF VALUES ({n_values}):
{values_list}"""

PROMPT_NAME_FORMAT = """

Output format: my code draws the polygon image from your answer, so don't try to make an image. Each numbered GROUP in the attached list is one value of {activity}, described by the things people who do it would tell a beginner to try when that value is in play; a group that already carries a name keeps that name. Reply with this block first:

<polygon>
{"values": [{"group": 1, "name": "2-4 words: the name people who do {activity} would give this value, using the practice's own term where there is one; for the group about {aspect} itself, my friend's own word for {aspect}; an existing name unchanged", "inside": "one sentence: what you attend to when these things are in play, written without naming a skill and without training words", "find": "one sentence on what people who have done {activity} for years tend to find in this value that newcomers can't see yet, starting 'People who've done this for years often say' or similar; a provisional reason, not a promise"}],
 "order": [every group number from the list, exactly once, in the order they go around the polygon; neighbours in this list (and the last and first items) should be the most similar values],
 "current_vertex": the number of the group my friend is focused on right now}
</polygon>"""

PROMPT_NAME_GROUP_FORMAT = """

Output format: my code draws the polygon image from your answer, so don't try to make an image. The attached list is not yet grouped into values: it is the things people who do {activity} would tell a beginner to try. Group them into {k} values of {activity}, so that the things in one group are alike in what they ask of the person (a group may hold a single item; every item goes in exactly one group), and name each. Reply with this block first:

<polygon>
{"values": [{"name": "2-4 words: the name people who do {activity} would give this value, using the practice's own term where there is one; for the group about {aspect} itself, my friend's own word for {aspect}", "inside": "one sentence: what you attend to when these things are in play, written without naming a skill and without training words", "find": "one sentence on what people who have done {activity} for years tend to find in this value that newcomers can't see yet, starting 'People who've done this for years often say' or similar; a provisional reason, not a promise", "moves": ["the ids of the items in this group"]}],
 "order": [every value's position in the list above (1 = the first), exactly once, in the order they go around the polygon; neighbours in this list (and the last and first items) should be the most similar values],
 "current_vertex": the position of the value my friend is focused on right now}
</polygon>"""

PROMPT_NAME_MESSAGE_FORMAT = """
Then, after the block:
<message>
Your response, written directly to my friend in the second person (I'll pass it along), in Markdown, under 300 words, in this order:
1. Under the heading "Your goal, done well": a short, practical take on getting better at {aspect} with a long-term view. Specific to {activity}; no stock phrases such as "it's a journey, not a destination" or "trust the process".
2. Under the heading "Why there's more here": in three to five sentences, what a broader conception of value in {activity} opens up for them, grounded in {activity} itself rather than in generalities about hobbies.
Don't describe the polygon or where they are on it, and don't list things to try; the picture and the cards that go with it do that.
</message>"""


# -----------------------------------------------------------------------------
# The move layer. New text; see READING.md for the sources.
# -----------------------------------------------------------------------------
# A move's tags (op, kind, who, phase) are internal. The page never shows them (spec v4 §1, §8); the
# person reads a situation, a thing to try, and a reason. Where each idea comes from, and how solid it is:
#   why        - Callard, Aspiration (2018): a proleptic reason, acted on before the person can see what it is
#                for; the reflection box is where they say what it turned out to be for. Philosophical.
#   extend     - Brewer, The Retrieval of Ethics (2009): a dialectical activity shows more of its value through
#                engagement; a move in a part of the activity they aren't looking at is a way in. Philosophical.
#   condition  - the constraints-led approach (Newell 1986; Davids, Button & Bennett 2008): change one condition
#                of the task and let the person find the rest. v3's "constraint" shape, now attached to something
#                the person already does. Empirical literature in motor learning (about skill, not value).
#   loosen     - anti-propositionalism in miniature (Brewer): the beginner holds a rule, the experienced player
#                holds a disposition with exceptions. Philosophical.
#   substitute - "for one session, less of this, more of that" is Nguyen's striving play (Games: Agency as Art,
#                2020): take on a temporary shape of agency for what it shows. v3's "inversion" shape. Philosophical.
#   name       - MacIntyre, After Virtue (1981), ch. 14: a practice has a vocabulary, and speaking it is partial
#                membership; its goods are recognized only from inside. Philosophical.
#   defer      - the `after` field, and "comes after" on a deferred goal: Callard's aspirant accepting an order
#                she doesn't yet understand. Philosophical.
#   kind: notice - Murdoch, The Sovereignty of Good (1970), after Weil: attention as "a just and loving gaze".
#                Empirical neighbour: perceptual attunement (Gibson 1979; Fajen, Riley & Turvey 2009; Mann et al.
#                2007): experts see more opportunities for action in the same situation. NOT Wulf (2013): that work
#                is about where to point attention while executing a movement (a different construct), and its
#                main effect mostly disappears after correcting for publication bias (McKay et al. 2024).
#                v3's "attention" shape.
#   kind: be   - Callard (2018): the aspirant becomes someone by modelling herself on that person; also how people
#                who do this treat each other (MacIntyre's practice again). v3's "stance" shape.
# Why moves instead of invitations: v3's invitations forbade naming an outcome, which was written against
# set-apart techniques and accidentally forbade the thing that worked in the 10/15 diary: a move done inside
# the activity, with the reason an experienced person gives. A move's why may say what happens in the
# activity (the proleptic reason); it may not promise what the person will get (Nguyen 2024, value capture).
# Why "find" is tentative: MacIntyre (1981): goods internal to a practice can only be recognized by those
# with experience of it. "find" is written as a provisional reason, per cluster.

# A single move as JSON, for the one-move prompts (MODIFY, MORE). The ops slot differs per prompt.
MOVE_JSON = """{"when": "the situation it applies in, in the words people who do {activity} use; one clause", "try": "the thing to try, in plain words: one sentence, or 2-3 short steps on separate lines (1. ... 2. ...)", "why": "what's going on in {activity} that makes this work (what the others do, what changes), in one or two short sentences, the way an experienced person would explain it", "kind": "do|notice|say|be", "who": "solo|one other|the group|the other side", "phase": "one of: {phases}", "op": "{ops}"}"""

PROMPT_MODIFY = """{person_lead}Someone getting into {activity} (they started out wanting to get better at {aspect}{aspect_note}) was shown this, and said they already do it:
  when: {when}
  try: {try}
  why: {why}
  who: {who}
What it's been like for them, in their words: \"\"\"{reflection_prior}\"\"\"
Other things in the same part of their polygon, which they have seen or will see (don't repeat them): {others}

You have done {activity} for years. Give them one thing that changes how they do this, not a new thing to do. Exactly one of:
- condition: attach a when to it ("do it, but only when ...");
- loosen: relax a rule they're over-applying ("you don't have to ... unless ...");
- pair: the partner to it, the other half of a thing two people do together.
Pick whichever their words call for. It is done inside {activity} as it's actually done, with no count and nothing to finish. Its reason says what happens, in the words people who do this use, and promises nothing about {aspect}."""

PROMPT_MODIFY_FORMAT = """

Output format: return only one JSON object and no other text.
{move_json}"""


PROMPT_MORE = """Someone getting into {activity} (they started out wanting to get better at {aspect}{aspect_note}) wants to look closer at one part of their polygon of values: {value}. {inside}{person_note}
They have already seen these things to try there: {others}

You have done {activity} for years. Give them one more thing to try in this part, in the same shape: the situation it applies in, the thing to try, and the reason people who've done this a long time give, in their words. It may be something in a corner of {activity} they aren't looking at (extend), less of one thing and more of another where they'd normally do the first (substitute), or a word people who do this use and what it means (name). It is done inside {activity} as it's actually done, with no count and nothing to finish; the reason says what happens and promises nothing about {aspect}. Don't repeat what they've seen."""

PROMPT_MORE_FORMAT = PROMPT_MODIFY_FORMAT


PROMPT_CHAT = """You are the facilitator in an ongoing conversation with someone who is getting into {activity}. They started out wanting to get better at {aspect}.{aspect_note} In their own words:
\"\"\"{answer}\"\"\"{person_note}

They have a polygon of values that {activity} offers; neighbours on it are the most similar values, and each value shows one thing to try inside {activity} (a situation, a thing to try, and the reason people who do this give). Their focus right now is {current}. They work in moments: a moment opens with three cards (the focus and its two neighbours), they go and do the activity, come back, write a reflection on each, and close the moment; only then does the polygon change.
VALUES, in polygon order, each with what its card shows:
{values_list}
Explored so far: {explored}. Marked as resonating: {starred}. On the far side of the polygon from their focus: {far}.
{checks_summary}
{moments_summary}
Changes already queued for the end of this moment: {queued}. Changes they denied this moment (don't propose again): {denied}.

CONVERSATION SO FAR:
{transcript}

Write the next reply. Rules:
- You facilitate; you don't coach and you don't counsel. Stay inside {activity}: offer something to try in it that fits what they said, or ask one question that sends them back to the activity with something to notice.
- Two to five sentences, plain and direct. Don't narrate their feelings back to them and don't thank them for sharing.
- Wanting to improve at {aspect} is legitimate; never say otherwise. But if they make enjoyment conditional on improving ("I'll have fun once I'm good"), question that gently with one concrete counterexample from {activity}, not a lecture.
- If they describe something they do or notice in {activity} that isn't on the polygon, put it into the shape of a thing to try (a situation, the thing, the reason people who do this give) and say you'll queue it for the end of the moment. If they say a value resonates, or give a better word for one, or say where they want to focus, do the same. Say "queued", not "added" or "changed": nothing changes until they close the moment, and they can keep or deny each queued change.
- {far_side}
- No stock phrases about journeys, mindset, or trusting the process."""

PROMPT_CHAT_FORMAT = """

Output format: write the reply as plain text. Then, only if one of these happened: they said a value resonates with them, they described something in {activity} that isn't on the polygon, they gave their own word for a value, or they said where they want to focus now; end with this block (my code reads it and queues each item; leave the block out otherwise):
<polygon_update>
{"star": [{"value": "a value name", "reason": "one short clause quoting or paraphrasing what they said"}],
 "add": [{"when": "the situation, one clause", "try": "the thing to try, one or two sentences", "why": "the reason people who do this give, one or two sentences; what happens, not what they'll get", "kind": "do|notice|say|be", "who": "solo|one other|the group|the other side", "op": "extend|substitute", "reason": "one short clause"}],
 "rename": [{"value": "existing value name", "word": "their own word for it", "reason": "one short clause"}],
 "focus": {"value": "a value name", "reason": "one short clause"}}
</polygon_update>
Use value names exactly as given above, and leave out any key you don't need."""


PROMPT_CLOSE = """Someone getting into {activity} (they started out wanting to get better at {aspect}{aspect_note}) is closing a moment. A moment is a stretch of real time in which they had three cards from their polygon of values, each showing one thing to try inside {activity}, and came back to reflect.{person_note} Here is what was on the cards and what they wrote.

{cards_text}
THE WHOLE POLYGON, in order (neighbours are alike), each value with the thing to try on its card:
{values_list}
Marked as resonating so far: {starred}. Explored so far: {explored}.
{focus_rule}
Changes they kept from chat, which will be applied now whatever you say: {kept}.{advanced_note}

Decide, from the reflections:
1. "next_focus": {next_focus_instruction}
2. "star": values (on the polygon) that their reflections show resonated: something they noticed, liked, or wanted more of. Only from what they wrote; an empty list is fine.
3. "add": at most {slots_left} new thing(s) to try that their reflections point at and the polygon lacks, each in the shape of a card (when / try / why, with kind, who, op extend or substitute) plus a name, an inside sentence and a find sentence for the value it would be, in case it becomes one. My code decides whether each joins an existing value or becomes a new one. Prefer no change: the polygon should stay the same unless a reflection clearly calls for something new.
4. "reframe": null, unless what they wrote shows that the thing they're working on has shifted away from {aspect} for now; then {"to": "2-4 words naming what they'd work on for now", "reason": "one short clause quoting them"}. It is a suggestion they can keep or deny, in the register of "for now": never a correction, and {aspect} stays on the polygon whatever they decide.
5. "changed": {changed_instruction}
6. "note": two to four sentences to them, in the second person, about what their reflections show, grounded in {activity}. No praise, no therapy, no stock phrases.{hidden_rule}
7. "level": how far along they seem now, as a short guess, only if their reflections show it has moved; otherwise null."""

PROMPT_CLOSE_FORMAT = """

Output format: return only JSON, no other text.
{"next_focus": "a value name, or null", "star": ["value names"], "add": [{"when": "...", "try": "...", "why": "...", "kind": "do|notice|say|be", "who": "solo|one other|the group|the other side", "op": "extend|substitute", "name": "2-4 words", "inside": "one sentence", "find": "one sentence"}], "reframe": null, "changed": "...", "note": "...", "level": null}"""


PROMPT_REORDER = """Here are {n_values} values of {activity}, each with one sentence on what you attend to when it's in play and the thing to try currently on its card. Arrange them around a polygon so that each value sits next to the two values most similar to it in what they ask of the person; the last is next to the first.

VALUES:
{values_list}"""

PROMPT_REORDER_FORMAT = """

Output format: return only this, and no other text.
<polygon>
{"order": [every value name from the list, exactly once, in polygon order]}
</polygon>"""

# The card wording for a queued reframe (spec v4 §6). The code renders it; the model supplies `to` and `reason`.
REFRAME_TEXT = "Want to make {to} the thing you're working on for now? {aspect} stays on the polygon."
REFRAME_TEXT_HIDDEN = "Want to make {to} the thing you're working on for now? {aspect} is still there for later."   # v5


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
        return None  # the claude command has no embeddings endpoint; the model groups and orders instead


class LocalBackend:
    """Any OpenAI-compatible local server.
    Ollama: http://localhost:11434/v1   LM Studio: http://localhost:1234/v1
    Embeddings (for clustering and the polygon order) use the same server; with Ollama: `ollama pull nomic-embed-text`.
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
            print(f"  [warn] embeddings unavailable ({e.__class__.__name__}); using the model's grouping and order", file=sys.stderr)
            return None


class MockBackend:
    """Templated replies so you can test the flow and the drawing without a model. Replies are keyed by
    step name; each is a callable that builds its reply from the prompt (the two words the person typed
    are read back out of it), so the mock knows no activity. embed() is a bag of words (IDF-weighted) so
    the clustering and ordering code runs."""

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
    """A name from `names`, matched exactly (ignoring case) or fuzzily. For cluster names and the model's
    references to them; never for move ids (m01 and m10 would match), use move_by_id for those."""
    lookup = {n.lower().strip(): n for n in names}
    key = str(s or "").lower().strip()
    if not key:
        return None
    if key in lookup:
        return lookup[key]
    close = difflib.get_close_matches(key, list(lookup), n=1, cutoff=0.6)
    return lookup[close[0]] if close else None


def same_name(a: str, b: str) -> bool:
    """Exact match, ignoring case and spacing: for duplicate checks, where fuzziness would drop real items."""
    return re.sub(r"\s+", " ", str(a or "").strip().lower()) == re.sub(r"\s+", " ", str(b or "").strip().lower())


def has_name(name: str, names: list[str]) -> bool:
    return any(same_name(name, n) for n in names)


def repair_order(order, names: list[str]) -> list[str]:
    """Keep the model's ordering but guarantee every name appears exactly once."""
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


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", (text or "").lower()) if len(w) > 2 and w not in STOP_WORDS]


# ---- moves ----------------------------------------------------------------------------
# Catch-all words (v2's ban, kept for `when` and `try` and for cluster names). A text is vague when
# every content word in it is one of these.
VAGUE_WORDS = {"joy", "fun", "enjoyment", "enjoying", "passion", "happiness", "pleasure", "love", "game",
               "journey", "growth", "mindset", "play", "playfulness", "spirit", "pure", "process", "experience",
               "wellbeing", "positivity", "moment", "enjoy", "have", "having"}
STOP_WORDS = {"and", "the", "of", "a", "an", "in", "for", "to", "with", "it", "its", "just", "being", "your", "own",
              "you", "when", "that", "this", "they", "them", "their", "are", "is", "was", "not", "but", "or"}


def is_vague(text: str) -> bool:
    words = [w for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in STOP_WORDS]
    return bool(words) and all(w in VAGUE_WORDS for w in words)


def display_name(c: dict) -> str:
    """The person's own word for a cluster, once they've given one; otherwise the model's name."""
    return (c.get("user_name") or c["name"]).strip()


# The tag words the page must never show as labels (spec v4 §8). TAG_WORDS is the test; TAG_LABEL is what
# plain() strips: the word used as a label at the start of a text ("Kind: notice", "[condition]", "(loosen)",
# "constraint: ..."), never the same word used as a verb mid-sentence ("Notice where ...").
_TAGS = r"(?:extend|condition|loosen|substitute|pair|reframe|defer|notice|stance|invitation|inversion|constraint|attention)"
TAG_WORDS = re.compile(r"\b(?:extend|condition|loosen|substitute|pair|reframe|defer|stance|invitation|inversion|constraint|attention)\b"
                       r"|\b(?:kind|op|who|phase|targets|rank|state)\s*[:=]", re.I)
TAG_LABEL = re.compile(
    r"^\s*(?:"
    r"(?:\*\*)?(?:kind|op|who|phase|shape|type)(?:\*\*)?\s*[:=]\s*(?:\*\*)?" + _TAGS + r"(?:\*\*)?\s*(?:[:\-–—]\s*)?"  # Kind: notice —
    r"|(?:\*\*)?" + _TAGS + r"(?:\*\*)?\s*[:\-–—]\s*"                                                                  # constraint: / **Attention** —
    r"|\[\s*" + _TAGS + r"\s*\]\s*(?:[:\-–—]\s*)?"                                                                      # [condition]
    r"|\(\s*" + _TAGS + r"\s*\)\s*(?:[:\-–—]\s*)?"                                                                      # (loosen)
    r")",
    re.I,
)


def has_label(text: str) -> bool:
    """Does the text start with a tag word used as a label? (The eval counts these on raw replies.)"""
    return bool(TAG_LABEL.match(text or ""))


def plain(text: str) -> str:
    """Strip a tag word used as a label at the start of a when / try / why ("condition: ...", "[loosen] ...",
    "Kind: notice — ..."). A sentence that uses "notice" or "pair" as a verb is left alone."""
    s = (text or "").strip()
    s = TAG_LABEL.sub("", s, count=1).strip()
    s = TAG_LABEL.sub("", s, count=1).strip()  # "[condition] Kind: notice — ..." carries two
    return s[:1].upper() + s[1:] if s else s


# The two tripwires of the move rule (spec v4 §2.1). Cheap regexes; they name no activity.
_NUMBER = (r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|fifty|hundred|"
           r"a hundred|a few|several|a couple of|a dozen)")
DRILL_COUNT = re.compile(rf"\b{_NUMBER}\s+(?:more\s+)?(?:times|reps?|repetitions?|sets?|rounds?|minutes?\s+of|seconds?\s+of)\b", re.I)
DRILL_VERB = re.compile(r"(?:^|[.;:,!?]\s*|\b(?:to|and|then|or|just|go|keep|try|start|spend (?:\w+ ){0,2}?time|"
                        r"you (?:should|could|can|might|must|need to|have to|ought to))\s+)"
                        r"(?:practi[cs](?:e|ing)|drill(?:ing)?|exercis(?:e|ing)|rehears(?:e|ing))\b", re.I)


def is_drill(text: str) -> bool:
    """A count followed by times / reps / sets / minutes of, or practise / drill / exercise as the verb:
    something done apart from the activity, with a completion condition."""
    t = (text or "").strip()
    return bool(DRILL_COUNT.search(t) or DRILL_VERB.search(t))


PROMISE = re.compile(r"\b(?:will|'ll|would|is going to|are going to) (?:\w+ ){0,2}?(?:make you|improve)\b"
                     r"|\bimprove your\b|\bget better at\b|\bmakes? you (?:a )?better\b", re.I)


def is_promise(text: str, aspect: str = "") -> bool:
    """A why that promises what the person will get ("will make you", "will improve", "improve your",
    "get better at", "help you ... {aspect}") rather than saying what happens in the activity."""
    t = (text or "").replace("\u2019", "'").strip()   # a typographic apostrophe in "you'll" still counts
    if PROMISE.search(t):
        return True
    if aspect and aspect.strip():
        a = re.escape(aspect.strip())
        if re.search(rf"\bhelps? you\b(?:\W+\w+){{0,6}}?\W+{a}\b", t, re.I):
            return True
    return False


def norm_tag(value, allowed: tuple[str, ...]) -> str | None:
    """A tag from the allowed set: exact (case/space-insensitive) first, then fuzzy; None if nothing fits."""
    key = re.sub(r"\s+", " ", str(value or "").strip().lower())
    if not key:
        return None
    for a in allowed:
        if key == a:
            return a
    return match_name(key, list(allowed))


def next_move_id(moves: list[dict]) -> str:
    """m01, m02, ... after the highest id in use (not the count: a vertex may be retired later)."""
    nums = [int(m.group(1)) for mv in moves for m in [re.fullmatch(r"m(\d+)", str(mv.get("id", "")))] if m]
    return f"m{(max(nums) + 1) if nums else 1:02d}"


def _clean_move(raw, fallback_id: str, phases: list[str] | None = None) -> dict | None:
    """One move from the model, normalised: text stripped of tag labels, tags lower-cased and matched to
    their sets where they fit (left as given otherwise, so move_item_problems() and op_problems() can name
    them in the re-ask), `to` only on a substitute about the aspect."""
    if not isinstance(raw, dict):
        return None
    when, try_, why = (plain(str(raw.get(k) or "")) for k in ("when", "try", "why"))
    if not (when or try_ or why):
        return None
    mid = str(raw.get("id") or "").strip() or fallback_id
    op = norm_tag(raw.get("op"), OPS) or str(raw.get("op") or "").strip().lower()
    kind = norm_tag(raw.get("kind"), KINDS) or str(raw.get("kind") or "").strip().lower()
    who = norm_tag(raw.get("who"), WHO) or str(raw.get("who") or "").strip().lower()
    phase = str(raw.get("phase") or "").strip()
    if phases and phase:
        phase = match_name(phase, phases) or phase
    targets = str(raw.get("targets") or "").strip() or None
    if targets and same_name(targets, ASPECT_ID):
        targets = ASPECT_ID
    elif targets and PERSON_ID.fullmatch(targets.lower()):
        targets = targets.lower()
    after = str(raw.get("after") or "").strip() or None
    to = str(raw.get("to") or "").strip() or None
    if not (op == "substitute" and targets == ASPECT_ID):
        to = None
    out = {"id": mid, "when": when, "try": try_, "why": why, "kind": kind, "who": who, "phase": phase,
           "op": op, "targets": targets, "after": after, "to": to, "rank": None, "state": "unchecked"}
    title = plain(str(raw.get("title") or "")).strip().rstrip(".")
    if title:
        out["title"] = title
    term = re.sub(r"\s+", " ", str(raw.get("term") or "")).strip().strip("'\"")
    if term and term.lower() not in ("none", "n/a", "null"):
        out["term"] = term                                     # v5: what people in the activity call it                                   # v5: the action's short name (the card's heading)
    value = re.sub(r"\s+", " ", str(raw.get("value") or "")).strip()
    if value:
        out["value"] = value                                   # v5: which value it was written under (PROMPT MOVES VALUES)
        out["toward_goal"] = bool(raw.get("toward_goal"))      # v5: that value is mostly a route to their goal
        out["for_them"] = norm_tag(raw.get("for_them"), FOR_THEM) or ("goal" if out["toward_goal"] else "other")
    fw = norm_tag(raw.get("for_whom"), FOR_WHOM)
    if fw:
        out["for_whom"] = fw
    return out


def _clean_moves(data) -> tuple[list[str], list[dict], list[str]]:
    """PROMPT MOVES' reply -> (phases, moves, first). Ids are deduplicated; missing ones are assigned."""
    if isinstance(data, list):  # a bare list of moves
        data = {"moves": data}
    if not isinstance(data, dict):
        return [], [], []
    if isinstance(data.get("values"), list) and not data.get("moves"):   # v5: values, each holding its specifics
        flat = []
        for v in data["values"]:
            if not isinstance(v, dict):
                continue
            name = re.sub(r"\s+", " ", str(v.get("name") or "")).strip()
            for_them = norm_tag(v.get("for_them"), FOR_THEM) or ""
            toward = str(v.get("toward_goal")).strip().lower() in ("true", "yes", "1") or for_them == "goal"
            for raw in v.get("moves") or []:
                if isinstance(raw, dict):
                    flat.append({**raw, "value": name or raw.get("value"), "toward_goal": toward,
                                 "for_them": "goal" if toward else (for_them or "other")})
        data = {**data, "moves": flat}
    phases = [str(p).strip() for p in (data.get("phases") or []) if str(p).strip()]
    # pass 1: the model's own ids, canonicalised (M3, m3, 03 -> m03); duplicates and unusable ids get fresh ones in
    # pass 2, after every explicit id is known, so a fallback never collides with a later explicit id
    moves, remap, seen, fresh = [], {}, set(), []
    for i, raw in enumerate(data.get("moves") or [], 1):
        mv = _clean_move(raw, f"m{i:02d}", phases)
        if not mv:
            continue
        given = str((raw.get("id") if isinstance(raw, dict) else "") or "").strip()
        mm = re.fullmatch(r"(?i)m?0*(\d+)", given) if given else None
        canon = f"m{int(mm.group(1)):02d}" if mm and int(mm.group(1)) >= 1 else None
        if canon and canon not in seen:
            mv["id"] = canon
            seen.add(canon)
            remap[given] = canon
        else:
            mv["id"] = None
            fresh.append((mv, given))
        moves.append(mv)
    for mv, given in fresh:
        mv["id"] = next_move_id([m for m in moves if m["id"]])
        if given and given not in remap:
            remap[given] = mv["id"]
    first = [remap.get(f, f) for f in (str(f).strip() for f in (data.get("first") or [])) if f]
    for mv in moves:
        if mv.get("after"):
            mv["after"] = remap.get(mv["after"], mv["after"])
        if mv.get("targets") and mv["targets"] != ASPECT_ID:
            mv["targets"] = remap.get(mv["targets"], mv["targets"])
    return phases, moves, first


def move_item_problems(mv: dict, aspect: str = "", phases: list[str] | None = None) -> list[str]:
    """What's wrong with one move, in words the retry note can quote. Pure: the eval imports it."""
    out = []
    mid = mv.get("id", "?")
    for k in ("when", "try", "why"):
        if not str(mv.get(k) or "").strip():
            out.append(f'{mid} has no "{k}"')
    if mv.get("kind") not in KINDS:
        out.append(f'{mid}: "kind" must be one of {", ".join(KINDS)}')
    if mv.get("who") not in WHO:
        out.append(f'{mid}: "who" must be one of {", ".join(WHO)}')
    if phases and mv.get("phase", "") not in phases:
        out.append(f'{mid}: "phase" must be one of the phases listed')
    if is_drill(mv.get("try", "")):
        out.append(f'{mid} ("{short(mv.get("try", ""), 80)}") is a drill done apart from the activity (a count, or "practise")')
    if is_promise(mv.get("why", ""), aspect):
        out.append(f'{mid}\'s "why" ("{short(mv.get("why", ""), 80)}") promises what they\'ll get instead of saying what happens')
    if is_vague(mv.get("when", "")) or is_vague(mv.get("try", "")):
        out.append(f'{mid} ("{short(mv.get("when") or mv.get("try") or "", 80)}") is a catch-all that would read the same for any activity')
    return out


def op_problems(mv: dict, moves: list[dict], allowed_ops: tuple[str, ...] = MOVES_OPS, known: list[dict] = ()) -> list[str]:
    """The targets rule (spec v4 §4): condition / loosen / pair must target a move the person said they do
    (state done) or the reserved id `aspect`; a substitute may target `aspect`; nothing else carries targets.
    Which ops a producer may use is `allowed_ops`. Pure: the eval imports it."""
    out = []
    mid, op, targets = mv.get("id", "?"), mv.get("op"), mv.get("targets")
    if op not in allowed_ops:
        out.append(f'{mid}: "op" must be one of {", ".join(allowed_ops)}')
        return out
    if op in TARGET_OPS:
        if not targets:
            out.append(f'{mid} is a {op} and needs "targets": the move it modifies, or "aspect"')
        elif targets != ASPECT_ID:
            target = next((m for m in list(moves) + list(known) if m.get("id") == targets), None)
            if not target:
                out.append(f'{mid} targets {targets}, which isn\'t a move I know ("targets" holds the id of a move in the '
                           f'list, or the word aspect; leave it out otherwise)')
            elif target.get("state") != "done":
                out.append(f'{mid} targets {targets}, which they haven\'t said they do (only "aspect" or a p-id may be a target here)')
    elif targets and not (op == "substitute" and targets == ASPECT_ID):
        out.append(f'{mid} has "op": "{op}" and shouldn\'t carry targets')
    return out


def _after_cycles(moves: list[dict]) -> bool:
    nxt = {m["id"]: m.get("after") for m in moves}
    for start in nxt:
        seen, cur = set(), start
        while cur:
            if cur in seen:
                return True
            seen.add(cur)
            cur = nxt.get(cur)
    return False


def move_key(mv: dict) -> str:
    """Two moves with the same `try` (ignoring case, spacing and end punctuation) are the same move. A small
    model asked for 20-30 moves may fill the list by repeating one; the rule lives here, not in the prompt."""
    return re.sub(r"\s+", " ", str(mv.get("try") or "").strip().lower()).rstrip(" .!?")


def repeated_moves(moves: list[dict]) -> dict[str, str]:
    """{id of a move that repeats an earlier one: the id it repeats}, in list order."""
    seen: dict[str, str] = {}
    out: dict[str, str] = {}
    for mv in moves:
        key = move_key(mv)
        if not key:
            continue
        if key in seen:
            out[mv["id"]] = seen[key]
        else:
            seen[key] = mv["id"]
    return out


def move_problems(moves: list[dict], first: list[str], phases: list[str], aspect: str,
                  allowed_ops: tuple[str, ...] = MOVES_OPS, known: list[dict] = (), per_value: bool = False,
                  expect_idle: bool = False) -> list[str]:
    """Everything wrong with PROMPT MOVES' list, for the one re-ask (spec v4 §2.1; v5: values_problems too)."""
    out = []
    n = len(moves)
    lo, hi = VALUE_MOVES_RANGE if per_value else MOVES_RANGE
    if not lo <= n <= hi:
        out.append(f"{n} moves (I want {lo}-{hi})")
    if per_value:
        out += values_problems(moves, aspect, expect_idle=expect_idle)
        out += first_problems(moves, first, aspect)
    if not 3 <= len(phases) <= 6:
        out.append(f"{len(phases)} phases (I want 3-6)")
    ids = [m["id"] for m in moves]
    for mv in moves:
        out += move_item_problems(mv, aspect, phases)
        out += op_problems(mv, moves, allowed_ops, known)
    for mid, other in repeated_moves(moves).items():
        mv = next((m for m in moves if m["id"] == mid), {})
        out.append(f'{mid} repeats {other} word for word ("{short(mv.get("try", ""), 60)}"); every move is a different thing to try')
    known_ids = {k["id"] for k in known}
    about = sum(1 for m in moves if m.get("targets") == ASPECT_ID or m.get("targets") in known_ids)
    if not ASPECT_TARGETS[0] <= about <= ASPECT_TARGETS[1]:
        out.append(f'{about} moves about something they already do, with "targets" (I want {ASPECT_TARGETS[0]}-{ASPECT_TARGETS[1]})')
    if len(first) != 3 or len(set(first)) != 3 or any(f not in ids for f in first):
        out.append('"first" must name exactly three different ids from the list')
    for mv in moves:
        a = mv.get("after")
        if a and (a not in ids or a == mv["id"]):
            out.append(f'{mv["id"]} comes "after" {a}, which isn\'t another move in the list')
    if _after_cycles(moves):
        out.append('"after" goes in a circle')
    return out


def value_groups(moves: list[dict]) -> list[tuple[str, list[str]]]:
    """[(value name, [move ids])] in the order the values first appear; moves without a value are left out."""
    out: dict[str, list[str]] = {}
    for mv in moves:
        if mv.get("value"):
            out.setdefault(mv["value"], []).append(mv["id"])
    return list(out.items())


def values_problems(moves: list[dict], aspect: str, expect_idle: bool = False) -> list[str]:
    """v5 (PROMPT MOVES VALUES): 8-12 values, each with 3-4 specific things to try, each with a short name, each
    "when" a moment rather than a category. (expect_idle is kept for the call sites; the first three's rules are
    first_problems.)"""
    out = []
    groups = value_groups(moves)
    for name, ids in groups:
        if len(ids) < VALUE_MOVES[0]:
            out.append(f'the value "{name}" has {len(ids)} things to try (I want {VALUE_MOVES[0]}-{VALUE_MOVES[1]})')
        if is_vague(name):
            out.append(f'"{name}" is a catch-all, not a value of the activity')
    loose = [m["id"] for m in moves if not m.get("value")]
    if loose:
        out.append(f"{', '.join(loose[:5])} sit outside any value")
    vague_when = [m["id"] for m in moves if len(str(m.get("when") or "").split()) < WHEN_MIN_WORDS]
    if vague_when:
        out.append(f'{", ".join(vague_when[:6])}: "when" names a category, not a moment; say where they are, where the '
                   f'others are and what just happened')
    untitled = [m["id"] for m in moves if not m.get("title")]
    if untitled:
        out.append(f'{", ".join(untitled[:5])} {"has" if len(untitled) == 1 else "have"} no "title" (the short name of the action)')
    return out


def partners_involved(moves: list[dict]) -> bool:
    """Is the activity, as this person does it, done with partners or a group on their side? At least a third of its things involve
    one other or the group (an opponent, "the other side", doesn't count; nor does a solo activity's occasional company)."""
    counted = [m for m in moves if m.get("who")]
    return bool(counted) and sum(1 for m in counted if m["who"] in ("one other", "the group")) * 3 >= len(counted)


def first_problems(moves: list[dict], first: list[str], aspect: str) -> list[str]:
    """v5: what the first three must be, in code (the friend's criteria, 10/24-26): mostly things to do, none from a
    value that is their goal or a part they already take part in, and, where others are involved, at least one done
    for someone else. Named for the re-ask; repair_first() applies what it can on the keep-anyway path."""
    out = []
    picked = [m for m in moves if m["id"] in first]
    if len(picked) < 3:
        return out
    bad = [m["id"] for m in picked if m.get("for_them") in ("goal", "already")]
    if bad:
        out.append(f'"first" has {", ".join(bad)}, from a value that is their goal or a part they already take part in; '
                   f'the first three come from the moment where they have nothing to do')
    if sum(1 for m in picked if m.get("kind") == "do") < 2:
        out.append('"first" should be mostly things to do (kind do), not things to notice: a beginner needs something concrete to do')
    if partners_involved(moves) and not any(m.get("for_whom") == "other" for m in picked):
        out.append('none of "first" is done for someone else ("for_whom": "other"); they do this with others, so at least one of the three must be')
    return out


def repair_first(moves: list[dict], first: list[str]) -> list[str]:
    """Keep the model's order; drop first-picks from a goal or already-covered value; fill from gap values' things to
    do (then anything from a gap value), in list order."""
    ok = [f for f in first if (next((m for m in moves if m["id"] == f), {}) or {}).get("for_them") not in ("goal", "already")]
    pool = [m["id"] for m in moves if m.get("for_them") == "gap" and m.get("kind") == "do"] + \
           [m["id"] for m in moves if m.get("for_them") == "gap"] + \
           [m["id"] for m in moves if m.get("for_them") not in ("goal", "already")]
    for mid in pool:
        if len(ok) >= 3:
            break
        if mid not in ok:
            ok.append(mid)
    return ok[:3]


def assign_ranks(moves: list[dict], first: list[str]) -> None:
    """rank: the model's say-this-first order. The three `first` ids are 0-2; the rest follow list order."""
    for i, mv in enumerate(moves):
        mv["rank"] = first.index(mv["id"]) if mv["id"] in first else 3 + i


def order_cluster_moves(moves: list[dict]) -> list[str]:
    """Within a cluster: by rank, then so that a move comes after its `after` (when both are in the cluster)."""
    ordered = sorted(moves, key=lambda m: (m.get("rank") if m.get("rank") is not None else 999, m["id"]))
    ids = [m["id"] for m in ordered]
    after = {m["id"]: m.get("after") for m in ordered}
    for _ in range(len(ids)):
        moved = False
        for mid in list(ids):
            a = after.get(mid)
            if a in ids and ids.index(a) > ids.index(mid):
                ids.remove(mid)
                ids.insert(ids.index(a) + 1, mid)
                moved = True
        if not moved:
            break
    return ids


def move_by_id(j: dict, mid: str | None) -> dict | None:
    return next((m for m in j["moves"] if m["id"] == mid), None) if mid else None


def cluster_by_name(j: dict, name: str | None) -> dict | None:
    if not name:
        return None
    return next((c for c in j["clusters"] if c["name"] == name), None) or next(
        (c for c in j["clusters"] if same_name(c["name"], name) or same_name(c.get("user_name") or "", name)), None)


def cluster_of_move(j: dict, mid: str) -> dict | None:
    return next((c for c in j["clusters"] if mid in c["moves"]), None)


def next_move(j: dict, c: dict, exclude=()) -> dict | None:
    """The cluster's next door: the highest-ranked move that is unchecked and not excluded, preferring one
    whose `after` is already behind it. None when the cluster is exhausted."""
    cands = [move_by_id(j, mid) for mid in c["moves"] if mid not in exclude]
    cands = [m for m in cands if m and m.get("state") == "unchecked"]
    if not cands:
        return None
    for m in cands:
        a = move_by_id(j, m.get("after"))
        if not a or a.get("state") != "unchecked" or a["id"] in exclude:
            return m
    return cands[0]


def card_move(j: dict, name: str) -> dict | None:
    """The move a cluster's card shows: the open moment's snapshot for its three cards, else the cluster's
    pointer. The pointer moves only by rule (a done check swaps the modifying move in; two misses advance)."""
    m = current_moment(j)
    if m and name in m.get("card_moves", {}):
        mv = move_by_id(j, m["card_moves"][name])
        if mv:
            return mv
    c = cluster_by_name(j, name)
    return move_by_id(j, c.get("current")) if c else None


def done_clusters(j: dict) -> set[str]:
    """Clusters holding a move the person said they already do (✓ on the vertex and in the menu bar)."""
    return {c["name"] for c in j["clusters"] if any((move_by_id(j, mid) or {}).get("state") == "done" for mid in c["moves"])}


def hops_from(order: list[str], current: str) -> dict[str, int]:
    """Steps around the polygon from the current vertex, for every cluster."""
    n = len(order)
    i0 = order.index(current)
    return {name: min((k - i0) % n, (i0 - k) % n) for k, name in enumerate(order)}


def neighbours(order: list[str], current: str) -> tuple[str, str]:
    """(counter-clockwise neighbour, clockwise neighbour): the two vertices beside the current one."""
    n = len(order)
    i0 = order.index(current)
    return order[(i0 - 1) % n], order[(i0 + 1) % n]


# ---- embeddings, clustering, ordering (spec v4 §2.2) ------------------------------------------
EMBED_PREFIX = "clustering: "  # nomic-embed-text needs a task prefix and Ollama doesn't add one


def move_text(activity: str, mv: dict) -> str:
    """What gets embedded for a move: the situation and the thing to try, in the activity."""
    return f"{EMBED_PREFIX}In {activity}: {mv.get('when', '').rstrip('.')}. {mv.get('try', '')}".strip()


def aspect_text(activity: str, text: str) -> str:
    """The same prefix for a query (the aspect, a reframe's `to`), so it lives in the moves' space."""
    return f"{EMBED_PREFIX}In {activity}: {text}"


def bow_embed(texts: list[str]) -> list[list[float]]:
    """IDF-weighted bag-of-words vectors, unit length. Crude, but deterministic and dependency-free; the mock
    backend's embed(). The vocabulary and the weights come from the texts of ONE call, so vectors from two
    calls are not comparable: every comparison embeds everything it compares in a single call."""
    toks = [re.findall(r"[a-z]+", t.lower()) for t in texts]
    vocab = sorted({w for ws in toks for w in ws if len(w) > 2 and w not in STOP_WORDS})
    idx = {w: i for i, w in enumerate(vocab)}
    n = len(texts)
    X = np.zeros((n, max(1, len(vocab))))
    df = np.zeros(max(1, len(vocab)))
    for r, ws in enumerate(toks):
        for w in ws:
            if w in idx:
                X[r, idx[w]] += 1
        for w in set(ws):
            if w in idx:
                df[idx[w]] += 1
    X = X * np.log(n / np.maximum(df, 1))
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X.tolist()


def center_unit(vectors, n_center: int | None = None):
    """Center on the mean of the first n_center rows (the moves; a query row doesn't shift the mean), so the
    shared activity component drops out, then unit-normalise. Returns the matrix."""
    X = np.asarray(vectors, dtype=float)
    k = n_center if n_center else len(X)
    X = X - X[:k].mean(axis=0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cluster_count(n: int) -> int:
    """k = clamp(round(n / 2.5), 8, 12), and never more clusters than moves."""
    lo, hi = CLUSTERS_RANGE
    return max(1, min(n, max(lo, min(hi, round(n / CLUSTER_DIVISOR)))))


def agglomerate(X, k: int) -> list[list[int]]:
    """Average-linkage agglomerative clustering on cosine similarity of the (centered, unit) rows, down to k
    groups. Deterministic: ties go to the earliest pair. n is at most 30, so the cubic loop is instant."""
    n = len(X)
    S = X @ X.T
    groups = [[i] for i in range(n)]
    while len(groups) > k:
        best, bi, bj = -math.inf, 0, 1
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                s = float(S[np.ix_(groups[a], groups[b])].mean())
                if s > best + 1e-12:
                    best, bi, bj = s, a, b
        groups[bi] = sorted(groups[bi] + groups[bj])
        del groups[bj]
    return [sorted(g) for g in groups]


def centroids(X, groups: list[list[int]]):
    """One unit vector per group: the mean of its members' vectors, re-normalised."""
    C = np.stack([X[g].mean(axis=0) for g in groups])
    return C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)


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


def score_order(order: list[str], names: list[str], S) -> float:
    idx = {n: i for i, n in enumerate(names)}
    return cycle_score([idx[n] for n in order], S)


def embed_all(backend, activity: str, moves: list[dict], extra_texts: list[str] = ()):
    """Embed every move plus any query texts in ONE call (the mock's bag of words is only comparable within a
    call), centered on the moves' mean. Returns (X_moves, X_extra) or None when the backend can't embed."""
    embed = getattr(backend, "embed", None)
    if not embed or not moves:
        return None
    texts = [move_text(activity, m) for m in moves] + [t if t.startswith(EMBED_PREFIX) else aspect_text(activity, t) for t in extra_texts]
    vecs = embed(texts)
    if not vecs or len(vecs) != len(texts):
        return None
    X = center_unit(vecs, n_center=len(moves))
    return X[:len(moves)], X[len(moves):]


def cluster_by_embeddings(moves: list[dict], backend, activity: str, aspect: str):
    """CLUSTER + ORDER on embeddings: groups of move indexes, the group nearest the aspect (the starting
    focus), the cycle over centroids, and its score. None when the backend can't embed."""
    emb = embed_all(backend, activity, moves, [aspect])
    if emb is None:
        return None
    X, Q = emb
    k = cluster_count(len(moves))
    groups = agglomerate(X, k)
    C = centroids(X, groups)
    focus = int(np.argmax(C @ Q[0]))
    S = C @ C.T
    cyc, score = best_cycle(S)
    return {"groups": groups, "focus": focus, "order": cyc, "score": score, "S": S}


def clustered_moves(j: dict) -> list[dict]:
    """The moves currently on the polygon, cluster by cluster."""
    return [mv for c in j["clusters"] for mid in c["moves"] for mv in [move_by_id(j, mid)] if mv]


def cluster_centroids(j: dict, backend, extra_texts: list[str] = ()):
    """(cluster names, centroid matrix, query matrix) from one embed() call over the polygon's moves, or None."""
    moves = clustered_moves(j)
    emb = embed_all(backend, j["activity"], moves, extra_texts)
    if emb is None:
        return None
    X, Q = emb
    pos = {m["id"]: i for i, m in enumerate(moves)}
    groups, names = [], []
    for c in j["clusters"]:
        idx = [pos[mid] for mid in c["moves"] if mid in pos]
        if idx:
            groups.append(idx)
            names.append(c["name"])
    return names, centroids(X, groups), Q


def nearest_cluster(j: dict, backend, text: str) -> tuple[str | None, float, str]:
    """The cluster nearest a phrase (the aspect, a reframe's `to`): by embeddings when the backend has them,
    else by name. Returns (name or None, cosine, how)."""
    res = cluster_centroids(j, backend, [text]) if text else None
    if res:
        names, C, Q = res
        sims = C @ Q[0]
        i = int(np.argmax(sims))
        return names[i], float(sims[i]), "embed"
    n = match_name(text, [c["name"] for c in j["clusters"]]) or match_name(
        text, [c.get("user_name") or "" for c in j["clusters"]])
    if n:
        c = cluster_by_name(j, n)
        return (c["name"] if c else None), 0.0, "name"
    return None, 0.0, "none"


def order_clusters(j: dict, backend):
    """The polygon order as a cycle over cluster centroids (v3's greedy + 2-opt), or None without embeddings."""
    res = cluster_centroids(j, backend)
    if not res:
        return None
    names, C, _ = res
    cyc, score = best_cycle(C @ C.T)
    return [names[i] for i in cyc], score


# =============================================================================
# THE PIPELINE: opening a journal
# =============================================================================
def extract(backend, answer: str) -> tuple[str | None, str | None]:
    data, _ = ask_json(backend, fill(EXTRACT_PROMPT, question=OPENING_QUESTION, answer=answer,
                                     example_solo=EXAMPLE_ACTIVITIES[0], example_group=EXAMPLE_ACTIVITIES[1]), "extract", 500)
    if not isinstance(data, dict):
        return None, None
    return data.get("activity") or None, data.get("aspect") or None


def run_prompt_1(backend, activity: str, aspect: str) -> tuple[str, str]:
    prompt = fill(PROMPT_1_EXAMPLE + PROMPT_1_FORMAT, activity=activity, aspect=aspect)
    raw = backend.complete(prompt, step="example", max_tokens=1000)
    return tidy_example(raw), prompt


def aspect_note(j: dict) -> str:
    """After a kept reframe the prompts say what the person came in with."""
    hist = j.get("aspect_history") or []
    if len(hist) > 1 and hist[0]["aspect"] != j["aspect"]:
        return f" (for now; they came in wanting to get better at {hist[0]['aspect']})"
    return ""


# ---- v5: the person read ---------------------------------------------------------------
def clean_questions(qs) -> list[str]:
    """At most MAX_PERSON_QUESTIONS, each a short question; a long one is dropped, not shortened (a long
    questionnaire is the barrier Travis named, 10/24)."""
    out = []
    for q in qs if isinstance(qs, list) else ([qs] if qs else []):
        q = re.sub(r"\s+", " ", str(q or "")).strip()
        if not q or len(q.split()) > PERSON_QUESTION_WORDS:
            continue
        q = q if q.endswith("?") else q.rstrip(".") + "?"
        if not has_name(q, out):
            out.append(q)
    return out[:MAX_PERSON_QUESTIONS]


def read_person(backend, answer: str, activity: str, aspect: str, qa: list[dict] | None = None) -> dict:
    """PROMPT PERSON: level, what they already do, setting, and (first read only, only if needed) one or two short
    questions. With qa (their answers), never asks again. A failed call gives an empty read, not an error: the
    journal still opens, as v4 would have."""
    pairs = "\n".join(f"Q: {x['q']}\nA: {x['a'] or '(skipped)'}" for x in (qa or []))
    prompt = fill(PROMPT_PERSON, activity=activity, aspect=aspect, answer=answer.strip(), question=OPENING_QUESTION,
                  qa=fill(PROMPT_PERSON_QA, pairs=pairs) if qa else "")
    try:
        data, raw = ask_json(backend, prompt, "person", 1500)
    except RuntimeError as e:
        data, raw = {}, f"[failed] {e}"
    data = data if isinstance(data, dict) else {}
    def phrases(key, seen=()):
        out = []
        for d in data.get(key) or []:
            d = re.sub(r"\s+", " ", str(d or "")).strip().rstrip(".")
            if d and not has_name(d, out) and not has_name(d, seen):
                out.append(d)
        return out
    does = phrases("does")
    defaults = phrases("defaults", does)      # what the activity forces on anyone doing it their way
    idle = [x if x.lower().startswith("when") else "when " + x for x in phrases("idle")]   # where they have nothing to do
    enough = True if qa else str(data.get("enough", True)).strip().lower() not in ("false", "no", "0")
    questions = [] if enough else clean_questions(data.get("questions"))
    return {"level": str(data.get("level") or "").strip(), "evidence": str(data.get("evidence") or "").strip(),
            "does": does, "defaults": defaults, "idle": idle, "context": str(data.get("context") or "").strip(),
            "questions": questions, "qa": list(qa or []), "prompt": prompt, "raw": raw}


def person_moves(person: dict) -> list[dict]:
    """Each thing they said they already do becomes a move with state done and id p1, p2, ...: never clustered,
    never on a card, but a valid target for condition / loosen / pair (v4's targets rule already allows a done move)."""
    things = list(person.get("does") or []) + [d for d in (person.get("defaults") or []) if not has_name(d, person.get("does") or [])]
    return [{"id": f"p{i}", "when": "", "try": d, "why": "", "kind": "do", "who": "", "phase": "", "op": "extend",
             "targets": None, "after": None, "to": None, "rank": None, "state": "done", "from": "person",
             "default": i > len(person.get("does") or [])}
            for i, d in enumerate(things, 1)]


def known_moves(j: dict) -> list[dict]:
    return [m for m in j.get("moves", []) if m.get("from") == "person"]


def polygon_moves(j: dict) -> list[dict]:
    return [m for m in j.get("moves", []) if m.get("from") != "person"]


def person_text(person: dict | None, known: list[dict]) -> str:
    """The person block in PROMPT MOVES."""
    person = person or {}
    lines = [f"- How far along they seem (a guess): {person.get('level') or 'unknown'}"
             + (f" (from: {person['evidence']})" if person.get("evidence") else "")]
    said = [m for m in known if not m.get("default")]
    forced = [m for m in known if m.get("default")]
    lines.append("- What they already do or know, by id: "
                 + ("; ".join(f"{m['id']}: {m['try']}" for m in said) if said else "only {aspect}"))
    if forced:
        lines.append("- What {activity} makes them do anyway, whether they think about it or not, by id: "
                     + "; ".join(f"{m['id']}: {m['try']}" for m in forced))
    if person.get("idle"):
        lines.append("- Where they most likely have nothing to do and just wait: " + "; ".join(person["idle"]))
    if person.get("context"):
        lines.append(f"- How, where and with whom: {person['context']}")
    for x in person.get("qa") or []:
        if x.get("a"):
            lines.append(f"- Asked \"{x['q']}\", they said: \"{x['a']}\"")
    return "\n".join(lines)


def person_note(j: dict, lead: bool = False) -> str:
    """One or two sentences for MODIFY / MORE / CHAT / CLOSE, so every later call knows who it's talking to."""
    p = j.get("person") or {}
    if not p.get("level") and not known_moves(j):
        return ""
    bits = []
    if p.get("level"):
        bits.append(f"they seem {p['level']}")
    done = [m["try"] for m in known_moves(j)] + [m["try"] for m in polygon_moves(j) if m.get("state") == "done"]
    if done:
        bits.append("they already do: " + "; ".join(done[:10]))
    if p.get("context"):
        bits.append(f"they do it {p['context']}" if not p["context"].lower().startswith(("with", "in", "at", "on")) else p["context"])
    text = "From what they've told you, " + "; ".join(bits) + "."
    return (text + "\n") if lead else (" " + text)


# Words that carry no value of their own, so a fallback name skips them ("Use", from "Use the ... ").
GENERIC_WORDS = {"use", "using", "used", "take", "taking", "keep", "keeping", "look", "looking", "make", "making",
                 "get", "getting", "let", "try", "trying", "say", "see", "put", "give", "then", "before", "after",
                 "instead", "more", "less", "once", "into", "out", "off", "from", "where", "what", "who", "how",
                 "than", "only", "rather", "without", "also", "even", "every", "each", "any", "some", "all", "same",
                 "other", "another", "again", "still", "don", "doesn", "isn", "aren", "can", "could", "would",
                 "should", "will", "about", "while", "until", "like", "much", "most", "very", "way", "thing", "things"}


def fallback_name(moves: list[dict], used: list[str]) -> str:
    """A cluster name from the most common content word of its try lines (the mock's rule, also the code's
    backstop when the model's name is missing, vague or a duplicate). Generic words are skipped first and
    used only when nothing else is left."""
    words = Counter(w for m in moves for w in content_words(m.get("try", "")) if w not in VAGUE_WORDS)
    ranked = [w for w, _ in words.most_common() if w not in GENERIC_WORDS] + [w for w, _ in words.most_common() if w in GENERIC_WORDS]
    for w in ranked:
        name = w.capitalize()
        if not has_name(name, used):
            return name
    k = 1
    while has_name(f"Group {k}", used):
        k += 1
    return f"Group {k}"


def repair_moves(moves: list[dict], first: list[str], phases: list[str], aspect: str,
                 known: list[dict] = ()) -> tuple[list[dict], list[str]]:
    """The keep-anyway path after the one re-ask: drop what the move rule forbids (drills, promises, empty
    fields), downgrade tags the code can't use, and make `first` and `after` point at real moves."""
    out = []
    for mv in moves:
        if not all(str(mv.get(k) or "").strip() for k in ("when", "try", "why")):
            continue
        if is_drill(mv["try"]) or is_promise(mv["why"], aspect) or is_vague(mv["when"]) or is_vague(mv["try"]):
            continue
        if mv.get("kind") not in KINDS:
            mv["kind"] = "do"
        if mv.get("who") not in WHO:
            mv["who"] = "solo"
        if phases and mv.get("phase") not in phases:
            mv["phase"] = match_name(mv.get("phase"), phases) or (phases[0] if phases else "")
        ok_targets = {ASPECT_ID} | {k["id"] for k in known}
        if mv.get("op") not in MOVES_OPS or (mv.get("op") in TARGET_OPS and mv.get("targets") not in ok_targets):
            mv["op"], mv["targets"], mv["to"] = "extend", None, None
        if mv.get("op") not in TARGET_OPS and not (mv.get("op") == "substitute" and mv.get("targets") == ASPECT_ID):
            mv["targets"] = None
        out.append(mv)
    repeats = repeated_moves(out)  # a move that repeats an earlier one goes; references to it move to the kept one
    out = [mv for mv in out if mv["id"] not in repeats]
    for mv in out:
        if mv.get("after") in repeats:
            mv["after"] = repeats[mv["after"]]
        if mv.get("targets") in repeats:
            mv["targets"] = repeats[mv["targets"]]
    first = [repeats.get(f, f) for f in first]
    ids = [m["id"] for m in out]
    for mv in out:
        if mv.get("after") not in ids or mv.get("after") == mv["id"]:
            mv["after"] = None
    if _after_cycles(out):
        for mv in out:
            mv["after"] = None
    first = [f for f in first if f in ids]
    first = list(dict.fromkeys(first))[:3]
    if any(m.get("for_them") for m in out):   # v5 (values): the first three come from a gap, not their goal or what they do
        first = repair_first(out, first)
    for mid in ids:
        if len(first) >= 3:
            break
        if mid not in first:
            first.append(mid)
    return out, first


def run_prompt_moves(backend, activity: str, aspect: str, answer: str, person: dict | None = None,
                     known: list[dict] = (), per_value: bool = False) -> tuple[list[str], list[dict], list[str], str, list[str]]:
    """PROMPT MOVES with its backstop: move_problems() names what's wrong and the model is asked once more;
    the list with fewer problems is kept and repaired. Returns (phases, moves, first, prompt, raw replies)."""
    known = list(known)
    expect_idle = bool(per_value and (person or {}).get("idle"))
    template = (PROMPT_MOVES_VALUES + PROMPT_MOVES_VALUES_FORMAT) if per_value else (PROMPT_MOVES + PROMPT_MOVES_FORMAT)
    prompt = fill(template, activity=activity, aspect=aspect, answer=answer,
                  person=fill(person_text(person, known), aspect=aspect, activity=activity),
                  known_ids=", ".join(k["id"] for k in known) or "none",
                  example_solo=EXAMPLE_ACTIVITIES[0].capitalize(), example_group=EXAMPLE_ACTIVITIES[1].capitalize())
    data, raw = ask_json(backend, prompt, "moves", 16000 if per_value else 8000)
    raws = [raw]
    phases, moves, first = _clean_moves(data)
    problems = move_problems(moves, first, phases, aspect, known=known, per_value=per_value, expect_idle=expect_idle)
    if problems:
        print(f"  [warn] moves: {'; '.join(problems[:8])}{'; ...' if len(problems) > 8 else ''}; asking again", file=sys.stderr)
        retry = prompt + fill(PROMPT_MOVES_RETRY_NOTE, problems="; ".join(problems[:15]))
        try:
            data2, raw2 = ask_json(backend, retry, "moves", 16000 if per_value else 8000)
        except RuntimeError as e:  # the re-ask never parsed: the first list is the one with fewer problems
            print("  [warn] moves: the re-ask never parsed; keeping the first list", file=sys.stderr)
            data2, raw2 = None, f"[re-ask failed] {e}"
        raws.append(raw2)
        phases2, moves2, first2 = _clean_moves(data2)
        problems2 = move_problems(moves2, first2, phases2, aspect, known=known, per_value=per_value, expect_idle=expect_idle)
        def residual(mvs, fst, phs):   # what each list becomes on the keep-anyway path: fewer problems, then more moves
            rep, fst2 = repair_moves(copy.deepcopy(mvs), list(fst), phs, aspect, known)
            return len(move_problems(rep, fst2, phs, aspect, known=known, per_value=per_value, expect_idle=expect_idle)), -len(rep)

        if len(moves2) >= 3 and residual(moves2, first2, phases2) < residual(moves, first, phases):
            phases, moves, first, problems = phases2, moves2, first2, problems2
        if problems:
            moves, first = repair_moves(moves, first, phases, aspect, known)
            print(f"  [warn] moves, keeping the list anyway: {'; '.join(move_problems(moves, first, phases, aspect, known=known, per_value=per_value, expect_idle=expect_idle)[:6]) or 'repaired'}",
                  file=sys.stderr)
    if len(moves) < 3:
        raise RuntimeError("PROMPT MOVES returned too few moves to make a polygon")
    assign_ranks(moves, first)
    return phases, moves, first, prompt, raws


def move_line(mv: dict) -> str:
    return f'- {mv["id"]}: when "{mv["when"]}" · try "{mv["try"]}" · why "{mv["why"]}"'


def groups_text(moves: list[dict], groups: list[list[str]], names: list[str | None] | None,
                aspect_group: int | None, aspect: str) -> str:
    """The clusters as numbered groups of moves, for PROMPT NAME and the mock."""
    by_id = {m["id"]: m for m in moves}
    parts = []
    for i, ids in enumerate(groups):
        name = names[i] if names and i < len(names) else None
        if name:
            head = f'GROUP {i + 1}: "{name}"'
        elif aspect_group is not None and i == aspect_group:
            head = f"GROUP {i + 1} (name this group; it is about {aspect})"
        else:
            head = f"GROUP {i + 1} (name this group)"
        parts.append(head)
        parts += [move_line(by_id[mid]) for mid in ids if mid in by_id]
    return "\n".join(parts)


def flat_moves_text(moves: list[dict]) -> str:
    return "\n".join(move_line(m) for m in moves)


def _repair_groups(groups: list[tuple[list[str], dict, int | None]], ids: list[str]) -> tuple[list[tuple[list[str], dict, int | None]], dict]:
    """The model's grouping, made to fit the rule in code (spec v4 §2.2: 8-12 vertices): every id placed once;
    empty groups dropped; too many groups merged (smallest into the previous one); too few split (the largest
    in half, its name staying with the first half). groups = [(move ids, the model's item, the model's 0-based
    position or None)]; the position rides along so the model's `order` and `current_vertex`, which count its
    own list, can be read against the repaired one. Returns (groups, {merged position: the position it joined})."""
    seen, out = set(), []
    for g, item, src in groups:
        clean = [i for i in dict.fromkeys(g) if i in ids and i not in seen]
        seen.update(clean)
        if clean:
            out.append((clean, item, src))
    missing = [i for i in ids if i not in seen]
    if missing:
        if out:
            out[-1] = (out[-1][0] + missing, out[-1][1], out[-1][2])
        else:
            out.append((missing, {}, None))
    merged_into: dict = {}
    while len(out) > MAX_CLUSTERS:
        k = min(range(len(out)), key=lambda i: (len(out[i][0]), i))
        j = k - 1 if k > 0 else 1
        if out[k][2] is not None:
            merged_into[out[k][2]] = out[j][2]
        out[j] = (out[j][0] + out[k][0], out[j][1], out[j][2])
        out.pop(k)
    target = min(CLUSTERS_RANGE[0], len(ids))
    while len(out) < target:
        big = max(range(len(out)), key=lambda i: (len(out[i][0]), -i))
        g, item, src = out[big]
        if len(g) < 2:
            break
        half = (len(g) + 1) // 2
        out[big:big + 1] = [(g[:half], item, src), (g[half:], {}, src)]   # the halves stay neighbours: alike by construction
    if len(out) < 3:
        raise RuntimeError("PROMPT NAME grouped the moves into fewer than three values")
    return out, merged_into


def run_prompt_name(backend, activity: str, aspect: str, example: str, moves: list[dict],
                    groups: list[list[str]] | None, names: list[str | None] | None = None,
                    aspect_group: int | None = None, with_message: bool = True) -> dict:
    """PROMPT NAME: Travis's PROMPT 3 text with the v4 format block. With `groups` (lists of move ids) the
    model names each group; without, it groups the flat list too (the backend couldn't embed). Groups that
    already have a name (in `names`) keep it. Returns {"values": [{name, inside, find, moves}], "order":
    [group indexes], "current_vertex": index or None, "message", "prompt", "raw"}."""
    if groups is not None:
        values_list = groups_text(moves, groups, names, aspect_group, aspect)
        fmt = PROMPT_NAME_FORMAT
        n_values, k = str(len(groups)), len(groups)
    else:
        values_list = flat_moves_text(moves)
        fmt = PROMPT_NAME_GROUP_FORMAT
        k = cluster_count(len(moves))
        n_values = f"{len(moves)} things to try, to be grouped into {k} values"
    prompt = fill(PROMPT_3_POLYGON + fmt + (PROMPT_NAME_MESSAGE_FORMAT if with_message else ""),
                  activity=activity, aspect=aspect, example=example, n_values=n_values, values_list=values_list, k=k)
    raw = strip_thinking(backend.complete(prompt, step="name", max_tokens=8000))
    poly = tag(raw, "polygon")
    try:
        layout = parse_json(poly) if poly else parse_json(raw)
        if not isinstance(layout, dict):
            layout = {}
    except (ValueError, json.JSONDecodeError):
        print("  [warn] name: couldn't parse the polygon block", file=sys.stderr)
        layout = {}
    message = tag(raw, "message") or ("" if poly else re.sub(r"\{.*\}", "", raw, flags=re.S).strip())   # never the JSON itself
    items = [v for v in (layout.get("values") or []) if isinstance(v, dict)]
    ids = [m["id"] for m in moves]
    by_id = {m["id"]: m for m in moves}

    if groups is None:
        triples, merged_into = _repair_groups([([str(x).strip() for x in (v.get("moves") or [])], v, pos)
                                               for pos, v in enumerate(items)], ids)
        groups = [g for g, _, _ in triples]
        items = [item for _, item, _ in triples]
        slot_of = {i: i for i in range(len(groups))}
        at: dict[int, list[int]] = {}   # the model's position -> the repaired group(s) that came from it
        for gi, (_, _, src) in enumerate(triples):
            if src is not None:
                at.setdefault(src, []).append(gi)

        def resolve(x) -> list[int]:
            """A number in the model's `order` / `current_vertex` (1 = its first value) -> repaired group indexes."""
            try:
                pos = int(x) - 1
            except (TypeError, ValueError):
                return []
            for _ in range(len(merged_into) + 1):   # a merged-away group resolves to the one that holds its moves
                if pos in at or pos not in merged_into:
                    break
                pos = merged_into[pos]
            return list(at.get(pos, []))
    else:
        slot_of = {}
        for pos, v in enumerate(items):
            try:
                g = int(v.get("group")) - 1
            except (TypeError, ValueError):
                g = pos
            if 0 <= g < len(groups) and g not in slot_of.values():
                slot_of[pos] = g

        def resolve(x) -> list[int]:
            try:
                return [int(x) - 1]
            except (TypeError, ValueError):
                return []

    values = []
    used = [n for n in (names or []) if n]
    for g in range(len(groups)):
        pos = next((p for p, gg in slot_of.items() if gg == g), None)
        v = items[pos] if pos is not None and pos < len(items) else {}
        name = str(v.get("name") or "").strip()
        keep = names[g] if names and g < len(names) and names[g] else None
        if keep:
            name = keep
        elif not name or is_vague(name) or has_name(name, used) or TAG_WORDS.search(name):
            name = fallback_name([by_id[i] for i in groups[g] if i in by_id], used)
        used.append(name)
        values.append({"name": name, "inside": str(v.get("inside") or "").strip(),
                       "find": str(v.get("find") or "").strip(), "moves": groups[g]})
    order = []
    for x in layout.get("order") or []:
        for i in resolve(x):
            if 0 <= i < len(groups) and i not in order:
                order.append(i)
    order += [i for i in range(len(groups)) if i not in order]
    cvs = [i for i in resolve(layout.get("current_vertex")) if 0 <= i < len(groups)]
    cv = cvs[0] if cvs else None
    return {"values": values, "order": order, "current_vertex": cv, "message": message, "prompt": prompt, "raw": raw}


def next_cluster_id(j: dict) -> str:
    nums = [int(m.group(1)) for c in j["clusters"] + j.get("retired", []) for m in [re.fullmatch(r"c(\d+)", c.get("id", ""))] if m]
    return f"c{(max(nums) + 1) if nums else 1:02d}"


def build_clusters(j: dict, values: list[dict]) -> None:
    """Turn PROMPT NAME's values (name, inside, find, move ids) into the journal's clusters, each with its
    moves in rank-then-after order and its pointer on the first unchecked move."""
    j["clusters"] = []
    for v in values:
        members = [move_by_id(j, mid) for mid in v["moves"]]
        members = [m for m in members if m]
        c = {"id": next_cluster_id(j), "name": v["name"], "inside": v.get("inside", ""), "find": v.get("find", ""),
             "moves": order_cluster_moves(members), "current": None, "later": False, "named": True}
        for m in members:
            m["cluster"] = c["id"]
        j["clusters"].append(c)
        nm = next_move(j, c)
        c["current"] = nm["id"] if nm else (c["moves"][0] if c["moves"] else None)


def name_aspect_cluster(j: dict, name: str) -> str:
    """The cluster nearest the aspect carries the person's own word for the aspect (spec v4 §2.3) unless the
    model already named it that way. Returns the (possibly new) name."""
    c = cluster_by_name(j, name)
    if not c:
        return name
    if match_name(j["aspect"], [c["name"]]):
        return c["name"]
    new = j["aspect"].strip()
    new = new[:1].upper() + new[1:]
    others = [x["name"] for x in j["clusters"] if x is not c]
    if has_name(new, others):
        return c["name"]
    rename_cluster(j, c["name"], new)
    return new


def listing_text(moves: list[dict]) -> str:
    """Every move with its value and tags, for PROMPT FIRST."""
    lines = []
    for name, ids in value_groups(moves):
        by = {m["id"]: m for m in moves}
        tag = next((by[i].get("for_them") for i in ids if by[i].get("for_them")), "other")
        lines.append(f"{name} ({'their goal' if tag == 'goal' else 'they already take part in this' if tag == 'already' else 'nothing to do here yet' if tag == 'gap' else 'other'}):")
        for i in ids:
            m = by[i]
            lines.append(f"  - {i}: {m.get('title') or short(m['try'], 60)}"
                         + (f" [{m['term']}]" if m.get("term") else "")
                         + f" | when {m['when']} | {m.get('kind', 'do')}, {'for someone else' if m.get('for_whom') == 'other' else 'for themselves'}")
    return "\n".join(lines)


def run_prompt_first(backend, j: dict, person: dict, known: list[dict]) -> tuple[list[str], str, list[str]]:
    """PROMPT FIRST: the first moment's three ids and the reason. One re-ask on first_problems(); the keep-anyway path
    is repair_first(). Returns (first, why, raw replies); falls back to the moves prompt's own `first` on failure."""
    moves = polygon_moves(j)
    prompt = fill(PROMPT_FIRST + PROMPT_FIRST_FORMAT, activity=j["activity"], aspect=j["aspect"], answer=j["answer"].strip(),
                  person=fill(person_text(person, known), aspect=j["aspect"], activity=j["activity"]),
                  listing=listing_text(moves))
    raws, picked, why = [], [], ""
    ids = {m["id"] for m in moves}
    for attempt in range(2):
        p = prompt if attempt == 0 else prompt + fill(PROMPT_MOVES_RETRY_NOTE, problems="; ".join(problems))
        try:
            data, raw = ask_json(backend, p, "first", 1500)
        except RuntimeError as e:
            raws.append(str(e)[:300])
            problems = ["no JSON came back"]
            continue
        raws.append(raw)
        data = data if isinstance(data, dict) else {}
        picked = [str(x).strip() for x in (data.get("first") or []) if str(x).strip() in ids]
        picked = list(dict.fromkeys(picked))[:3]
        why = re.sub(r"\s+", " ", str(data.get("why") or "")).strip()
        problems = ([f"{len(picked)} ids from the list (I want 3)"] if len(picked) < 3 else []) + first_problems(moves, picked, j["aspect"])
        if not problems:
            return picked, why, raws
        print(f"  [warn] first: {'; '.join(problems)}{'; asking again' if attempt == 0 else ''}", file=sys.stderr)
    if len(picked) < 3:
        picked = (picked + [f for f in j.get("first", []) if f not in picked])[:3]
    return repair_first(moves, picked), why, raws


def first_focus(j: dict) -> str | None:
    """The cluster holding the first of `first` that isn't about the aspect itself (or the first of `first`).
    v5 (per_value): never the aspect's value or a value the model tagged as mostly a route to the goal; if every
    `first` move sits in one of those, the first such value in polygon order that isn't."""
    def tag(c):
        tags = [(move_by_id(j, x) or {}).get("for_them") for x in c["moves"]]
        if c["name"] == j.get("aspect_cluster") or "goal" in tags or any((move_by_id(j, x) or {}).get("toward_goal") for x in c["moves"]):
            return "goal"
        if "already" in tags:
            return "already"
        return "gap" if "gap" in tags else "other"
    ids = [f for f in j.get("first", []) if (move_by_id(j, f) or {}).get("targets") != ASPECT_ID] or j.get("first", [])
    if j.get("per_value"):
        # a gap (where they have nothing to do yet) before anything else; never their goal or what they already do
        for want in ("gap", "other"):
            for f in ids:
                c = cluster_of_move(j, f)
                if c and tag(c) == want:
                    return c["name"]
            for n in j.get("order", []):
                c = cluster_by_name(j, n)
                if c and tag(c) == want:
                    return n
    for f in ids:
        c = cluster_of_move(j, f)
        if c:
            return c["name"]
    return None


def new_journal(backend_name, final_llm, hidden_llm, answer, activity, aspect, out="journals") -> dict:
    """The journal dict is the whole state of one person's history with one activity: it's what
    journal.json holds and what every step reads and updates in place before save_journal() rewrites it."""
    slug = slugify(activity)
    root = Path(out)
    d = root / slug
    k = 2
    while d.exists():  # a second journal for the same activity gets its own folder
        d = root / f"{slug}-{k}"
        k += 1
    return {
        "version": 5, "created": now(), "updated": now(), "dir": str(d), "slug": d.name,
        "backend": backend_name, "final_model": final_llm.model, "hidden_model": hidden_llm.model,
        "answer": answer, "activity": activity, "aspect": aspect,
        "person": {},                                # v5: PROMPT PERSON's read (level, evidence, context, questions + answers, prompt, raw)
        "level_history": [],                         # v5: the level guess at open and whenever a close moved it
        "aspect_cluster": "",                        # the cluster nearest the aspect: protected at close (v5: no longer the first focus)
        "aspect_history": [{"aspect": aspect, "from": "answer", "moment": 1, "time": now()}],
        "example": "",
        "phases": [], "first": [],                   # PROMPT MOVES: the parts of the activity; the three it would say first
        "moves": [],                                 # every move ever made, with its hidden tags and check state
        "clusters": [],                              # the vertices: name, inside, find, move ids, the card's current move, later
        "retired": [],                               # vertices replaced at close, kept for the record
        "order": [], "order_mode": "", "order_model": [], "order_embed": None, "similarity": {},
        "current_vertex": "", "explored": [], "starred": [],
        "checks": {},                                # move id -> {state, time, moment, reflection_prior, ...}
        "message": "",                               # PROMPT NAME's message: the goal done well, why there's more
        "moments": [],                               # closed and open moments, oldest first; the last one is open
        "chat": [],                                  # the whole transcript, across moments
        "denied": [],                                # queued changes the person denied (so they aren't re-proposed)
        "reframes": [],                              # every reframe proposed, kept, denied or skipped, with the text shown
        "prompts": {}, "raw": {},
    }


def open_journal(backend_name, final_llm, hidden_llm, answer, activity, aspect, out="journals",
                 order_mode="auto", person: dict | None = None, per_value: bool | None = None) -> dict:
    """The first search: hidden steps, the moves, the clusters and their names, the order, and the first
    open moment. Shared by the terminal version and the website. Returns the journal dict.
    order_mode: "embed" (fall back to the model if the backend can't embed), "model", or "auto" (= embed)."""
    per_value = PER_VALUE if per_value is None else per_value
    j = new_journal(backend_name, final_llm, hidden_llm, answer, activity, aspect, out)
    j["per_value"] = per_value
    if person is None:   # v5: the person read; the page and the CLI call read_person() first so they can ask its questions
        person = read_person(hidden_llm, answer, activity, aspect)
    j["person"] = {k: person.get(k) for k in ("level", "evidence", "defaults", "idle", "context", "questions", "qa", "prompt", "raw")}
    j["level_history"] = [{"moment": 1, "level": person.get("level", ""), "from": "person", "time": now()}]
    known = person_moves(person)
    j["example"], p1 = run_prompt_1(hidden_llm, activity, aspect)
    j["phases"], moves, j["first"], pm, raws_m = run_prompt_moves(final_llm, activity, aspect, answer, person, known, per_value)
    for mv in moves:
        mv["from"] = "moves"
    j["moves"] = known + moves   # the person's own moves are never clustered: polygon_moves(j) is what the polygon holds

    vgroups = value_groups(moves) if per_value else []
    from_values = len(vgroups) >= CLUSTERS_RANGE[0] // 2   # else the model ignored the values shape: v4's grouping
    emb = None
    if from_values:
        # v5: the model wrote the values and their specifics together, so the groups are its own; PROMPT NAME (Travis's
        # PROMPT 3) keeps those names and adds inside / find / the message; the order is the cycle over centroids when
        # the backend can embed, else the model's.
        groups, gnames = [ids for _, ids in vgroups], [n for n, _ in vgroups]
        for mv in moves:   # a move the repair path left without a value joins no group; put it with the first
            if not mv.get("value"):
                groups[0].append(mv["id"])
        about = [sum(1 for mid in g if (next((m for m in moves if m["id"] == mid), {}) or {}).get("targets") == ASPECT_ID) for g in groups]
        ag = max(range(len(groups)), key=lambda i: (about[i], -i)) if any(about) else (
            gnames.index(match_name(aspect, gnames)) if match_name(aspect, gnames) else None)
        res = run_prompt_name(final_llm, activity, aspect, j["example"], moves, groups, names=gnames, aspect_group=ag)
        build_clusters(j, res["values"])
        names = [c["name"] for c in j["clusters"]]
        ordered = order_clusters(j, hidden_llm) if order_mode != "model" else None
        j["order_model"] = repair_order([names[i] for i in res["order"]], names)
        if ordered:
            j["order"], j["order_embed"], j["order_mode"] = ordered[0], list(ordered[0]), "embed"
            j["similarity"] = {"embed_order": round(ordered[1], 4), "k": len(groups), "n_moves": len(moves)}
        else:
            j["order"], j["order_mode"] = list(j["order_model"]), "model"
        if ag is not None:
            focus, how = names[ag], "values"
        elif res["current_vertex"] is not None:
            focus, how = names[res["current_vertex"]], "model"
        else:
            focus, how = j["order"][0], "first"
    elif order_mode != "model":
        emb = cluster_by_embeddings(moves, hidden_llm, activity, aspect)
    if from_values:
        pass
    elif emb:
        groups = [[moves[i]["id"] for i in g] for g in emb["groups"]]
        res = run_prompt_name(final_llm, activity, aspect, j["example"], moves, groups, aspect_group=emb["focus"])
        build_clusters(j, res["values"])
        names = [c["name"] for c in j["clusters"]]
        j["order"] = [names[i] for i in emb["order"]]
        j["order_embed"] = list(j["order"])
        j["order_model"] = repair_order([names[i] for i in res["order"]], names)
        j["order_mode"] = "embed"
        j["similarity"] = {"embed_order": round(emb["score"], 4),
                           "model_order": round(score_order(j["order_model"], names, emb["S"]), 4),
                           "k": len(groups), "n_moves": len(moves)}
        focus, how = names[emb["focus"]], "embed"
    else:
        res = run_prompt_name(final_llm, activity, aspect, j["example"], moves, None)
        build_clusters(j, res["values"])
        names = [c["name"] for c in j["clusters"]]
        j["order"] = repair_order([names[i] for i in res["order"]], names)
        j["order_model"] = list(j["order"])
        j["order_mode"] = "model"
        about = {c["name"]: sum(1 for mid in c["moves"] if (move_by_id(j, mid) or {}).get("targets") == ASPECT_ID)
                 for c in j["clusters"]}
        best = max(about, key=lambda n: (about[n], -names.index(n)))
        if about[best] > 0:
            focus, how = best, "targets"
        elif match_name(aspect, names):
            focus, how = match_name(aspect, names), "name"
        elif res["current_vertex"] is not None:
            focus, how = names[res["current_vertex"]], "model"
        else:
            focus, how = j["order"][0], "first"
    j["current_vertex"] = focus
    j["aspect_cluster"] = name_aspect_cluster(j, focus)
    # v5: the first focus is the value holding the move the model would say first (the biggest gap it can reach, built on
    # what they already do), not the value nearest their goal. The goal's value stays on the polygon, named in their word.
    start = first_focus(j)
    j["current_vertex"] = start or j["aspect_cluster"]
    j["aspect_history"][0]["start"] = j["current_vertex"]
    j["aspect_history"][0]["cluster"] = j["aspect_cluster"]
    j["aspect_history"][0]["how"] = how
    j["message"] = res["message"]
    j["prompts"] = {"prompt_1": p1, "moves": pm, "name": [res["prompt"]]}
    j["raw"] = {"moves": raws_m, "name": [res["raw"]]}

    if per_value:
        if person.get("idle"):   # v5 (10/26): the first moment's three are their own call, on the friend's criteria
            first, why, raws_f = run_prompt_first(final_llm, j, person, known)
            if len(first) == 3:
                j["first_from_moves"], j["first"], j["first_why"] = list(j["first"]), first, why
                j["prompts"]["first"] = fill(PROMPT_FIRST, activity=activity, aspect=aspect, answer=answer.strip(),
                                             person=fill(person_text(person, known), aspect=aspect, activity=activity),
                                             listing=listing_text(polygon_moves(j)))
                j["raw"]["first"] = raws_f
                assign_ranks(polygon_moves(j), first)
                j["current_vertex"] = first_focus(j) or j["current_vertex"]
        m = start_moment(j, changed="Three things to try next time. Before you go, answer the question on each one.")
        expand_cards(j, final_llm, m)
    else:
        start_moment(j, changed=("This is where you start: the part of the activity that's likely to open up the most for you right now, "
                                 "with the two values beside it. " + (f"{display_name(cluster_by_name(j, j['aspect_cluster']))} is on the polygon too."
                                 if j["current_vertex"] != j["aspect_cluster"] else "")).strip())
    propose_moment1_reframe(j, final_llm)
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
    """The three cards of a moment. v4: the focus cluster, then its two neighbours (left of the picture first).
    v5 (per_value): three slots, "1" "2" "3", each holding one specific thing from the focus value (pick_value_moves)."""
    if j.get("per_value"):
        return [str(i) for i in range(1, CARDS_PER_MOMENT + 1)]
    left, right = neighbours(j["order"], j["current_vertex"])
    return [j["current_vertex"], left, right]


CARDS_PER_MOMENT = 3


def shown_before(j: dict) -> set[str]:
    return {mid for m in j["moments"] for mid in m.get("shown", [])}


def pick_value_moves(j: dict, c: dict, n: int = CARDS_PER_MOMENT) -> list[str]:
    """v5: the specifics a moment shows for one value: its unchecked moves in rank order, those never shown first."""
    seen = shown_before(j)
    cands = [move_by_id(j, mid) for mid in order_cluster_moves([move_by_id(j, x) for x in c["moves"] if move_by_id(j, x)])]
    cands = [mv for mv in cands if mv and mv.get("state") == "unchecked"]
    fresh = [mv["id"] for mv in cands if mv["id"] not in seen]
    return (fresh + [mv["id"] for mv in cands if mv["id"] in seen])[:n]


# Telling the person what to feel or value (v5 card write-up). The card says what to do and how the activity works;
# what it's like is theirs to find (Travis 10/24: "don't bake the values into the things I'm supposed to do").
VALUE_TELL = re.compile(
    # a promised payoff: a modal + enjoy / appreciate / love / find it fun..., or a modal + feel + an evaluative word.
    # A sensation in the present ("you feel a bit dizzy", "your legs feel heavy") is a fact of the activity, not a value.
    r"\byou(?:'ll| will| may| might| can| should| would| are going to)\s+(?:start to |begin to |come to |really |soon )?"
    r"(?:enjoy|appreciate|love|discover how|find (?:it |this )?(?:fun|satisfying|rewarding|meaningful|freeing))\b"
    r"|\byou(?:'ll| will| may| might| can| should| would| are going to)\s+(?:start to |begin to |come to |really |soon )?feel\s+"
    r"(?:\w+ )?(?:great|good|proud|connected|accomplished|confident|alive|free|amazing|fulfilled|satisfied|part of|closer|at home)\b"
    r"|\byou (?:start|begin|come) to (?:enjoy|appreciate|love)\b"
    r"|\bsense of (?:connection|teamwork|belonging|accomplishment|satisfaction|community|flow|joy|pride)\b"
    r"|\bsatisf(?:ying|action)\b|\bfulfil+(?:ing|ment)\b|\brewarding\b|\bmeaningful\b|\bcamaraderie\b", re.I)


def tells_value(text: str) -> bool:
    return bool(VALUE_TELL.search((text or "").replace("\u2019", "'")))


def _lines(v) -> list[str]:
    if isinstance(v, str):
        v = re.split(r"\n+|(?:^|\s)(?=\d[.)]\s)", v)
    out = []
    for x in v if isinstance(v, list) else []:
        x = re.sub(r"^\s*(?:\d[.)]|[-*•])\s*", "", str(x or "")).strip()
        if x:
            out.append(x)
    return out


def clean_called(raw) -> str:
    """The one sentence that names the action and says what it is ("This is called a X: ..."), or ''."""
    if isinstance(raw, dict):   # an older write-up's term block
        raw = f"This is called a {raw.get('name')}: {raw.get('means')}" if raw.get("name") and raw.get("means") else ""
    t = re.sub(r"\s+", " ", str(raw or "")).strip()
    return "" if t.lower() in ("''", '""', "none", "n/a", "null", "-") else t


def called_name(called: str) -> str:
    m = re.search(r"\bcalled (?:a |an |the )?[\"'“]?([^\"'”:.,;]+)", called or "", flags=re.I)
    return m.group(1).strip() if m else ""


def clean_detail(raw: dict, aspect: str, term: str = "") -> tuple[dict | None, list[str]]:
    """One card's write-up from PROMPT EXPAND, trimmed to its shape; (detail or None, problems for the re-ask)."""
    if not isinstance(raw, dict):
        return None, ["a card came back empty"]
    one = lambda k: re.sub(r"\s+", " ", str(raw.get(k) or "")).strip()
    d = {"title": plain(one("title")).rstrip("."),
         "builds_on": one("builds_on"),
         "scene": _lines(raw.get("scene") or raw.get("situation"))[:SCENE_LINES[1]],
         "normally": one("normally"),
         "steps": _lines(raw.get("steps"))[:CARD_STEPS[1]],
         "enough": one("enough"),
         "why": _lines(raw.get("why"))[:CARD_LINES_MAX],
         "key": one("key"),
         "experiment": _lines(raw.get("experiment"))[:4],
         "watch": one("watch"),
         "called": clean_called(raw.get("called") if raw.get("called") is not None else raw.get("term"))}
    for k in ("watch", "enough", "normally", "key"):
        if d[k].lower() in ("''", '""', "none", "n/a", "-", "null"):
            d[k] = ""
    probs = []
    who = d["title"] or "a card"
    if len(d["scene"]) < SCENE_LINES[0]:
        probs.append(f'"{who}" needs a scene: "Imagine you\'re ..." and {SCENE_LINES[0] - 1}+ lines on who is where and what just happened')
    if not d["normally"]:
        probs.append(f'"{who}" has no "normally" (what they would usually do in that moment)')
    if len(d["steps"]) < CARD_STEPS[0]:
        probs.append(f'"{who}" needs {CARD_STEPS[0]}-{CARD_STEPS[1]} steps that refer to the scene')
    if not d["why"]:
        probs.append(f'"{who}" has no "why"')
    if term and not d["called"]:
        probs.append(f'"{who}" doesn\'t say what the action is called: one sentence, "This is called a {term}: ..."')
    elif d["called"] and ":" not in d["called"]:
        probs.append(f'"{who}": "called" names it but doesn\'t say what it is ("This is called a X: what it is")')
    if len(d["experiment"]) < 2:
        probs.append(f'"{who}" needs 2-3 other moments to try it in ("Try it when ...")')
    if any(is_drill(x) for x in d["steps"] + d["experiment"]):
        probs.append(f'"{who}" reads like a drill (a count, or practise / drill)')
    if any(is_promise(x, aspect) for x in d["why"] + [d["builds_on"]]):
        probs.append(f'"{who}" promises they\'ll get better instead of saying what happens')
    shown = [d["title"], d["builds_on"], d["called"], *d["scene"], d["normally"], *d["steps"], d["enough"], *d["why"], d["key"],
             *d["experiment"], d["watch"]]
    if any(tells_value(x) for x in shown):
        probs.append(f'"{who}" tells them what to feel or value')
    if any(has_label(x) for x in shown if x):   # a tag used as a label ("Kind: notice"), not the word in a sentence
        probs.append(f'"{who}" shows an internal label')
    return (d if not probs else None), probs


def last_moment_text(j: dict) -> str:
    """What they tried and wrote last moment, for PROMPT EXPAND's builds_on."""
    closed = [m for m in j["moments"] if m.get("closed")]
    if not closed:
        return ""
    m = closed[-1]
    lines = []
    for card in m["cards"]:
        mv = move_by_id(j, m["card_moves"].get(card)) or {}
        r = (m["reflections"].get(card) or "").strip()
        t = m.get("transfer", {}).get(card)
        lines.append(f'- "{mv.get("title") or short(mv.get("try", ""), 60)}": '
                     + ("a moment came up" if t else "no moment came up" if t is False else "")
                     + (f'; they wrote: "{short(r, 240)}"' if r else ""))
    return "Last time they tried these, and wrote:\n" + "\n".join(lines) + "\n"


def expand_cards(j: dict, backend, m: dict | None = None, cards: list[str] | None = None) -> None:
    """v5: PROMPT EXPAND writes up a moment's cards the way the 10/24 ChatGPT reply did (situation, steps, why,
    what to experiment with, one thing to watch), for this person and after what they wrote last time. One call,
    one re-ask for the cards that broke a rule; a card that never comes back clean keeps its when / try / why."""
    m = m or current_moment(j)
    if not m or backend is None:
        return
    cards = cards or m["cards"]
    todo = [move_by_id(j, m["card_moves"].get(c)) for c in cards]
    todo = [mv for mv in todo if mv]
    if not todo:
        return
    def items_text(mvs):
        return "\n".join(f'- id {mv["id"]}: "{mv.get("title") or short(mv["try"], 60)}" | term {mv.get("term") or "(none given)"} | when {mv["when"]} | try {mv["try"]} | why {mv["why"]}'
                         for mv in mvs)
    base = fill(PROMPT_EXPAND + PROMPT_EXPAND_FORMAT, activity=j["activity"], aspect=j["aspect"], aspect_note=aspect_note(j),
                person_note=person_note(j), history=last_moment_text(j), items=items_text(todo))
    record = m.setdefault("expand", [])
    terms = {mv["id"]: mv.get("term", "") for mv in todo}
    problems: list[str] = []
    for attempt in range(2):
        prompt = base if attempt == 0 else base + fill(PROMPT_MOVES_RETRY_NOTE, problems="; ".join(problems))
        try:
            data, raw = ask_json(backend, prompt, "expand", 6000)
        except RuntimeError as e:
            record.append({"prompt": prompt, "raw": str(e)[:500]})
            continue
        record.append({"prompt": prompt, "raw": raw})
        items = data.get("cards") if isinstance(data, dict) else data
        by_id = {str(x.get("id")): x for x in (items or []) if isinstance(x, dict)}
        problems = []
        left = []
        for i, mv in enumerate(todo):
            raw_card = by_id.get(mv["id"]) or ((items or [])[i] if items and i < len(items) and isinstance(items[i], dict)
                                                and not by_id.get(str(items[i].get("id"))) else None)
            d, probs = clean_detail(raw_card, j["aspect"], term=mv.get("term", ""))
            if d:
                mv["detail"] = d
            else:
                problems += probs
                left.append(mv)
        todo = left
        if not todo:
            break
        base = fill(PROMPT_EXPAND + PROMPT_EXPAND_FORMAT, activity=j["activity"], aspect=j["aspect"], aspect_note=aspect_note(j),
                    person_note=person_note(j), history=last_moment_text(j), items=items_text(todo))
    if todo:
        print(f"  [warn] expand: {len(todo)} card(s) keep their short form ({'; '.join(problems[:4])})", file=sys.stderr)
    save_journal(j)


def top_up_value(j: dict, backend, c: dict | None, n: int = CARDS_PER_MOMENT, tries: int = 4) -> None:
    """v5: make sure a value has n specifics left to show (PROMPT MORE writes the missing ones)."""
    if not c or backend is None:
        return
    for _ in range(tries):
        if len([mid for mid in pick_value_moves(j, c, n) if mid not in shown_before(j)]) >= n:
            return
        if not generate_more(j, backend, c):
            return


def moment_fold(j: dict, m: dict | None = None) -> list[str]:
    """The two "Further around" clusters: the next ring out from the live focus, never one of the moment's cards
    (the person may have moved the focus mid-moment), in polygon order."""
    if j.get("per_value"):
        return []   # v5: nothing further around is shown; the values stay hidden
    cards = m["cards"] if m else moment_cards(j)
    hops = hops_from(j["order"], j["current_vertex"])
    ring = sorted((n for n in j["order"] if hops[n] >= 2 and n not in cards), key=lambda n: (hops[n], j["order"].index(n)))[:2]
    return [n for n in j["order"] if n in ring]


def note_fold_shown(j: dict, m: dict) -> None:
    """The fold's current moves are on the page too: record them in m["shown"] (after the cards)."""
    for n in moment_fold(j, m):
        cur = (cluster_by_name(j, n) or {}).get("current")
        if cur and cur not in m["shown"]:
            m["shown"].append(cur)


def refresh_pointers(j: dict) -> None:
    """Every cluster's card pointer points at a move that can be shown: a new cluster gets its first move; a
    pointer left on a done move (its modifier never arrived) advances to the next unchecked one."""
    for c in j["clusters"]:
        cur = move_by_id(j, c.get("current"))
        if cur and cur["state"] != "done":
            continue
        nm = next_move(j, c)
        if nm:
            c["current"] = nm["id"]
        elif not cur and c["moves"]:
            c["current"] = c["moves"][0]


def start_moment(j: dict, changed: str = "", note: str = "") -> dict:
    """Open a new moment on the current focus. Snapshots the polygon and the move on each card as it is now."""
    refresh_pointers(j)
    cards = moment_cards(j)
    value = j["current_vertex"] if j.get("per_value") else None
    if j.get("per_value") and not j["moments"] and len(j.get("first") or []) == CARDS_PER_MOMENT \
            and all(move_by_id(j, f) for f in j["first"]):
        # v5: moment 1 is the three things for the moment where they have nothing to do (the model's `first`, checked
        # and repaired in code), wherever on the polygon they were filed; its hidden value is that moment
        picks = list(j["first"])
        value = ((j.get("person") or {}).get("idle") or [j["current_vertex"]])[0]
        card_moves = dict(zip(cards, picks))
    elif j.get("per_value"):
        picks = pick_value_moves(j, cluster_by_name(j, j["current_vertex"]))
        cards = cards[:len(picks)]
        card_moves = dict(zip(cards, picks))
    else:
        card_moves = {n: cluster_by_name(j, n).get("current") for n in cards}
    shown = [mid for mid in card_moves.values() if mid]   # the cards first (the eval reads the first three as the ring)
    m = {
        "number": len(j["moments"]) + 1, "opened": now(), "closed": None,
        "aspect": j["aspect"],
        "cards": cards, "card_moves": card_moves,     # the three clusters, and the move each card shows
        "shown": shown,                               # every move put on the page this moment, in order
        "looked": {},                                 # cluster -> moves revealed with "look closer"
        "swaps": [],                                  # a done check swapping the modifying move in: {card, from, to}
        "order": list(j["order"]), "current_vertex": j["current_vertex"],
        "value": value,                  # v5: the one (hidden) value this moment is about (moment 1: the moment they have nothing to do in)
        "moved_by_user": False,          # did the person move the focus themselves during this moment?
        "reflections": {},               # cluster name -> text
        "transfer": {},                  # cluster name -> True / False: did a moment come up to try it?
        "queued": [],                    # changes proposed in chat (or by the pipeline / the close), each {id, type, ..., status}
        "applied": [],                   # what happened at close, as data
        "changed": changed,              # what happened at close (or at open, for the first), in words
        "note": note,                    # the model's note on the reflections, at close
    }
    for n in ([j["current_vertex"]] if j.get("per_value") else cards):
        if n not in j["explored"]:
            j["explored"].append(n)
    j["moments"].append(m)
    note_fold_shown(j, m)   # then the fold ("Further around"): the next ring's current moves are on the page too
    return m


def reflected_cards(m: dict) -> list[str]:
    """Cards that count as reflected on: a written reflection, or transfer: no ("nothing came up" is information)."""
    return [n for n in m["cards"] if (m["reflections"].get(n) or "").strip() or m.get("transfer", {}).get(n) is False]


def reflections_done(j: dict) -> int:
    m = current_moment(j)
    return len(reflected_cards(m)) if m else 0


def can_close(j: dict) -> tuple[bool, str]:
    """(allowed, what to say). Three is recommended, two allowed with a confirmation, fewer: no."""
    k = reflections_done(j)
    if k >= REFLECTIONS_RECOMMENDED:
        return True, ""
    if k >= REFLECTIONS_MINIMUM:
        return True, (f"{k} of {REFLECTIONS_RECOMMENDED}. Move on, or try the third first? "
                      f"Trying all {REFLECTIONS_RECOMMENDED} is recommended.")
    return False, f"Reflect on at least {REFLECTIONS_MINIMUM} of the {REFLECTIONS_RECOMMENDED} before closing this moment."


def _card_of(j: dict, name: str) -> tuple[dict, str]:
    m = current_moment(j)
    if not m:
        raise ValueError("no open moment")
    n = match_name(name, m["cards"])
    if not n:
        raise ValueError(f"{name!r} is not one of this moment's cards")
    return m, n


GATE_MESSAGE = 'answer "Have you thought of this before?" on this card first'


def set_reflection(j: dict, name: str, text: str, transfer: bool | None = None) -> None:
    m, n = _card_of(j, name)
    if not card_ready(j, n):
        raise ValueError(gate_message(j, n))
    text = (text or "").strip()
    if text:
        m["reflections"][n] = text
    else:
        m["reflections"].pop(n, None)
    if transfer is not None:
        m["transfer"][n] = bool(transfer)
    save_journal(j)


def set_transfer(j: dict, name: str, yes: bool) -> None:
    """The yes/no above the reflection box: did the activity give them a chance to use what was on the card?"""
    m, n = _card_of(j, name)
    if not card_ready(j, n):
        raise ValueError(gate_message(j, n))
    m["transfer"][n] = bool(yes)
    save_journal(j)


def transfer_question(mv: dict | None) -> str:
    return TRANSFER_QUESTIONS.get((mv or {}).get("kind"), TRANSFER_QUESTIONS["do"])


def move_focus(j: dict, name: str, by_user: bool = True) -> str:
    """The person (or a kept 'focus' change) moves around the polygon. Allowed at any time;
    the open moment's cards don't change (its reflections are about what it opened with), but the
    picture rotates and the model won't override a move the person made when the moment closes."""
    c = cluster_by_name(j, name)
    if not c:
        raise ValueError(f"no value called {name!r}")
    n = c["name"]
    j["current_vertex"] = n
    if n not in j["explored"]:
        j["explored"].append(n)
    m = current_moment(j)
    if m and by_user:
        m["moved_by_user"] = True
        note_fold_shown(j, m)   # the fold follows the live focus: what it shows now was shown
    save_journal(j)
    return n


# ---- the check: "Have you thought of this before?" (spec v4 §3) ------------------------------
PRIOR_QUESTION = "What's it been like, doing this?"


def norm_state(answer: str) -> str | None:
    """A check answer by key ("new") or by label ("Haven't", "Do it"); None if it's neither."""
    key = str(answer or "").strip().lower()
    for k, label in CHECK_LABELS.items():
        if key in (k, label.lower()):
            return k
    aliases = {"haven't": "new", "havent": "new", "have": "known", "known": "known",
               "have, but don't really do it": "known",       # v4's labels still work (the CLI, old tests)
               "do": "done", "do it": "done", "done": "done"}   # no yes/no: the question has three answers
    return aliases.get(key) or match_name(key, list(CHECK_LABELS.values())) and norm_state(match_name(key, list(CHECK_LABELS.values())))


def card_ready(j: dict, name: str) -> bool:
    """The reflection box opens only after the check (the Open points' current choice): the card's move was
    answered Haven't or Have; a Do-it answer is ready once its modifying move has been swapped in, or once
    PROMPT MODIFY was tried and nothing usable came back (the card keeps the done move; they reflect on that)."""
    mv = card_move(j, name)
    if not mv:
        return False
    if mv.get("state") in ("new", "known"):
        return True
    ck = j["checks"].get(mv["id"]) or {}
    return mv.get("state") == "done" and bool(ck.get("modify")) and not ck.get("modified_by")


def gate_message(j: dict, name: str) -> str:
    """Why the reflection box is still closed on a card, in the page's words."""
    mv = card_move(j, name)
    ck = j["checks"].get((mv or {}).get("id")) or {}
    if mv and mv.get("state") == "done" and not ck.get("modify"):
        return f'save "{PRIOR_QUESTION}" on this card first'
    return GATE_MESSAGE


def check_move(j: dict, mid: str, answer: str) -> dict:
    """Record the three-answer check on a move. One tap, final once given (the same answer again is a no-op):
    j["checks"][mid] and the move's state. "Do it" opens the what's-it-been-like box; the modifying move comes
    when that box is saved (set_reflection_prior), since PROMPT MODIFY reads what they wrote."""
    mv = move_by_id(j, mid)
    if not mv:
        raise ValueError(f"no move {mid!r}")
    state = norm_state(answer)
    if state not in CHECK_LABELS:
        raise ValueError(f"answer with one of: {', '.join(CHECK_LABELS.values())}")
    ck = j["checks"].get(mid)
    if ck and ck.get("state") in CHECK_LABELS:
        if ck["state"] == state:
            return ck
        raise ValueError("this one has been answered already")
    m = current_moment(j)
    ck = {"state": state, "time": now(), "moment": m["number"] if m else None, "reflection_prior": ""}
    j["checks"][mid] = ck
    mv["state"] = state
    save_journal(j)
    return ck


def set_reflection_prior(j: dict, mid: str, text: str, backend=None) -> dict | None:
    """Save what it's been like doing a move they already do, then (with a backend) fetch the modifying move
    that takes its place on the card. Returns the modifying move, or None."""
    ck = j["checks"].get(mid)
    if not ck or ck.get("state") != "done":
        raise ValueError("this one isn't marked as something you already do")
    ck["reflection_prior"] = (text or "").strip()
    save_journal(j)
    if backend is not None and not ck.get("modified_by"):
        return modify_move(j, backend, mid)
    return None


def modify_move(j: dict, backend, done_id: str) -> dict | None:
    """PROMPT MODIFY (spec v4 §3-4): one call returns exactly one of condition / loosen / pair on a move the
    person already does; it is born "new", goes into the cluster right after the done move, and becomes the
    card's move for this moment (the done move stays, with its ✓). Returns the new move, or None."""
    done = move_by_id(j, done_id)
    ck = j["checks"].get(done_id)
    if not done or not ck or ck.get("state") != "done":
        raise ValueError("the move must be marked as something they already do first")
    if ck.get("modified_by") and move_by_id(j, ck["modified_by"]):
        return move_by_id(j, ck["modified_by"])
    c = cluster_of_move(j, done_id)
    others = [move_by_id(j, x) for x in (c["moves"] if c else []) if x != done_id]
    prompt = fill(PROMPT_MODIFY + PROMPT_MODIFY_FORMAT, activity=j["activity"], aspect=j["aspect"], aspect_note=aspect_note(j), person_note=person_note(j), person_lead=person_note(j, lead=True),
                  when=done["when"], try_=done["try"], why=done["why"], who=done["who"],
                  reflection_prior=ck.get("reflection_prior") or "(they didn't say)",
                  others=" / ".join(f'"{m["try"]}"' for m in others if m) or "(nothing else yet)",
                  move_json=fill(MOVE_JSON, activity=j["activity"], phases=", ".join(j["phases"]) or "any", ops="|".join(MODIFY_OPS)))
    prompt = prompt.replace("{try}", done["try"])
    mv, raws = _ask_move(backend, prompt, "modify", j, MODIFY_OPS, targets=done_id)
    ck["modify"] = {"prompt": prompt, "raw": (ck.get("modify") or {}).get("raw", []) + raws}   # a retry keeps the earlier replies
    if not mv:
        ck["modify"]["failed"] = True   # the card keeps the done move; card_ready() lets them reflect on it
        save_journal(j)
        return None
    mv["id"] = next_move_id(j["moves"])
    mv["targets"] = done_id
    mv["rank"] = done.get("rank") if done.get("rank") is not None else 3 + len(j["moves"])
    mv["from"] = "modify"
    mv["state"] = "new"
    mv["cluster"] = c["id"] if c else done.get("cluster")
    j["moves"].append(mv)
    if c:
        c["moves"].insert(c["moves"].index(done_id) + 1, mv["id"])
        if c.get("current") == done_id:
            c["current"] = mv["id"]
    j["checks"][mv["id"]] = {"state": "new", "time": now(), "moment": (current_moment(j) or {}).get("number"),
                             "reflection_prior": "", "from": "modify", "of": done_id}
    ck["modified_by"] = mv["id"]
    m = current_moment(j)
    if m:
        for card, shown_id in list(m["card_moves"].items()):
            if shown_id == done_id:
                m["card_moves"][card] = mv["id"]
                sw = {"card": card, "from": done_id, "to": mv["id"], "time": now()}
                if card in m.get("transfer", {}):   # answered on the done move, under its own question (the Try-again path)
                    sw["transfer_before"] = m["transfer"].pop(card)
                m["swaps"].append(sw)
        for card, ids in m["looked"].items():
            if done_id in ids:
                ids[ids.index(done_id)] = mv["id"]
                m["swaps"].append({"card": card, "from": done_id, "to": mv["id"], "time": now(), "slot": "looked"})
        if mv["id"] not in m["shown"]:
            m["shown"].append(mv["id"])
        if j.get("per_value"):   # v5: the swapped-in card gets the same write-up as the others
            swapped = [card for card, shown_id in m["card_moves"].items() if shown_id == mv["id"]]
            if swapped:
                expand_cards(j, backend, m, swapped)
    save_journal(j)
    return mv


def _restates_target(mv: dict, j: dict, targets: str | None) -> bool:
    """PROMPT MODIFY handed back the done move itself (same `try`) instead of a change to it."""
    target = move_by_id(j, targets) if targets and targets != ASPECT_ID else None
    return bool(target) and move_key(mv) == move_key(target)


def _ask_move(backend, prompt: str, step: str, j: dict, allowed_ops: tuple[str, ...], targets: str | None = None) -> tuple[dict | None, list[str]]:
    """One move from a one-move prompt (MORE, MODIFY), validated with one re-ask. Returns (move or None, raws)."""
    raws = []
    mv = None
    for attempt in range(2):
        p = prompt if attempt == 0 else prompt + fill(PROMPT_MOVES_RETRY_NOTE, problems="; ".join(problems))
        try:
            data, raw = ask_json(backend, p, step, 1500)
        except RuntimeError as e:   # prose instead of JSON, twice: count it as no move and go round once more
            raws.append(str(e))
            problems = ["no move came back"]
            continue
        raws.append(raw)
        if isinstance(data, list):
            data = data[0] if data else {}
        cand = _clean_move(data, next_move_id(j["moves"]), j["phases"])
        if not cand:
            problems = ["no move came back"]
            continue
        if cand["op"] not in allowed_ops and allowed_ops[0] not in TARGET_OPS:
            cand["op"], cand["targets"], cand["to"] = allowed_ops[0], None, None
        if allowed_ops[0] not in TARGET_OPS and not (cand["op"] == "substitute" and cand["targets"] == ASPECT_ID):
            cand["targets"] = None
        if targets:  # MODIFY: the code sets the target to the move they said they do
            cand["targets"] = targets
            cand["to"] = None
        problems = move_item_problems(cand, j["aspect"], j["phases"]) + op_problems(cand, j["moves"], allowed_ops)
        if _restates_target(cand, j, targets):
            problems.append(f'{cand["id"]} restates the move they already do word for word; change how they do it '
                            f'(a when to attach, a rule to loosen, or the partner move), don\'t repeat it')
        mv = cand
        if not problems:
            return mv, raws
    if mv and _restates_target(mv, j, targets):  # a modifier that doesn't modify is worse than none
        print(f"  [warn] {step}: no usable move (it restates the one they already do)", file=sys.stderr)
        return None, raws
    if mv and all(str(mv.get(k) or "").strip() for k in ("when", "try", "why")) and not is_drill(mv["try"]) \
            and not is_promise(mv["why"], j["aspect"]):
        mv["kind"] = mv["kind"] if mv["kind"] in KINDS else "do"
        mv["who"] = mv["who"] if mv["who"] in WHO else "solo"
        if j["phases"] and mv.get("phase") not in j["phases"]:
            mv["phase"] = match_name(mv.get("phase"), j["phases"]) or j["phases"][0]
        if mv["op"] not in allowed_ops or op_problems(mv, j["moves"], allowed_ops):
            if allowed_ops[0] in TARGET_OPS:
                if targets and mv["op"] not in allowed_ops:
                    mv["op"] = allowed_ops[0]
                    mv["targets"] = targets
                else:
                    return None, raws
            else:
                mv["op"], mv["targets"] = allowed_ops[0], None
        print(f"  [warn] {step}: keeping the move anyway ({'; '.join(problems)})", file=sys.stderr)
        return mv, raws
    print(f"  [warn] {step}: no usable move ({'; '.join(problems)})", file=sys.stderr)
    return None, raws


def generate_more(j: dict, backend, c: dict) -> dict | None:
    """One more move for a cluster, when "look closer" has exhausted it (spec v4 §2.4). Appended to the
    journal and the cluster; the pointer doesn't move."""
    seen = [move_by_id(j, mid) for mid in c["moves"]]
    prompt = fill(PROMPT_MORE + PROMPT_MORE_FORMAT, activity=j["activity"], aspect=j["aspect"], aspect_note=aspect_note(j), person_note=person_note(j), person_lead=person_note(j, lead=True),
                  value=c["name"], inside=c.get("inside", ""),
                  others=" / ".join(f'"{m["try"]}"' for m in seen if m) or "(nothing yet)",
                  move_json=fill(MOVE_JSON, activity=j["activity"], phases=", ".join(j["phases"]) or "any", ops="|".join(MORE_OPS)))
    mv, raws = _ask_move(backend, prompt, "more", j, MORE_OPS)
    j["prompts"].setdefault("more", []).append(prompt)
    j["raw"].setdefault("more", []).extend(raws)
    if not mv:
        return None
    mv["id"] = next_move_id(j["moves"])
    mv["rank"] = 3 + len(j["moves"])
    mv["from"] = "more"
    mv["cluster"] = c["id"]
    j["moves"].append(mv)
    c["moves"].append(mv["id"])
    return mv


def look_closer(j: dict, backend, name: str | None = None) -> dict:
    """"Look closer" under a card: the cluster's next move (one not yet shown this moment), generated when the
    cluster is exhausted. Recorded in the open moment; the card's own move stays."""
    m = current_moment(j)
    if not m:
        raise ValueError("no open moment")
    c = cluster_by_name(j, name or j["current_vertex"])
    if not c:
        raise ValueError(f"no value called {name!r}")
    shown = set(m["shown"]) | {m["card_moves"].get(c["name"])}
    mv = next_move(j, c, exclude=shown)
    if mv is None:
        mv = generate_more(j, backend, c)
    if mv is None:
        raise ValueError("nothing more came for this one right now; try again later")
    m["looked"].setdefault(c["name"], []).append(mv["id"])
    m["shown"].append(mv["id"])
    save_journal(j)
    return mv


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


def checks_summary(j: dict) -> str:
    """What the person said about the moves on their cards, for the chat and close prompts."""
    m = current_moment(j)
    if not m:
        return ""
    lines = []
    for n in m["cards"]:
        mv = card_move(j, n)
        if not mv:
            continue
        ck = j["checks"].get(mv["id"]) or {}
        done = move_by_id(j, ck.get("of")) if ck.get("of") else None   # a modifying move: the answer is the done move's
        if done:
            base = j["checks"].get(done["id"]) or {}
            prior = (base.get("reflection_prior") or "").strip()
            lines.append(f"{n}: they already do \"{short(done['try'], 70)}\"" + (f' ("{short(prior, 80)}")' if prior else "")
                         + ", so the card now shows a way to do it differently")
        elif ck.get("state") == "new":
            lines.append(f"{n}: they hadn't thought of what's on the card")
        elif ck.get("state") == "known":
            lines.append(f"{n}: they'd thought of it but don't really do it")
        elif ck.get("state") == "done":
            lines.append(f"{n}: they already do it" + (f' ("{short(ck.get("reflection_prior", ""), 80)}")' if ck.get("reflection_prior") else ""))
        if n in m.get("transfer", {}):
            lines.append(f"{n}: a moment to try it {'came up' if m['transfer'][n] else 'did not come up'}")
    return ("What they've said about the cards: " + "; ".join(lines) + ".") if lines else ""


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
        return f"add a thing to try: “{short(q['move']['try'], 70)}”"
    if t == "rename":
        return f"call {q['value']} “{q['word']}”"
    if t == "focus":
        return f"move the focus to {q['value']}"
    if t == "reframe":
        return f"work on {q['to']} for now ({q['from_aspect']} stays on the polygon)"
    return t


def clusters_text(j: dict, names: list[str] | None = None, with_user_words: bool = False, with_moves: bool = True) -> str:
    """The polygon as numbered lines, in order: name, inside, the move on its card. The name sits before the
    first colon on each line (the mock parses that)."""
    lines = []
    for i, name in enumerate(names or j["order"], 1):
        c = cluster_by_name(j, name)
        if not c:
            continue
        line = f"{i}. {name}: {c.get('inside', '')}".rstrip()
        mv = card_move(j, name)
        if with_moves and mv:
            line += f" | on its card: when {mv['when']}; try {mv['try']}"
        if with_user_words and c.get("user_name"):
            line += f' | their own word for it: "{c["user_name"]}"'
        if c.get("later"):
            line += " | (comes after)"
        lines.append(line)
    return "\n".join(lines)


def build_chat_prompt(j: dict) -> str:
    turns = j["chat"][-12:]
    transcript = "\n".join(f"{'Them' if t['role'] == 'user' else 'You'}: {t['text']}" for t in turns) or "(nothing yet)"
    far = far_side(j)
    user_text = " ".join(t["text"].lower() for t in j["chat"] if t["role"] == "user")
    mentioned_far = any(n.lower() in user_text for n in far)
    replies = sum(1 for t in j["chat"] if t["role"] == "assistant")
    if j.get("per_value"):   # v5: the values are hidden; chat talks only about things to try
        far_side_rule = ("Never name a value, the polygon or a focus to them; talk only about the things to try and "
                         "the activity itself.")
    elif far and replies < 2 and not mentioned_far:
        far_side_rule = (f"End with one short question asking whether any value on the far side of the polygon "
                         f"({', '.join(far)}) catches their interest, even though it isn't near their focus.")
    else:
        far_side_rule = "Don't ask about the far side of the polygon; respond to what they said."
    return fill(
        PROMPT_CHAT + PROMPT_CHAT_FORMAT,
        activity=j["activity"], aspect=j["aspect"], aspect_note=aspect_note(j), person_note=person_note(j), person_lead=person_note(j, lead=True), answer=j["answer"], current=j["current_vertex"],
        values_list=clusters_text(j, with_user_words=True),
        explored=", ".join(j["explored"]) or "none", starred=", ".join(j["starred"]) or "none",
        far=", ".join(far) or "none", checks_summary=checks_summary(j), moments_summary=moments_summary(j),
        queued=queued_text(j), denied=denied_text(j), transcript=transcript, far_side=far_side_rule,
    )


def clean_add(j: dict, raw, allowed_ops: tuple[str, ...] = CHAT_OPS) -> dict | None:
    """A move proposed by chat or by the close call, validated against the move rule. None if it's not usable
    or repeats a move the polygon already has."""
    mv = _clean_move(raw, next_move_id(j["moves"]), j["phases"])
    if not mv:
        return None
    if mv["op"] not in allowed_ops:
        mv["op"], mv["to"] = allowed_ops[0], None
    if not (mv["op"] == "substitute" and mv["targets"] == ASPECT_ID):
        mv["targets"] = None                         # chat and close can't modify what they do; the aspect is the one target
    if move_item_problems(mv, j["aspect"]) or op_problems(mv, j["moves"], allowed_ops):
        return None
    if any(same_name(mv["try"], m["try"]) for m in j["moves"]):
        return None
    return mv


def queue_from_update(j: dict, update: dict) -> list[dict]:
    """Turn a <polygon_update> block into queued changes on the open moment. Nothing is applied here.
    Validation now: names must exist, words non-empty, an add must be a move that passes the move rule, no
    duplicates of something already queued or denied this moment."""
    m = current_moment(j)
    if not m or not isinstance(update, dict):
        return []
    if j.get("per_value"):   # v5: stars, renames and focus moves would show a value's name; only a thing to try is queued
        update = {"add": update.get("add")} if update.get("add") else {}
    names = [c["name"] for c in j["clusters"]]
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
        q.setdefault("from", "chat")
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
        if n and word and not name_taken(j, word, except_cluster=n):
            push({"type": "rename", "value": n, "word": word, "reason": str(r.get("reason") or "").strip()})
    for a in update.get("add") or []:
        mv = clean_add(j, a)
        if not mv:
            continue
        if any(q["type"] == "add" and same_name(q["move"]["try"], mv["try"]) for q in m["queued"]):
            continue
        push({"type": "add", "name": short(mv["try"], 60), "move": mv, "reason": str(a.get("reason") or "").strip()})
    f = update.get("focus")
    if isinstance(f, dict):
        n = match_name(f.get("value"), names)
        if n and n != j["current_vertex"]:
            push({"type": "focus", "value": n, "reason": str(f.get("reason") or "").strip()})
    return out


def decide_queued(j: dict, qid: str, keep: bool, backend=None) -> dict | None:
    """Keep or deny a queued change. Kept changes wait for close, except 'focus' and 'reframe', which apply
    now (moving around the polygon, and what the goal is, are always the person's to do)."""
    m = current_moment(j)
    if not m:
        return None
    q = next((q for q in m["queued"] if q["id"] == qid), None)
    if not q or q["status"] != "pending":
        return q
    q["status"] = "kept" if keep else "denied"
    q["decided"] = now()
    if not keep:
        j["denied"].append({"type": q["type"], "value": q.get("value") or q.get("name") or q.get("to"), "moment": m["number"]})
        if q["type"] == "reframe":
            log_reframe(j, q, "denied")
    elif q["type"] == "focus":
        move_focus(j, q["value"], by_user=True)
        q["status"] = "applied"
    elif q["type"] == "reframe":
        apply_reframe(j, q, backend)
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


# ---- reframe: a queued change on the goal (spec v4 §6) -------------------------------------
REFRAME_BANNED = re.compile(r"\bnot\b|\binstead of\b|\bwrong\b|\bactually\b|\breally\b", re.I)
REFRAME_MAX_WORDS = 6


def reframe_problems(to: str, aspect: str, reason: str = "") -> list[str]:
    """Why a reframe can't be shown as proposed: the register is "try this for now", never a correction."""
    out = []
    to = (to or "").strip()
    if not to:
        out.append("to: empty")
    elif same_name(to, aspect):
        out.append("to: the same as the aspect")
    elif is_vague(to):
        out.append("to: a catch-all")
    elif len(to.split()) > REFRAME_MAX_WORDS:
        out.append("to: too long for a goal")
    if REFRAME_BANNED.search(to):
        out.append("to: reads as a correction")
    if reason and REFRAME_BANNED.search(reason):
        out.append("reason: reads as a correction")
    return out


def reframe_allowed(j: dict) -> tuple[bool, str]:
    """One pending at a time, and a denied reframe isn't re-proposed for REFRAME_COOLDOWN moments."""
    m = current_moment(j)
    number = m["number"] if m else len(j["moments"]) + 1
    for mm in j["moments"]:
        if any(q["type"] == "reframe" and q["status"] == "pending" for q in mm["queued"]):
            return False, "one is already pending"
    for r in j["reframes"]:
        if r["status"] == "denied" and r.get("decided_moment", r["moment"]) + REFRAME_COOLDOWN >= number:
            return False, f"one was denied in moment {r.get('decided_moment', r['moment'])}"
    return True, ""


def log_reframe(j: dict, q: dict, status: str, why: str = "") -> None:
    rec = next((r for r in j["reframes"] if r.get("qid") == q.get("id") and r.get("moment") == q.get("moment")), None)
    if rec is None:
        rec = {"qid": q.get("id"), "moment": q.get("moment"), "from_aspect": q.get("from_aspect"), "to": q.get("to"),
               "reason": q.get("reason"), "text": q.get("text"), "source": q.get("from"), "move": q.get("move_id"),
               "status": status, "time": now()}
        j["reframes"].append(rec)
    rec["status"] = status
    if why:
        rec["why"] = why
    if status in ("kept", "denied"):
        rec["decided"] = now()
        rec["decided_moment"] = current_moment(j)["number"] if current_moment(j) else q.get("moment")


def queue_reframe(j: dict, to: str, reason: str, source: str, move_id: str | None = None) -> dict | None:
    """Propose a reframe as a queued change on the open moment (shown under the cards). The code writes the
    sentence from REFRAME_TEXT and checks it; a bad `reason` is replaced by a neutral line, a bad `to` skips."""
    m = current_moment(j)
    if not m:
        return None
    to = (to or "").strip()
    reason = (reason or "").strip()
    ok, why = reframe_allowed(j)
    skip = {"id": None, "moment": m["number"], "from_aspect": j["aspect"], "to": to, "reason": reason, "text": "",
            "from": source, "move_id": move_id}
    if not ok:
        log_reframe(j, skip, "skipped", why)
        return None
    problems = reframe_problems(to, j["aspect"], reason)
    if any(p.startswith("reason") for p in problems):
        reason = f"It's one of the first things people who've done {j['activity']} for years would say."
        problems = [p for p in problems if not p.startswith("reason")]
    if problems:
        log_reframe(j, skip, "skipped", "; ".join(problems))
        print(f"  [warn] reframe to {to!r} not proposed: {'; '.join(problems)}", file=sys.stderr)
        return None
    text = (REFRAME_TEXT_HIDDEN if j.get("per_value") else REFRAME_TEXT).format(to=to, aspect=j["aspect"])
    q = {"id": f"q{len(m['queued']) + 1}", "type": "reframe", "to": to, "from_aspect": j["aspect"], "reason": reason,
         "text": text, "from": source, "move_id": move_id, "moment": m["number"], "status": "pending", "time": now()}
    m["queued"].append(q)
    log_reframe(j, q, "pending")
    return q


def propose_moment1_reframe(j: dict, backend=None) -> dict | None:
    """Spec v4 §6(a): if one of the first three moves is a substitute about the aspect, queue a reframe at once."""
    m = current_moment(j)
    if not m or m["number"] != 1:
        return None
    for mid in j["first"]:
        mv = move_by_id(j, mid)
        if mv and mv["op"] == "substitute" and mv["targets"] == ASPECT_ID:
            if not mv.get("to"):
                log_reframe(j, {"id": None, "moment": 1, "from_aspect": j["aspect"], "to": "", "reason": mv["why"], "from": "open",
                                "move_id": mid}, "skipped", "the move named nothing to work on instead")
                return None
            return queue_reframe(j, mv["to"], mv["why"], "open", mid)
    return None


def apply_reframe(j: dict, q: dict, backend=None) -> None:
    """A kept reframe: the aspect changes at once, the focus moves to the cluster nearest the new aspect (the
    moment's cards stay), the old aspect's cluster is marked "comes after". Nothing else moves until close."""
    m = current_moment(j)
    old_aspect, old_cluster = j["aspect"], j["aspect_cluster"]
    j["aspect"] = q["to"]
    name, cos, how = nearest_cluster(j, backend, q["to"])
    if not name:
        name, how = j["current_vertex"], "stay"
    nc = cluster_by_name(j, name)
    undeferred = bool(nc and nc.get("later"))   # the thing they work on now can't "come after"
    if undeferred:
        nc["later"] = False
        nc.pop("later_since", None)
    j["aspect_history"].append({"aspect": q["to"], "from": "reframe", "moment": m["number"] if m else None, "time": now(),
                                "cluster": name, "how": how, "qid": q["id"], "undeferred": undeferred})
    j["aspect_cluster"] = name
    if name != j["current_vertex"]:
        move_focus(j, name, by_user=True)
    if old_cluster and old_cluster != name:
        c = cluster_by_name(j, old_cluster)
        if c:
            c["later"] = True
            c["later_since"] = {"moment": m["number"] if m else None, "aspect": old_aspect}
    q["applied"] = {"focus_to": name, "later": old_cluster if old_cluster != name else None, "how": how,
                    "undeferred": name if undeferred else None}
    log_reframe(j, q, "kept")


# ---- closing a moment ---------------------------------------------------------------------
def _apply_star(j: dict, name: str) -> bool:
    if name in j["starred"]:
        return False
    j["starred"].append(name)
    return True


def name_taken(j: dict, word: str, except_cluster: str | None = None) -> bool:
    """Is `word` already another cluster's name, or the person's word for one? Two vertices with one label
    would make the focus bar ambiguous."""
    others = [c for c in j["clusters"] if c["name"] != except_cluster]
    return has_name(word, [c["name"] for c in others] + [c["user_name"] for c in others if c.get("user_name")])


def _apply_rename(j: dict, name: str, word: str) -> bool:
    c = cluster_by_name(j, name)
    if not c or not word or name_taken(j, word, except_cluster=c["name"]):
        return False
    c["user_name"] = word
    return True


def join_or_new(j: dict, backend, mv: dict) -> tuple[str | None, float]:
    """Does a new move belong to an existing cluster? It joins the nearest one when its centered cosine to the
    centroid is at least JOIN_THRESHOLD (spec v4 §7), else it becomes a new vertex. One embed() call over the
    polygon's moves plus the new one. Without embeddings (the claude backend) every add becomes a vertex."""
    res = cluster_centroids(j, backend, [move_text(j["activity"], mv)])
    if not res:
        return None, 0.0
    names, C, Q = res
    sims = C @ Q[0]
    i = int(np.argmax(sims))
    cos = float(sims[i])
    return (names[i] if cos >= JOIN_THRESHOLD else None), cos


def replaceable_vertex(j: dict, protected: set[str]) -> str | None:
    """When the polygon is full: the least-explored far-side vertex (never the focus, a starred or renamed
    cluster, the aspect's cluster, a "comes after" cluster, or this moment's cards)."""
    hops = hops_from(j["order"], j["current_vertex"])
    times_on_card = Counter(n for mm in j["moments"] for n in mm["cards"])

    def checked(n):
        c = cluster_by_name(j, n)
        return sum(1 for mid in c["moves"] if mid in j["checks"]) if c else 0

    for min_hops in (3, 2, 1):
        cands = [n for n in j["order"] if n not in protected and hops[n] >= min_hops]
        if cands:
            return min(cands, key=lambda n: (times_on_card[n], checked(n), -hops[n], -j["order"].index(n)))
    return None


def _apply_add(j: dict, backend, item: dict, protected: set[str], decision: tuple | None = None) -> dict | None:
    """Add a move: it joins the nearest cluster when it's close enough, otherwise it becomes a new vertex
    (replacing the least-explored far-side vertex when the polygon is full). item = {"move", "name"?, "inside"?,
    "find"?, "from"}. Returns what happened: {"joined": ...} or {"vertex": ...}, or {"dropped": "duplicate" | "full"}."""
    mv = dict(item["move"])
    if any(same_name(mv["try"], m["try"]) for m in j["moves"]):
        return {"dropped": "duplicate"}
    joined, cos = decision if decision is not None else join_or_new(j, backend, mv)
    if joined and not cluster_by_name(j, joined):
        joined = None
    mv["id"] = next_move_id(j["moves"])
    mv["rank"] = 3 + len(j["moves"])
    mv["state"] = "unchecked"
    mv["from"] = item.get("from", "chat")
    mv.setdefault("phase", "")
    if joined:
        c = cluster_by_name(j, joined)
        mv["cluster"] = c["id"]
        j["moves"].append(mv)
        c["moves"].append(mv["id"])
        if not move_by_id(j, c.get("current")):
            c["current"] = mv["id"]
        return {"joined": joined, "move": mv["id"], "cosine": round(cos, 3), "cluster": c["id"]}
    replaces = None
    if len(j["clusters"]) >= MAX_CLUSTERS:
        replaces = replaceable_vertex(j, protected)
        if not replaces:
            return {"dropped": "full"}
    used = [c["name"] for c in j["clusters"] if c["name"] != replaces]
    name = str(item.get("name") or "").strip()
    named = bool(name) and not (is_vague(name) or has_name(name, used) or TAG_WORDS.search(name))
    if not named:
        name = fallback_name([mv], used)   # a backstop; name_new_clusters() asks PROMPT NAME for the real one
    c = {"id": next_cluster_id(j), "name": name, "inside": str(item.get("inside") or "").strip(),
         "find": str(item.get("find") or "").strip(), "moves": [mv["id"]], "current": mv["id"], "later": False,
         "named": named}
    mv["cluster"] = c["id"]
    j["moves"].append(mv)
    if replaces:
        old = cluster_by_name(j, replaces)
        i = j["clusters"].index(old)
        j["retired"].append(dict(old, retired={"moment": len(j["moments"]), "replaced_by": c["id"]}))
        j["clusters"][i] = c
        j["order"][j["order"].index(replaces)] = name
        if replaces in j["explored"]:
            j["explored"].remove(replaces)
    else:
        j["clusters"].append(c)
        j["order"].append(name)
    return {"vertex": name, "replaces": replaces, "move": mv["id"], "cosine": round(cos, 3), "cluster": c["id"]}


def rename_cluster(j: dict, old: str, new: str) -> None:
    """Rename a cluster everywhere its name is stored: the order, the marks, the focus, the aspect's cluster, every
    moment's cards and per-card records, queued and denied changes."""
    c = next((x for x in j["clusters"] if x["name"] == old), None)
    if not c or old == new or not new:
        return
    c["name"] = new
    for key in ("order", "order_model", "order_embed", "explored", "starred"):
        if isinstance(j.get(key), list):
            j[key] = [new if n == old else n for n in j[key]]
    if j.get("current_vertex") == old:
        j["current_vertex"] = new
    if j.get("aspect_cluster") == old:
        j["aspect_cluster"] = new
    for h in j.get("aspect_history", []):
        if h.get("cluster") == old:
            h["cluster"] = new
    for mm in j["moments"]:
        mm["cards"] = [new if n == old else n for n in mm["cards"]]
        for key in ("card_moves", "reflections", "transfer", "looked"):
            if isinstance(mm.get(key), dict):
                mm[key] = {(new if n == old else n): v for n, v in mm[key].items()}
        for sw in mm.get("swaps", []):
            if sw.get("card") == old:
                sw["card"] = new
        for q in mm.get("queued", []):
            if q.get("value") == old:
                q["value"] = new
    for dn in j.get("denied", []):
        if dn.get("value") == old:
            dn["value"] = new


def name_new_clusters(j: dict, backend) -> dict[str, str]:
    """Vertices made from kept adds carry a backstop name (`named: False`) and no inside / find: one PROMPT NAME
    call over the whole polygon names them and fills any empty inside / find (existing names are kept, never
    changed). Returns {old name: new name} for what it renamed."""
    fresh = {c["id"] for c in j["clusters"] if c.get("named") is False}
    to_fill = {c["id"] for c in j["clusters"] if not c.get("inside") or not c.get("find")}
    if not fresh and not to_fill:
        return {}
    groups = [list(c["moves"]) for c in j["clusters"]]
    names = [None if c["id"] in fresh else c["name"] for c in j["clusters"]]
    try:
        res = run_prompt_name(backend, j["activity"], j["aspect"], j["example"], clustered_moves(j), groups, names=names,
                              aspect_group=None, with_message=False)
    except RuntimeError as e:
        print(f"  [warn] name: {e}", file=sys.stderr)
        return {}
    j["prompts"].setdefault("name", []).append(res["prompt"])
    j["raw"].setdefault("name", []).append(res["raw"])
    renames: dict[str, str] = {}
    for c, v in zip(j["clusters"], res["values"]):
        if c["id"] in fresh or c["id"] in to_fill:
            c["inside"] = c.get("inside") or v.get("inside", "")
            c["find"] = c.get("find") or v.get("find", "")
        if c["id"] in fresh:
            c["named"] = True
            old, new = c["name"], (v.get("name") or "").strip()
            if new and new != old and not has_name(new, [x["name"] for x in j["clusters"] if x is not c]):
                rename_cluster(j, old, new)
                renames[old] = new
    return renames


def consecutive_misses(j: dict, m: dict, name: str) -> int:
    """How many moments running (this one included) the same move on this card got transfer: no."""
    mid = m["card_moves"].get(name)
    if m.get("transfer", {}).get(name) is not False or not mid:
        return 0
    misses = 1
    for prev in reversed(j["moments"][:-1]):
        if name in prev["cards"] and prev.get("card_moves", {}).get(name) == mid and prev.get("transfer", {}).get(name) is False:
            misses += 1
        else:
            break
    return misses


def cards_to_advance(j: dict, m: dict) -> list[dict]:
    """Cards whose move got transfer: no MISSES_TO_ADVANCE moments running (spec v4 §7): the situation isn't
    coming up, so the card advances to the cluster's next move at close. A card change, not a vertex change."""
    out = []
    for n in m["cards"]:
        k = consecutive_misses(j, m, n)
        if k >= MISSES_TO_ADVANCE:
            out.append({"type": "advance", "value": n, "from_move": m["card_moves"][n], "misses": k})
    return out


def advance_card(j: dict, backend, a: dict) -> dict | None:
    """Move a cluster's pointer to its next move (generating one when the cluster is exhausted)."""
    c = cluster_by_name(j, a["value"])
    if not c:
        return None
    nm = next_move(j, c, exclude={a["from_move"]})
    generated = False
    if nm is None:
        try:
            nm = generate_more(j, backend, c)
        except RuntimeError as e:   # the model never answered PROMPT MORE with JSON: the pointer stays, misses keep counting
            print(f"  [warn] close: couldn't generate a next move for {a['value']} ({str(e).splitlines()[0] if str(e) else e})", file=sys.stderr)
            nm = None
        generated = nm is not None
    if nm is None:
        print(f"  [warn] close: nothing to advance {a['value']} to", file=sys.stderr)
        return None
    c["current"] = nm["id"]
    return dict(a, to_move=nm["id"], generated=generated, from_="transfer")


def close_cards_text(j: dict, m: dict) -> str:
    """The three cards for the close prompt: the move, the check, the transfer answer, the reflection. One
    triple-quoted field per card, the name alone on its line (the mock parses that)."""
    parts = []
    for i, n in enumerate(m["cards"]):
        mv = move_by_id(j, m["card_moves"].get(n)) or card_move(j, n) or {}
        ck = j["checks"].get(mv.get("id"), {}) if mv else {}
        done = move_by_id(j, ck.get("of")) if ck.get("of") else None   # a modifying move: the answer is the done move's
        if done:
            ck = j["checks"].get(done["id"], {})
        state = {"new": "hadn't thought of it", "known": "had thought of it but don't really do it",
                 "done": "already do it"}.get(ck.get("state"), "(not asked)")
        if ck.get("state") == "done" and ck.get("reflection_prior"):
            state += f' (what it\'s been like: "{short(ck["reflection_prior"], 120)}")'
        tq = transfer_question(mv)
        t = m.get("transfer", {}).get(n)
        transfer = "yes" if t is True else "no" if t is False else "(not answered)"
        label = (f"CARD {i + 1} (value: {m.get('value')}; \"{mv.get('title', '')}\")" if m.get("value")
                 else f"{'FOCUS' if i == 0 else 'NEXT TO IT'}: {n}")
        parts.append(
            f"{label}\n"
            + (f"  (They already do \"{short(done.get('try', ''), 80)}\"; the card then showed this instead, a way to do it differently.)\n" if done else "")
            + f"  On the card: when {mv.get('when', '')}; try {mv.get('try', '')}; why {mv.get('why', '')}\n"
            f"  Had they thought of this before? {state}\n"
            f"  {tq} {transfer}\n"
            f"  Their reflection: \"\"\"{m['reflections'].get(n, '(not written)')}\"\"\""
        )
    return "\n".join(parts) + "\n"


def close_moment(j: dict, backend) -> dict:
    """Close the open moment: one stateless call reads the reflections (with the transfer answers, the checks
    and the kept queue), then the code applies, in this order and within MAX_SLOT_CHANGES vertex changes: kept
    queued changes (oldest first), then the model's stars and adds; moves the focus (the person's own move
    wins over the model); names new vertices and re-orders if vertices changed; opens the next moment.
    Returns the closed moment."""
    m = current_moment(j)
    if not m:
        raise ValueError("no open moment")
    ok, _ = can_close(j)
    if not ok:
        raise ValueError("not enough reflections to close this moment")

    kept = [q for q in m["queued"] if q["status"] == "kept"]
    decisions = {q["id"]: join_or_new(j, backend, q["move"]) for q in kept if q["type"] == "add"}
    slots_from_kept = sum(1 for d in decisions.values() if d[0] is None)
    slots_left = max(0, MAX_SLOT_CHANGES - slots_from_kept)
    per_value = bool(j.get("per_value"))
    advances = [] if per_value else cards_to_advance(j, m)   # v5: each moment is a new set of specifics anyway
    moved = m["moved_by_user"] or j["current_vertex"] != m["current_vertex"]
    prompt = fill(
        PROMPT_CLOSE + PROMPT_CLOSE_FORMAT,
        activity=j["activity"], aspect=j["aspect"], aspect_note=aspect_note(j), person_note=person_note(j), person_lead=person_note(j, lead=True),
        cards_text=close_cards_text(j, m),
        values_list=clusters_text(j, with_user_words=True),
        starred=", ".join(j["starred"]) or "none", explored=", ".join(j["explored"]) or "none",
        focus_rule=(f"They moved their focus themselves during this moment, to {j['current_vertex']}; that stands."
                    if moved else "They haven't moved their focus during this moment."),
        kept=", ".join(describe_change(q) for q in kept) or "none",
        advanced_note=("".join(f"\nThe card for {a['value']} will show a different thing to try from now on: its "
                               f"moment didn't come up {a['misses']} moments running." for a in advances)),
        slots_left=slots_left,
        next_focus_instruction=("null (they chose their own focus)" if moved else
                                ("the value the next moment should be about: the one that would open up the most of "
                                 f"{j['activity']} for them now, judged from what they did and wrote. A value that is mostly "
                                 "a route to what they came in wanting, or that is a part they already take part in "
                                 "(something they named, or something the activity makes them do anyway), or that "
                                 "came easily, matters less now; one they haven't touched, that "
                                 "comes up often and is within reach at their level, matters more. Stay on this value only "
                                 "if their reflections show there is more there for them right now. Never a value marked "
                                 "\"comes after\"." if per_value else
                                 "the value on the polygon their reflections suggest they should look at next: "
                                 "usually one of the three they tried, or a neighbour of it, whichever their words "
                                 "point at; or null to stay where they are")),
        changed_instruction=("two or three sentences to them, in the second person and plain words, on what the next "
                             "things to try build on, quoting their own words where that's the reason. Don't name any "
                             "value, the polygon or a focus: they only ever see things to try." if per_value else
                             "two to four sentences to them, in the second person, saying what changes and why, quoting "
                             "their own words where that's the reason. Where a card's moment came up (or didn't), say so: "
                             "\"Focus moves to X: it's where a moment came up, and you wrote ...\". If nothing changes but "
                             "the focus, say that."),
        hidden_rule=("\nThe values are for you; in \"changed\" and \"note\", never name one." if per_value else ""),
    )
    data, raw = ask_json(backend, prompt, "close", 3000)
    if not isinstance(data, dict):
        data = {}

    applied: list[dict] = []
    slots_used = 0
    protected = {j["current_vertex"], j["aspect_cluster"], *j["starred"], *m["cards"],
                 *[c["name"] for c in j["clusters"] if c.get("user_name") or c.get("later")],
                 *[q["value"] for q in m["queued"] if q["status"] in ("pending", "kept") and q.get("value")],   # an open or kept decision
                 *[d[0] for d in decisions.values() if d[0]]}                                                     # where a kept add will join

    # 1. kept queued changes, oldest first
    for q in kept:
        if q["type"] == "star" and _apply_star(j, q["value"]):
            applied.append({"type": "star", "value": q["value"], "from": "chat"})
            protected.add(q["value"])
        elif q["type"] == "rename":
            if not _apply_rename(j, q["value"], q["word"]):
                q["status"], q["why"] = "dropped", "another value already goes by that word"
                continue
            applied.append({"type": "rename", "value": q["value"], "word": q["word"], "from": "chat"})
            protected.add(q["value"])
        elif q["type"] == "add":
            d = decisions.get(q["id"]) or (None, 0.0)
            joins = bool(d[0]) and cluster_by_name(j, d[0]) is not None   # the target may have gone earlier in this loop
            if not joins and slots_used >= MAX_SLOT_CHANGES:
                q["status"] = "rolled"  # only a vertex-bound add waits for a slot: a join is not a vertex change
                continue
            res = _apply_add(j, backend, {"move": q["move"], "from": "chat"}, protected, decision=d if joins else (None, d[1]))
            if res.get("dropped") == "full":      # nothing replaceable: it rolls over rather than vanishing
                q["status"], q["why"] = "rolled", "the polygon is full and everything on it is protected"
                continue
            if res.get("dropped") == "duplicate":
                q["status"], q["why"] = "dropped", "already on the polygon"
                applied.append({"type": "add", "from": "chat", "name": q.get("name", ""), "dropped": "duplicate"})
                continue
            if res.get("vertex"):
                slots_used += 1
                protected.add(res["vertex"])
            if res.get("joined"):
                protected.add(res["joined"])
            applied.append({"type": "add", "from": "chat", "name": q.get("name", ""), **res})
        if q["status"] == "kept":
            q["status"] = "applied"

    # 2. the model's reading of the reflections
    names = [c["name"] for c in j["clusters"]]
    for s in data.get("star") or []:
        n = match_name(s, names)
        if n and _apply_star(j, n):
            applied.append({"type": "star", "value": n, "from": "reflections"})
        if n:
            protected.add(n)
    for a in (data.get("add") or []):
        mv = clean_add(j, a) if isinstance(a, dict) else None
        if not mv:
            continue
        d = join_or_new(j, backend, mv)
        joins = bool(d[0]) and cluster_by_name(j, d[0]) is not None
        if not joins and slots_used >= MAX_SLOT_CHANGES:
            continue   # no slot left for a new vertex; a later add may still join a cluster
        res = _apply_add(j, backend, {"move": mv, "name": a.get("name"), "inside": a.get("inside"), "find": a.get("find"),
                                      "from": "reflections"}, protected, decision=d if joins else (None, d[1]))
        if res and not res.get("dropped"):
            if res.get("vertex"):
                slots_used += 1
                protected.add(res["vertex"])
            if res.get("joined"):
                protected.add(res["joined"])
            applied.append({"type": "add", "from": "reflections", "name": short(mv["try"], 60), **res})

    # 3. the focus: the person's move stands; otherwise the model's suggestion (never a "comes after" cluster)
    if not moved:
        nf = match_name(data.get("next_focus"), [c["name"] for c in j["clusters"]])
        c = cluster_by_name(j, nf)
        if nf and nf != j["current_vertex"] and c and not c.get("later"):
            move_focus(j, nf, by_user=False)
            applied.append({"type": "focus", "value": nf, "from": "reflections"})

    # 4. cards whose moment didn't come up twice running advance to the cluster's next move
    for a in advances:
        done = advance_card(j, backend, a)
        if done:
            done.pop("from_", None)
            applied.append(dict(done, **{"from": "transfer"}))

    # 5. new vertices get their names (and what was applied follows the rename); the polygon is re-ordered
    if any(a.get("vertex") for a in applied):
        renames = name_new_clusters(j, backend)
        for a in applied:
            for key in ("vertex", "joined", "value"):
                if a.get(key) in renames:
                    a[key] = renames[a[key]]
        reorder(j, backend)

    # 6. a reframe the close call proposes is queued into the next moment (spec v4 §6(b))
    rf = data.get("reframe")

    # roll pending (undecided) queued changes over to the next moment, as still pending; one whose value is gone is stale
    rolled = []
    for q in m["queued"]:
        if q["status"] not in ("pending", "rolled"):
            continue
        if q.get("value") and not cluster_by_name(j, q["value"]):
            q["status"], q["why"] = "stale", "the value it named is no longer on the polygon"
            continue
        rolled.append(dict(q, status="pending"))
        q["status"] = "rolled"

    m["closed"] = now()
    m["applied"] = applied
    m["changed"] = str(data.get("changed") or "").strip() or (
        "The next three things build on what you wrote." if per_value else _changed_text(applied))
    code_decided = [] if per_value else [a for a in applied if a["type"] in ("add", "advance")]   # outcomes the model couldn't know
    if data.get("changed") and code_decided:
        extra = _changed_text(code_decided)
        if extra not in m["changed"]:
            m["changed"] += " " + extra
    m["note"] = str(data.get("note") or "").strip()
    level = str(data.get("level") or "").strip()
    if level and level.lower() not in ("null", "none") and level != (j.get("person") or {}).get("level"):
        j.setdefault("person", {})["level"] = level        # v5: the level guess moves only when a reflection shows it
        j.setdefault("level_history", []).append({"moment": m["number"], "level": level, "from": "close", "time": now()})
    m["prompt"] = prompt
    m["raw"] = raw

    if per_value:
        top_up_value(j, backend, cluster_by_name(j, j["current_vertex"]))
    nxt = start_moment(j, changed=m["changed"], note=m["note"])
    if per_value:
        expand_cards(j, backend, nxt)
    for q in rolled:
        q["id"] = f"q{len(nxt['queued']) + 1}"
        q["from"] = "rolled"
        nxt["queued"].append(q)
    if isinstance(rf, dict) and rf.get("to"):
        queue_reframe(j, str(rf.get("to") or ""), str(rf.get("reason") or ""), "close")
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
        elif a["type"] == "add" and a.get("dropped"):
            parts.append(f"“{a.get('name', 'the thing you described')}” is already on the polygon.")
        elif a["type"] == "add" and a.get("joined"):
            parts.append(f"“{a.get('name', 'the thing you described')}” joins {a['joined']}.")
        elif a["type"] == "add":
            parts.append(f"{a.get('vertex')} is a new value on the polygon"
                         + (f", in place of {a['replaces']}." if a.get("replaces") else "."))
        elif a["type"] == "rename":
            parts.append(f"{a['value']} is now called “{a['word']}”.")
        elif a["type"] == "advance":
            parts.append(f"{a['value']} shows a different thing to try now; the last one's moment didn't come up twice running.")
    return " ".join(parts)


def reorder(j: dict, backend) -> None:
    """Re-order the polygon after its vertices changed: the cycle over centroids when the backend can embed
    (one call over every move on the polygon), otherwise one small model call."""
    names = [c["name"] for c in j["clusters"]]
    current = j["current_vertex"]
    res = order_clusters(j, backend) if j.get("order_mode") == "embed" else None
    if res:
        order, score = res
        j["order"], j["order_embed"] = order, list(order)
        j["similarity"]["embed_order"] = round(score, 4)
    else:
        prompt = fill(PROMPT_REORDER + PROMPT_REORDER_FORMAT, activity=j["activity"], n_values=len(names),
                      values_list=clusters_text(j, names=names))
        try:
            raw = strip_thinking(backend.complete(prompt, step="reorder", max_tokens=1500))
        except RuntimeError as e:   # the model call failed: keep the order as it is (a new vertex is already on its end)
            print(f"  [warn] reorder: {str(e).splitlines()[0] if str(e) else e}; keeping the current order", file=sys.stderr)
            raw = ""
        try:
            layout = parse_json(tag(raw, "polygon") or raw)
        except (ValueError, json.JSONDecodeError):
            layout = {}
        j["order"] = repair_order((layout.get("order") if isinstance(layout, dict) else None) or j["order"], names)
        j["order_model"] = list(j["order"])
    if current not in j["order"]:
        j["current_vertex"] = j["order"][0]


# =============================================================================
# SAVING, LOADING, RENDERING TO MARKDOWN
# =============================================================================
def check_line(j: dict, mv: dict | None) -> str:
    """The check's answer for a move, in the page's words; empty when unanswered."""
    ck = j["checks"].get((mv or {}).get("id")) or {}
    if ck.get("of"):   # a modifying move: the answer that put it there is the done move's
        ck = j["checks"].get(ck["of"]) or ck
    if not ck.get("state") or ck["state"] not in CHECK_LABELS:
        return ""
    s = f"*Thought of this before?* {CHECK_LABELS[ck['state']]}"
    if ck["state"] == "done" and ck.get("reflection_prior"):
        s += f" · *What it's been like:* {ck['reflection_prior']}"
    return s


def try_lines(text: str) -> list[str]:
    """A "try" as its steps (v5: it may be 2-3 short steps, on separate lines or numbered inline); one item if it's one."""
    t = str(text or "").strip()
    parts = re.split(r"\n+|(?:^|\s)(?=\d[.)]\s)", t)
    steps = [re.sub(r"^\s*(?:\d[.)]|[-*•])\s*", "", x).strip() for x in parts]
    steps = [x for x in steps if x]
    return steps if len(steps) > 1 else [t]


def move_lines(mv: dict) -> list[str]:
    steps = try_lines(mv["try"])
    tr = ("**Try**\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(steps, 1))) if len(steps) > 1 else f"**Try** {mv['try']}"
    return [f"**When** {mv['when']}", tr, f"**Why** {mv['why']}"]


def card_title(mv: dict | None) -> str:
    """v5: a card's heading: the write-up's title, else the action's short name, else the start of its try."""
    mv = mv or {}
    return ((mv.get("detail") or {}).get("title") or mv.get("title") or short(mv.get("try", ""), 50)).strip()


def detail_lines(mv: dict) -> list[str]:
    """v5: a card written up the way the 10/24 ChatGPT reply was; falls back to when / try / why."""
    d = mv.get("detail")
    if not d:
        return move_lines(mv)
    out = []
    if d.get("builds_on"):
        out.append(f"*{d['builds_on']}*")
    scene = d.get("scene") or d.get("situation") or []
    if scene:
        first, rest = scene[0], scene[1:]
        block = "**The situation**\n\n" + first + ("\n\n" + "\n".join(f"- {x}" for x in rest) if rest else "")
        if d.get("normally"):
            block += "\n\n" + d["normally"]
        out.append(block)
    block = "**What to try**\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(d["steps"], 1))
    called = d.get("called") or (f"This is called a {d['term']['name']}: {d['term']['means']}" if (d.get("term") or {}).get("means") else "")
    if called:
        block += "\n\n" + called
    if d.get("enough"):
        block += "\n\n" + d["enough"]
    out.append(block)
    block = "**Why it works**\n" + "\n".join(f"- {x}" for x in d["why"])
    if d.get("key"):
        block += f"\n\n**{d['key']}**"
    out.append(block)
    return out


def words_so_far(j: dict) -> list[dict]:
    """v5: every name a card has given so far ({"name", "means"}), oldest first, for the page's "Words so far"."""
    out, seen = [], set()
    for m in j["moments"]:
        for mid in m.get("shown", []):
            mv = move_by_id(j, mid) or {}
            d = mv.get("detail") or {}
            called = d.get("called") or (f"This is called a {d['term']['name']}: {d['term']['means']}" if (d.get("term") or {}).get("means") else "")
            name = called_name(called) or (mv.get("term") if called else "")
            if name and name.lower() not in seen:
                seen.add(name.lower())
                out.append({"name": name, "means": called})
    return out


def detail_more_lines(mv: dict) -> list[str]:
    d = mv.get("detail") or {}
    out = []
    if d.get("experiment"):
        out.append("**What to experiment with**\n" + "\n".join(f"- {x}" for x in d["experiment"]))
    if d.get("watch"):
        out.append(f"**One thing to watch.** {d['watch']}")
    return out


def card_markdown(j: dict, name: str, heading: str, with_reflection: bool = True) -> str:
    c = cluster_by_name(j, name)
    mv = card_move(j, name)
    if c is None and j.get("per_value"):   # v5: a slot card; no value name anywhere
        m = current_moment(j)
        out = [f"**{heading} · {card_title(mv)}**"]
        if mv:
            of = (j["checks"].get(mv["id"]) or {}).get("of")
            done = move_by_id(j, of) if of else None
            if done:
                out.append(f"✓ *You already do:* {card_title(done)}")
            out += detail_lines(mv) + detail_more_lines(mv)
            line = check_line(j, mv)
            if line:
                out.append(line)
        if with_reflection and m and name in m["cards"]:
            t = m.get("transfer", {}).get(name)
            out.append(f"*{transfer_question(mv)}* {'Yes' if t is True else 'No' if t is False else '(not answered yet)'}")
            r = m["reflections"].get(name)
            out.append(f"*Your reflection:* {r}" if r else "*Your reflection:* (after you've tried this, reflect on what happened)")
        return "\n\n".join(out)
    star = " ★" if name in j["starred"] else ""
    title = display_name(c) + (f" (was: {c['name']})" if c.get("user_name") else "")
    out = [f"**{heading} · {title}{star}**" + (" · comes after" if c.get("later") else "")]
    m = current_moment(j)
    if mv:
        of = (j["checks"].get(mv["id"]) or {}).get("of")   # a modifying move points at the move they already do
        done = move_by_id(j, of) if of else None
        if done:
            out.append(f"✓ *You already do:* {done['try']}")
        out += move_lines(mv)
        line = check_line(j, mv)
        if line:
            out.append(line)
        if not with_reflection:
            a = move_by_id(j, mv.get("after"))
            if a:
                out.append(f"*Comes after:* {short(a['try'], 70)}")
    if c.get("find"):
        out.append(f"*{c['find']}*")
    if with_reflection and m and name in m["cards"]:
        for mid in m.get("looked", {}).get(name, []):
            more = move_by_id(j, mid)
            if more:
                out.append("*Look closer:* " + " · ".join(move_lines(more)) + ((" · " + check_line(j, more)) if check_line(j, more) else ""))
        t = m.get("transfer", {}).get(name)
        out.append(f"*{transfer_question(mv)}* {'Yes' if t is True else 'No' if t is False else '(not answered yet)'}")
        r = m["reflections"].get(name)
        out.append(f"*Your reflection:* {r}" if r else "*Your reflection:* (after you've tried this, reflect on what happened)")
    return "\n\n".join(out)


def cards_markdown(j: dict) -> str:
    """The focus card, the two neighbours, and the two further around, as Markdown."""
    m = current_moment(j)
    cards = m["cards"] if m else moment_cards(j)
    if j.get("per_value"):
        return "\n\n---\n\n".join(card_markdown(j, n, f"Try {i}") for i, n in enumerate(cards, 1))
    parts = [card_markdown(j, cards[0], "Your focus"),
             card_markdown(j, cards[1], "Next to you"), card_markdown(j, cards[2], "Next to you")]
    for n in moment_fold(j, m):
        parts.append(card_markdown(j, n, "Further around", with_reflection=False))
    return "\n\n---\n\n".join(parts)


def queued_markdown(j: dict) -> str:
    """Queued changes waiting for a keep / deny (shown under the cards; chat shows its own under the reply)."""
    m = current_moment(j)
    if not m:
        return ""
    lines = []
    for q in m["queued"]:
        if q["status"] != "pending":
            continue
        text = q.get("text") or describe_change(q)
        reason = f" — {q['reason']}" if q.get("reason") else ""
        lines.append(f"- **[{q['id']}]** {text}{reason}")
    return ("**Queued for you to keep or deny**\n\n" + "\n".join(lines)) if lines else ""


def moments_markdown(j: dict) -> str:
    parts = []
    for m in j["moments"]:
        state = "open" if m["closed"] is None else f"closed {m['closed'][:10]}"
        parts.append(f"### Moment {m['number']} · {state} · focus {m['current_vertex']}"
                     + (" (hidden from them)" if m.get("value") else ""))
        if m.get("changed"):
            parts.append(m["changed"])
        for n in m["cards"]:
            mv = move_by_id(j, m.get("card_moves", {}).get(n))
            r = m["reflections"].get(n)
            t = m.get("transfer", {}).get(n)
            if r or t is not None:
                bits = [f"**{n}**" + (f" ({short(mv['try'], 60)})" if mv else "")]
                if t is not None:
                    bits.append(f"a moment came up: {'yes' if t else 'no'}")
                if r:
                    bits.append(r)
                parts.append("- " + " · ".join(bits))
        if m.get("note"):
            parts.append(f"*{m['note']}*")
    return "\n\n".join(parts)


def journal_markdown(j: dict) -> str:
    m = current_moment(j)
    for_now = " (for now)" if aspect_note(j) else ""
    head = f"# {j['activity']} · {j['aspect']}{for_now} · Moment {m['number'] if m else len(j['moments'])}"
    message = "" if j.get("per_value") else j["message"]   # v5: the message talks about values; it stays in journal.json
    return "\n\n".join(x for x in [head, cards_markdown(j), queued_markdown(j), message, "## Moments", moments_markdown(j)] if x)


def save_journal(j: dict) -> Path:
    """Redraw the polygon and write journal.md + journal.json. Called after every change."""
    d = Path(j["dir"])
    d.mkdir(parents=True, exist_ok=True)
    j["updated"] = now()
    img = d / "polygon.png"
    draw_polygon(j["clusters"], j["order"], j["current_vertex"], img,
                 explored=set(j["explored"]), starred=set(j["starred"]), done=done_clusters(j),
                 later={c["name"] for c in j["clusters"] if c.get("later")})
    (d / "journal.md").write_text(journal_markdown(j), encoding="utf-8")
    (d / "journal.json").write_text(json.dumps(j, indent=2, ensure_ascii=False), encoding="utf-8")
    return img


def journal_version(j: dict) -> int:
    try:
        return int(j.get("version") or 3)
    except (TypeError, ValueError):
        return 3


def load_journal(path: str | Path) -> dict:
    """Reopen a saved journal (journal.json or its folder) so the moments can continue. A v3 journal loads
    (the eval reads it) but the app refuses to open it: its values aren't moves."""
    path = Path(path)
    if path.is_dir():
        path = path / "journal.json"
    j = json.loads(path.read_text(encoding="utf-8"))
    j["dir"] = str(path.parent)
    for key, default in (("explored", []), ("starred", []), ("moments", []), ("chat", []), ("denied", []),
                         ("moves", []), ("clusters", []), ("retired", []), ("phases", []), ("first", []),
                         ("checks", {}), ("reframes", []), ("aspect_history", []), ("prompts", {}), ("raw", {}),
                         ("person", {}), ("level_history", [])):
        j.setdefault(key, default)
    j.setdefault("aspect_cluster", j.get("current_vertex", ""))
    for c in j["clusters"]:
        c.setdefault("named", True)
    for m in j["moments"]:
        for key, default in (("card_moves", {}), ("shown", []), ("looked", {}), ("swaps", []), ("transfer", {}),
                             ("reflections", {}), ("queued", []), ("applied", []), ("moved_by_user", False), ("closed", None)):
            m.setdefault(key, default)
    for mid, ck in j["checks"].items():  # the move's state mirrors its check
        mv = move_by_id(j, mid)
        if mv and ck.get("state") in STATES:
            mv["state"] = ck["state"]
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
            if not isinstance(j, dict):
                raise TypeError("journal.json is not an object")
            version = journal_version(j)
            m = j["moments"][-1] if j.get("moments") else None
            if m is None:
                raise KeyError("no moments")
            if version < 4:
                state = f"made with v{version}; can't be opened here"
            elif m and m.get("closed") is None:
                k = len(reflected_cards(m))
                state = f"Moment {m['number']} · open since {m['opened'][:10]} · {k} of {REFLECTIONS_RECOMMENDED} reflections"
            else:
                state = "no open moment"
        except (OSError, json.JSONDecodeError, AttributeError, KeyError, TypeError, IndexError):
            continue   # not a journal this picker can read: the same as unparseable JSON
        found.append({"dir": str(p), "slug": p.name, "activity": j.get("activity", p.name), "aspect": j.get("aspect", ""),
                      "state": state, "updated": str(j.get("updated") or ""), "version": version})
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


def draw_polygon(clusters: list[dict], order: list[str], current: str, path: Path,
                 explored=(), starred=(), done=(), later=()) -> None:
    """One vertex per cluster; neighbours are the most similar; the focus is rotated to the top.
    explored: vertices the person has had on a card (drawn with a ring).
    starred: vertices the person said resonate (★). done: vertices holding a move they already do (✓).
    later: the old goal after a kept reframe ("comes after")."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly

    explored, starred, done, later = set(explored), set(starred), set(done), set(later)
    by_name = {c["name"]: c for c in clusters}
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
    if n >= 3:
        wedge = [pts[-1], pts[0], pts[1], (0, 0)]
        ax.add_patch(Poly(wedge, closed=True, facecolor=RAMP[1], alpha=0.14, edgecolor="none", zorder=2))
        for k in (1, n - 1):  # edges out from the focus to the two adjacent values
            ax.annotate("", xy=pts[k], xytext=pts[0], zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=RAMP[1], lw=2.2, mutation_scale=16,
                                        shrinkA=10, shrinkB=12))
    if n >= 5:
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
        label = ("★ " if name in starred else "") + display_name(by_name[name]) + (" ✓" if name in done else "")
        label = textwrap.fill(label, 18)
        if name in later:
            label += "\n(comes after)"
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


CLI_HELP = """
Keep going. Type a message to chat, or:
  /check <card> = haven't|have|do [= what it's been like]   have you thought of this before? (do it first)
  /reflect <card> = <text>    write your reflection on one of this moment's three cards
  /transfer <card> = yes|no   did a moment come up to try what's on the card?
  /look [card]                look closer: the next thing to try in that part (default: your focus)
  /close                      close this moment (after at least two reflections)
  /focus <value>              move around the polygon yourself
  /keep <id>  /deny <id>      decide a queued change        /cards   /moments   /quit
"""


def chat_loop(j: dict, backend, open_images: bool) -> None:
    """A tiny terminal version of the website's interactions, for testing without Streamlit."""
    print(CLI_HELP)
    q_md = queued_markdown(j)
    if q_md:
        show_markdown(q_md)
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        names = [c["name"] for c in j["clusters"]]
        m = current_moment(j)
        if line in ("/quit", "/q", "/exit"):
            return
        if line == "/cards":
            show_markdown(cards_markdown(j))
            if queued_markdown(j):
                show_markdown(queued_markdown(j))
        elif line == "/moments":
            show_markdown(moments_markdown(j))
        elif line.startswith("/check "):
            if "=" not in line:
                print("  usage: /check <card> = haven't|have|do [= what it's been like]")
                continue
            parts = [p.strip() for p in line[7:].split("=", 2)]
            try:
                card = match_name(parts[0], m["cards"]) if m else None
                if not card:
                    raise ValueError(f"{parts[0]!r} is not one of this moment's cards")
                mv = card_move(j, card)
                if (j["checks"].get(mv["id"]) or {}).get("of"):
                    raise ValueError("this card shows a way to do differently what you already do; its question is answered")
                ck = check_move(j, mv["id"], parts[1])
                if ck["state"] == "done":
                    prior = parts[2] if len(parts) > 2 else input(f"  {PRIOR_QUESTION}\n  > ").strip()
                    new = set_reflection_prior(j, mv["id"], prior, backend)
                    if new:
                        print("  noted. The card now shows a way to do it differently:")
                        show_markdown("\n\n".join(move_lines(new)))
                    else:
                        print("  noted; nothing came back for this one, so the card stays as it is")
                else:
                    print(f"  noted ({CHECK_LABELS[ck['state']]})")
            except (ValueError, RuntimeError) as e:
                print(f"  {e}")
        elif line.startswith("/reflect "):
            if "=" not in line:
                print("  usage: /reflect <card> = <text>")
                continue
            value, text = line[9:].split("=", 1)
            try:
                set_reflection(j, value.strip(), text)
                print(f"  reflection saved ({reflections_done(j)} of {REFLECTIONS_RECOMMENDED}); cards: {', '.join(m['cards'])}")
            except ValueError as e:
                print(f"  {e}")
        elif line.startswith("/transfer "):
            if "=" not in line:
                print("  usage: /transfer <card> = yes|no")
                continue
            value, ans = line[10:].split("=", 1)
            a = ans.strip().lower()
            if a not in ("yes", "y", "no", "n"):
                print("  usage: /transfer <card> = yes|no")
                continue
            try:
                set_transfer(j, value.strip(), a in ("yes", "y"))
                print(f"  noted ({reflections_done(j)} of {REFLECTIONS_RECOMMENDED} reflected on)")
            except ValueError as e:
                print(f"  {e}")
        elif line == "/look" or line.startswith("/look "):
            try:
                mv = look_closer(j, backend, line[5:].strip() or None)
                show_markdown("\n\n".join(move_lines(mv)))
            except (ValueError, RuntimeError) as e:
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
            try:
                closed = close_moment(j, backend)
            except (ValueError, RuntimeError) as e:
                print(f"  {e}")
                continue
            print(f"\n  Moment {closed['number']} closed. {closed['changed']}\n")
            if closed.get("note"):
                print(f"  {closed['note']}\n")
            show_markdown(cards_markdown(j))
            if queued_markdown(j):
                show_markdown(queued_markdown(j))
        elif line.startswith("/focus "):
            try:
                n = move_focus(j, line[7:])
                print(f"  focus is now {n}")
            except ValueError as e:
                print(f"  {e}; values: {', '.join(names)}")
        elif line.startswith("/keep ") or line.startswith("/deny "):
            q = decide_queued(j, line[6:].strip(), keep=line.startswith("/keep"), backend=backend)
            if q:
                print(f"  {q['id']} {q['status']}: {describe_change(q)}")
                if q["type"] == "reframe" and q["status"] == "applied":
                    print(f"  working on {j['aspect']} for now; focus is {j['current_vertex']}")
            else:
                print("  no such queued change")
        else:
            reply, queued = chat_turn(j, backend, line)
            show_markdown(reply)
            for q in queued:
                print(f"  [queued {q['id']}: {describe_change(q)} — {q.get('reason', '')}]  /keep {q['id']} or /deny {q['id']}")
        if open_images:
            open_file(Path(j["dir"]) / "polygon.png")


def main() -> None:
    ap = argparse.ArgumentParser(description="Dialectical activity value search (v5: v4 + who you are)")
    ap.add_argument("--backend", choices=["claude", "local", "mock"], default=os.getenv("LLM_BACKEND", "claude"))
    ap.add_argument("--model", help="model for the participant-facing steps (and hidden steps unless --hidden-model)")
    ap.add_argument("--hidden-model", help="optional cheaper/faster model for the hidden steps")
    ap.add_argument("--embed-model", help="embedding model on the local server (default: nomic-embed-text)")
    ap.add_argument("--order", choices=["auto", "embed", "model"], default=os.getenv("ORDER_MODE", "auto"),
                    help="how to cluster and order the polygon: embeddings when available (auto/embed) or the model")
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
        if journal_version(j) < 4:
            print(f"\n{args.journal} was made with v{journal_version(j)} of the app and can't be reopened here; "
                  f"open it in the v3 folder.\n")
            return
        found = [f for f in list_journals(args.out) if f["dir"] == j["dir"]]
        print(f"\nReopened {j['activity']} · {j['aspect']} · {found[0]['state'] if found else ''}\n")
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
        person = read_person(hidden_llm, answer, activity, aspect)
        if person["questions"]:
            qa = [{"q": q, "a": (input(f"\n{q}\n> ") if not args.answer else "").strip()} for q in person["questions"]]
            person = read_person(hidden_llm, answer, activity, aspect, qa)
            person["questions"] = [x["q"] for x in qa]
        print("\nThinking about what else this activity might hold for you…", flush=True)
        j = open_journal(args.backend, final_llm, hidden_llm, answer, activity, aspect, args.out, args.order, person=person)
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
# Everything here is templated on the two words read back out of the prompt, so the mock knows no activity
# (spec v4 §10, §12). The anchors the parsers rely on are noted next to each prompt.
_MOCK_PHASES = ["before you start", "in the thick of it", "the lull between", "after"]

# 22 moves in eight families with distinct vocabulary, so the bag-of-words clustering separates them:
# (id, when, try, why, kind, who, phase, op, targets, after, to)
_MOCK_MOVES = [
    ("m01", "When you're about to go for {aspect}", "Go for {aspect} only when someone else is already placed to pick up whatever comes off it.",
     "Done alone it's a coin flip; with someone placed for what comes next, a miss still turns into something.", "do", "the group", 1, "condition", "aspect", None, None),
    ("m02", "When you feel you have to get {aspect} right every time", "You don't have to get {aspect} right every time, only when the moment is clean; let the rest go by.",
     "People who've done this a long time pass up most of their chances at it, and the ones they take are the ones that were there.", "be", "solo", 1, "loosen", "aspect", None, None),
    ("m03", "When your first instinct is {aspect}", "Do less of {aspect} for now and more of the small thing just before it: getting to the right spot early.",
     "The spot comes first; {aspect} from a bad spot is work for nothing.", "do", "solo", 1, "substitute", "aspect", None, "getting to the right spot early"),
    ("m04", "When you don't have the main part in your hands", "Look for the empty space and drift into that space before anyone asks you to.",
     "Space is what the whole thing runs on; whoever reads the space first gets the easy moments.", "notice", "the group", 1, "extend", None, None, None),
    ("m05", "When everyone crowds into the same space", "Step away to the far side and hold your space there, even if it feels like leaving.",
     "Spreading out stretches whatever is against you and opens the middle for someone else.", "do", "the group", 1, "extend", None, None, None),
    ("m06", "In the pause before things start again", "Count where everyone is standing and where the space is about to open.",
     "The pause is when the next shape is decided; beginners look at the thing instead of the people.", "notice", "the group", 2, "extend", None, None, None),
    ("m07", "When a friend gets stuck", "Put yourself between your friend and what's in their way, and hold still until your friend has gone past.",
     "Two people acting together beat one person doing the hard thing; this is the oldest trade there is.", "do", "one other", 1, "extend", None, None, None),
    ("m08", "When a friend sets up to help you", "Go the way your friend has opened, close to them, instead of around.",
     "Help only works if you use it; brushing past close to your friend is what makes it count.", "do", "one other", 1, "extend", None, "m07", None),
    ("m09", "When you give something up to a friend", "Hand it to your friend and then move; the moment after you give it is when you're most open.",
     "The handoff is the beginning of your next move, not the end of your last one.", "do", "one other", 1, "extend", None, None, None),
    ("m10", "When you see something coming that the others can't", "Call it out loud with one word, early, and keep calling the word.",
     "A word in time is worth more than a correction after; people who do this talk constantly and nobody minds.", "say", "the group", 1, "extend", None, None, None),
    ("m11", "When you hear the regulars in {activity} use a word you don't know", "Ask what the word means at the next break and use the word yourself the next time it fits.",
     "The words are how the thing is passed on; speaking them is half of belonging.", "say", "the group", 2, "name", None, None, None),
    ("m12", "When you're about to come in behind someone", "Say their name out loud first so they hear the word and know where you are.",
     "Hearing a name behind you changes what you do without looking; silence makes everyone slower.", "say", "one other", 1, "extend", None, None, None),
    ("m13", "When you're up against someone", "Watch the middle of the one you're against, not their hands or feet.",
     "Hands and feet lie; the middle goes where the person goes.", "notice", "the other side", 1, "extend", None, None, None),
    ("m14", "When the one you're against leaves their spot", "Stay roughly where you'd be useful rather than following the one you're against everywhere.",
     "Following everywhere leaves you a step behind; holding the useful spot means they come to you.", "do", "the other side", 1, "extend", None, None, None),
    ("m15", "When the one you're against is faster than you", "Make them come through you rather than chasing the one you're against down.",
     "Being in the way is cheaper than catching up, and it tires them, not you.", "do", "the other side", 1, "extend", None, None, None),
    ("m16", "When everything feels rushed", "Slow your own pace down on purpose for a stretch and see who follows the pace.",
     "Whoever sets the pace is in charge; beginners take the pace they're given.", "do", "the group", 1, "extend", None, None, None),
    ("m17", "When there's a lull in the pace", "Use the lull to breathe and look around rather than to fill it.",
     "The lulls are where the people who've done this longest do their thinking.", "notice", "solo", 2, "extend", None, None, None),
    ("m18", "When you make a mistake in front of everyone", "Say 'my bad' once and move on; don't explain the mistake.",
     "Everyone misses; the ones who dwell on a mistake drag the group down with them.", "be", "the group", 1, "extend", None, None, None),
    ("m19", "When someone newer than you makes a mistake", "Say nothing about the mistake and give them the next chance anyway.",
     "How the regulars treat beginners is why beginners come back, and you were one last month.", "be", "the group", 1, "extend", None, None, None),
    ("m20", "When you can tell it's going badly", "Keep doing the small things properly until the very end, mistake or not.",
     "People remember how you were when it was going badly, and so will you.", "be", "solo", 1, "extend", None, None, None),
    ("m21", "The moment something ends", "Move straight to the next thing after the end without stopping to see what happened.",
     "The best moments come right after something finishes, before anyone has settled.", "do", "solo", 3, "extend", None, None, None),
    ("m22", "When a session of {activity} ends", "Stay for the five minutes after the end and listen to what the regulars say about it.",
     "The talk afterward is where what happened gets named; it's as much a part of it as the doing.", "be", "the group", 3, "extend", None, None, None),
]


def _two_words(prompt: str, pattern_a: str, pattern_b: str, default=("this activity", "the basics")) -> tuple[str, str]:
    a = re.search(pattern_a, prompt, flags=re.S)
    b = re.search(pattern_b, prompt, flags=re.S)
    return (a.group(1).strip() if a else default[0]), (b.group(1).strip() if b else default[1])


def _mock_extract(prompt: str) -> str:
    """Read the activity and the aspect out of the person's answer (quoted in EXTRACT_PROMPT)."""
    m = re.search(r'"""(.*?)"""', prompt, flags=re.S)
    answer = (m.group(1) if m else "").strip().rstrip(".!")
    parts = re.split(r"\s*[,;]\s+|\s+and\s+", answer, maxsplit=1)
    head = parts[0]
    activity = re.sub(r"^(?:i'?m |i've |i |i have |i am |we're |we )?(?:just |recently |newly )?"
                      r"(?:getting (?:back )?into|started(?: doing| playing| learning)?|starting|learning|playing|doing|taking up|"
                      r"trying|exploring|new to|picked up|been (?:doing|playing|going to))\s+", "", head, flags=re.I).strip()
    activity = re.sub(r"\s+(?:again|recently|lately|a lot)$", "", activity, flags=re.I)
    tail = parts[1] if len(parts) > 1 else ""
    aspect = ""
    for pat in (r"(?:get better at|better at)\s+(.+)$", r"improve(?: my| at)?\s+(.+)$", r"work on\s+(.+)$",
                r"want(?:ed)? to (?:be able to )?(.+)$", r"want(?:ed)?\s+(.+)$"):
        mm = re.search(pat, tail or answer, flags=re.I)
        if mm:
            aspect = mm.group(1).strip()
            break
    return json.dumps({"activity": activity or None, "aspect": aspect or None})


def _mock_example(prompt: str) -> str:
    activity, aspect = _two_words(prompt, r"the activity of (.+?) that might", r"the one aspect of (.+?) within")
    return (f"If that person focuses too hard on {aspect}, they will miss out on things like the parts of {activity} "
            f"that only show up when nobody is keeping score, and the people they do it with.")


def _mock_person(prompt: str) -> str:
    """PROMPT PERSON on the mock: a short answer gets two short questions; with answers (or a long answer) it's enough.
    What they already do is the aspect plus anything they answered, so the p-id targets path runs."""
    m = re.search(r'Their answer:\n"""(.*?)"""', prompt, flags=re.S)
    answer = (m.group(1) if m else "").strip()
    aspect = (re.search(r"only talks about (.+?) is usually new", prompt) or [None, "it"])[1]
    answered = re.findall(r"^A: (.+)$", prompt, flags=re.M)
    answered = [a for a in answered if a.strip() and a.strip() != "(skipped)"]
    enough = bool(re.search(r"^They also answered:", prompt, flags=re.M)) or len(answer.split()) >= 30
    return json.dumps({"level": "probably new to it", "evidence": answer[:60], "does": [aspect] + answered[:2],
                       "defaults": ["take the turn when it comes round"], "idle": ["when the turn is someone else's"],
                       "context": answered[0] if answered else "", "enough": enough,
                       "questions": [] if enough else ["How long have you been doing it, and how often?",
                                                       "Who do you usually do it with?"]})


def _mock_moves(prompt: str) -> str:
    """22 moves templated on the two words in PROMPT MOVES. The substitute about the aspect is among `first`
    when the person's answer says 'get better at', so the reframe path is exercised."""
    activity, aspect = _two_words(prompt, r"You have done (.+?) for years", r"cares only about (.+?)\. In their own words")
    m = re.search(r'In their own words: """(.*?)"""', prompt, flags=re.S)
    answer = (m.group(1) if m else "").lower()
    moves = []
    for mid, when, try_, why, kind, who, ph, op, targets, after, to in _MOCK_MOVES:
        moves.append({"id": mid, "when": when.format(aspect=aspect, activity=activity), "try": try_.format(aspect=aspect, activity=activity),
                      "why": why.format(aspect=aspect, activity=activity), "kind": kind, "who": who, "phase": _MOCK_PHASES[ph],
                      "op": op, "targets": targets, "after": after, "to": to})
    first = ["m03", "m04", "m10"] if "get better at" in answer else ["m04", "m10", "m18"]
    if '"values": [{"name"' in prompt:   # v5: PROMPT MOVES VALUES, the same moves under eight values of three
        extra = [("m23", "When the pace drops and nobody moves", "Be the one who starts it again: ask for it, or move first.",
                  "Somebody has to restart things; it's usually the person who noticed the lull.", "do", "the group", 1),
                 ("m24", "When it's over and people start drifting off", "Thank the one you were up against by name.",
                  "The people you're up against are why there's anything to do at all; regulars know each other's names.", "be", "the other side", 3)]
        for mid, when, try_, why, kind, who, ph in extra:
            moves.append({"id": mid, "when": when, "try": try_, "why": why, "kind": kind, "who": who,
                          "phase": _MOCK_PHASES[ph], "op": "extend", "targets": None, "after": None, "to": None})
        by_id = {mv["id"]: mv for mv in moves}
        names = [aspect[:1].upper() + aspect[1:], "Space", "Helping a friend", "Calling it", "The other side", "Pace",
                 "How you carry yourself", "After it ends"]
        ids = [["m01", "m02", "m03"], ["m04", "m05", "m06"], ["m07", "m08", "m09"], ["m10", "m11", "m12"],
               ["m13", "m14", "m15"], ["m16", "m17", "m23"], ["m18", "m19", "m20"], ["m21", "m22", "m24"]]
        tags = {names[0]: "goal", "Space": "gap", "Helping a friend": "gap", "Calling it": "gap", "The other side": "already",
                "Pace": "other", "How you carry yourself": "other", "After it ends": "other"}
        values = []
        for name, group in zip(names, ids):
            vm = []
            for mid in group:
                mv = dict(by_id[mid])
                mv["title"] = " ".join(mv["try"].split()[:4]).rstrip(",.;:")
                mv["term"] = {"m07": "the wall", "m10": "the call", "m09": "the hand-on"}.get(mid, "")
                if len(mv["when"].split()) < WHEN_MIN_WORDS:   # a moment, not a category
                    mv["when"] = mv["when"].rstrip(".") + ", with the others close by and the next turn about to start"
                vm.append(mv)
            for mv in vm:
                mv["for_whom"] = "other" if mv["id"] in ("m05", "m07", "m08", "m09", "m19") else "self"
            values.append({"name": name, "for_them": tags[name], "moves": vm})
        first = ["m05", "m07", "m10"]   # two things to do, one for someone else, all from gap values
        return json.dumps({"phases": _MOCK_PHASES, "values": values, "first": first})
    return json.dumps({"phases": _MOCK_PHASES, "moves": moves, "first": first})


def _mock_expand(prompt: str) -> str:
    """v5 PROMPT EXPAND on the mock: each card written up from its own when / try / why, so it knows no activity."""
    cards = []
    for mid, title, term, when, try_, why in re.findall(r'^- id (\S+): "(.*?)" \| term (.*?) \| when (.*?) \| try (.*?) \| why (.*?)$', prompt, flags=re.M):
        term = "" if term == "(none given)" else term
        cards.append({"id": mid, "title": title,
                      "called": f"This is called {term}: when you {try_[:1].lower() + try_[1:].rstrip('.')}." if term else "", "builds_on": "You already know the moment this comes up in.",
                      "scene": ["Imagine you're in the middle of it with two others.", when.rstrip(".") + ".",
                                "The one beside you is closest; the other is across from you."],
                      "normally": "Normally, you might wait to see what the one beside you does.",
                      "steps": ["Wait for that moment.", try_, "Watch what the others do next."],
                      "enough": "You don't need it to work for this to be useful.", "why": [why],
                      "key": "You're acting on the moment instead of waiting for it.",
                      "experiment": ["Try it when the other one is closer instead.", "Try it a beat earlier than feels natural."],
                      "watch": ""})
    return json.dumps({"cards": cards})


_GENERIC = {"someone", "anyone", "everyone", "something", "anything", "nothing", "else", "about", "before", "after",
            "into", "only", "out", "off", "one", "next", "move", "moment", "thing", "things", "then", "even",
            "yourself", "feels", "feel", "right", "every", "time", "whatever", "comes", "come", "all", "most", "let",
            "don", "get", "give", "ask", "say", "stay", "make", "keep", "use", "hold", "step", "look", "watch", "count",
            "slow", "put", "hand", "call", "see", "know", "way", "rather", "where", "than", "what", "who", "how", "very",
            "own", "more", "less", "small", "just", "there", "their", "them", "they", "you", "your", "the", "and",
            "doing", "done", "already", "placed", "properly", "straight", "anyway", "roughly", "really", "through", "until"}


def _mock_group_name(try_lines: list[str], banned: set[str], used: list[str]) -> str:
    words = Counter(w for t in try_lines for w in content_words(t) if w not in banned and w not in VAGUE_WORDS and w not in _GENERIC)
    for w, _ in words.most_common():
        if not has_name(w.capitalize(), used):
            return w.capitalize()
    return fallback_name([{"try": t} for t in try_lines], used)


def _mock_name(prompt: str) -> str:
    """Name each GROUP by the most common content word in its try lines (a group that already has a name keeps
    it); without GROUP headers (the model grouped nothing yet), group the flat list in consecutive chunks."""
    aspect, activity = _two_words(prompt, r"for the group about (.+?) itself, my friend's own word", r"the name people who do (.+?) would give")
    banned = set(content_words(activity + " " + aspect))
    lines = re.findall(r'^- (m\d+): when "(.*?)" · try "(.*?)" · why "(.*?)"$', prompt, flags=re.M)
    heads = re.findall(r'^GROUP (\d+)(?:: "(.*?)"| \((.*?)\))?$', prompt, flags=re.M)
    groups: list[list[tuple[str, str]]] = []
    names: list[str | None] = []
    if heads:
        current = None
        for raw in prompt.splitlines():
            h = re.match(r'^GROUP (\d+)(?:: "(.*?)"| \((.*?)\))?$', raw)
            if h:
                current = []
                groups.append(current)
                about = re.search(r"it is about (.+)$", h.group(3) or "")
                names.append(h.group(2) or (about.group(1)[:1].upper() + about.group(1)[1:] if about else None))
                continue
            mm = re.match(r'^- (m\d+): when "(.*?)" · try "(.*?)" · why "(.*?)"$', raw)
            if mm and current is not None:
                current.append((mm.group(1), mm.group(3)))
    else:
        km = re.search(r"grouped into (\d+) values", prompt) or re.search(r"Group them into (\d+) values", prompt)
        k = int(km.group(1)) if km else cluster_count(len(lines))
        size = max(1, math.ceil(len(lines) / k))
        items = [(mid, t) for mid, _w, t, _y in lines]
        groups = [items[i:i + size] for i in range(0, len(items), size)]
        names = [None] * len(groups)
    values, used = [], [n for n in names if n]
    for i, g in enumerate(groups):
        name = names[i] or _mock_group_name([t for _, t in g], banned, used)
        used.append(name)
        values.append({"group": i + 1, "name": name,
                       "inside": f"what you attend to when {name.lower()} is what's in play in {activity}",
                       "find": f"People who've done {activity} for years often say {name.lower()} is where it started to feel like theirs.",
                       "moves": [mid for mid, _ in g]})
    order = list(range(1, len(groups) + 1))
    cv = next((i + 1 for i, g in enumerate(groups) if any(aspect.lower() in t.lower() for _, t in g)), 1)
    msg = (f"## Your goal, done well\n\n{aspect[:1].upper() + aspect[1:]} is a real and worthwhile goal in {activity}. "
           f"Built slowly, in the situations where it comes up rather than apart from them, it stays yours.\n\n"
           f"## Why there's more here\n\nThe people who stay with {activity} for years tend to love several things about it at "
           f"once, and most of them are already in the room the next time you do it. None of them wait on {aspect}.")
    return "<polygon>\n" + json.dumps({"values": values, "order": order, "current_vertex": cv}) + f"\n</polygon>\n<message>\n{msg}\n</message>"


def _mock_more(prompt: str) -> str:
    value, _ = _two_words(prompt, r"polygon of values: (.+?)\. ", r"$^")
    seen = re.search(r"They have already seen these things to try there: (.*)", prompt)
    k = len(re.findall(r'"[^"]+"', seen.group(1))) if seen else 0
    beat = ["one beat", "two beats", "a breath", "a moment", "half a beat", "a little", "a step", "a second"][k % 8]
    return json.dumps({"when": f"When you find yourself drifting out of {value.lower()}",
                       "try": f"Stay in it {beat} longer than feels natural and see what the others do with the room you leave.",
                       "why": "Most of what there is to see here shows up a moment after you'd normally have moved on.",
                       "kind": "notice", "who": "the group", "phase": _MOCK_PHASES[1], "op": "extend"})


def _mock_modify(prompt: str) -> str:
    """A condition built from the done move's `when` line (spec v4 §12)."""
    a = re.search(r"^  when: ([^\n]+)$", prompt, flags=re.M)
    b = re.search(r"^  who: ([^\n]+)$", prompt, flags=re.M)
    when = a.group(1).strip() if a else "When it comes up"
    who = b.group(1).strip() if b else "solo"
    return json.dumps({"when": f"{when.rstrip('.')}, and you can see who it's for",
                       "try": "Do it only then; the rest of the time, let it pass and watch what the others do with it.",
                       "why": "Doing it on cue is what separates the people who've done this for years from the ones who do it everywhere.",
                       "kind": "do", "who": who.strip(), "phase": _MOCK_PHASES[1], "op": "condition"})


def _mock_chat(prompt: str) -> str:
    """Pick a templated chat reply from what the person just said (the last "Them:" line in the prompt)."""
    activity, aspect = _two_words(prompt, r"getting into (.+?)\. They started out wanting to get better at ",
                                  r"They started out wanting to get better at (.+?)\.")
    names = re.findall(r"^\d+\. (.+?): ", prompt, flags=re.M)
    focus_m = re.search(r"Their focus right now is (.+?)\.", prompt)
    focus = focus_m.group(1) if focus_m else (names[0] if names else "")
    others = [n for n in names if n != focus] or names
    far_m = re.search(r"On the far side of the polygon from their focus: (.+?)\.", prompt)
    far = far_m.group(1) if far_m else "the far side"
    them = re.findall(r"^Them: (.*)$", prompt, flags=re.M)
    last = (them[-1] if them else "").lower()
    second = others[0] if others else focus
    third = others[1] if len(others) > 1 else second
    if "teach" in last:
        return (f"That's a thing to try of its own: the moment someone newer asks how you did something in {activity}. "
                f"It isn't on your polygon. I've queued it for the end of this moment; keep it or deny it below.\n"
                "<polygon_update>\n" + json.dumps({"add": [{
                    "when": "When someone newer asks how you did a thing",
                    "try": "Walk them through it once, slowly, in the words you'd use for yourself.",
                    "why": "Explaining it is how it becomes yours; the people who've done this longest learned most from the beginners who asked them.",
                    "kind": "say", "who": "one other", "op": "extend",
                    "reason": "you said the best part was teaching someone"}]}) + "\n</polygon_update>")
    if "resonat" in last:
        return (f"Then that's one to keep. If what you liked was {second.lower()}, you've found something that doesn't wait on "
                f"{aspect}. I've queued a mark on {second} for the end of this moment.\n"
                "<polygon_update>\n" + json.dumps({"star": [{"value": second, "reason": f"you said {second.lower()} resonates"}]}) + "\n</polygon_update>")
    if "focus on" in last:
        return (f"You can move there whenever you like; I've queued it, and if you keep it the focus moves now.\n"
                "<polygon_update>\n" + json.dumps({"focus": {"value": third, "reason": f"you said you want to focus on {third.lower()}"}}) + "\n</polygon_update>")
    if "call it" in last:
        return (f"That's a better word for it than mine. I've queued the rename for the end of this moment.\n"
                "<polygon_update>\n" + json.dumps({"rename": [{"value": second, "word": "the quiet part", "reason": "you call it the quiet part"}]}) + "\n</polygon_update>")
    if "once i'm good" in last or "once i am good" in last or "when i'm good" in last:
        return (f"Fair. A counterexample from {activity}: the people enjoying it most on an ordinary evening are usually "
                f"the ones nowhere near good at {aspect} yet. Enjoying it and being good at it don't seem to arrive in that "
                f"order. What would a session where {aspect} went badly and you still liked it look like?")
    return (f"The people who get the most out of {activity} are usually the ones still there five minutes after it ends. "
            f"Next time, stay for those five minutes and see who talks to you. "
            f"Does anything on the far side of the polygon, like {far}, catch your interest even though it's nowhere near {focus.lower()}?")


def _mock_close(prompt: str) -> str:
    """Read the reflections out of the prompt: star what was liked, move the focus if the model may, propose a
    reframe when a reflection says 'work on X for now'."""
    refl = re.findall(r'^(FOCUS|NEXT TO IT): (.+?)\n.*?Their reflection: """(.*?)"""', prompt, flags=re.M | re.S)
    if not refl and re.search(r"^CARD 1 \(value: ", prompt, flags=re.M):   # v5: one value per moment
        cards = re.findall(r'^CARD \d+ \(value: (.+?); .*?Their reflection: """(.*?)"""', prompt, flags=re.M | re.S)
        listed = re.findall(r"^\d+\. (.+?): ", prompt, flags=re.M)
        explored = re.search(r"Explored so far: (.*?)\.\n", prompt)
        seen = [x.strip() for x in explored.group(1).split(",")] if explored else []
        nxt = next((n for n in listed if n not in seen and "(comes after)" not in n), None)
        star = [cards[0][0]] if any(re.search(r"\b(liked|loved|resonat\w*|more of)\b", t, re.I) for _, t in cards) else []
        reframe = None
        for _, text in cards:
            rm = re.search(r"work on (.+?) for now", text, re.I)
            if rm:
                reframe = {"to": rm.group(1).strip(), "reason": "you said you'd rather work on it for now"}
                break
        return json.dumps({"next_focus": None if "null (they chose" in prompt else nxt, "star": star, "add": [],
                           "reframe": reframe, "changed": "The next three things build on what you wrote last time.",
                           "note": "What you wrote is mostly about what happened around you, not about you."})
    aspect_m = re.search(r"wanting to get better at (.+?)(?:\)| \(for now)", prompt)
    aspect = aspect_m.group(1) if aspect_m else "it"
    star = [name for _, name, text in refl if re.search(r"\b(liked|loved|resonat\w*|more of)\b", text, re.I)]
    may_move = "null (they chose their own focus)" not in prompt
    next_focus = None
    if may_move:
        best = max(refl, key=lambda r: len(r[2]), default=None)
        if best and best[0] == "NEXT TO IT":
            next_focus = best[1]
    reframe = None
    for _, _, text in refl:
        rm = re.search(r"work on (.+?) for now", text, re.I)
        if rm:
            reframe = {"to": rm.group(1).strip(), "reason": "you said you'd rather work on it for now"}
            break
    return json.dumps({
        "next_focus": next_focus, "star": star, "add": [], "reframe": reframe,
        "changed": (f"Your focus moves to {next_focus}: it's where you had the most to say about what came up. "
                    if next_focus else "Your focus stays where it is. ") + (
                    f"{', '.join(star)} now counts as something that resonates." if star else "Nothing else changes."),
        "note": (f"Your reflections point at what happens around {aspect} more than at {aspect} itself. "
                 f"Keep an eye on what the others do in the moment just before it."),
    })


def _mock_reorder(prompt: str) -> str:
    names = re.findall(r"^\d+\. (.+?): ", prompt, flags=re.M)
    return "<polygon>\n" + json.dumps({"order": names}) + "\n</polygon>"


def _mock_first(prompt: str) -> str:
    """PROMPT FIRST on the mock: the ids marked 'nothing to do here yet' that are things to do, one for someone else first."""
    ids = re.findall(r"^  - (m\d+): .*?\| (\w+), (for someone else|for themselves)$", prompt, flags=re.M)
    gap_block = re.findall(r"^(.+?) \(nothing to do here yet\):\n((?:  - .*\n?)+)", prompt, flags=re.M)
    gap_ids = {i for _, block in gap_block for i in re.findall(r"^  - (m\d+):", block, flags=re.M)}
    other = [i for i, k, w in ids if i in gap_ids and k == "do" and w == "for someone else"]
    mine = [i for i, k, w in ids if i in gap_ids and k == "do" and w == "for themselves"]
    rest = [i for i, k, w in ids if i in gap_ids]
    out = []
    for i in other[:1] + mine + other[1:] + rest:
        if i not in out:
            out.append(i)
    return json.dumps({"first": out[:3], "why": "These three give them something to do in the moment they wait through now."})


MOCK_REPLIES = {
    "person": _mock_person,
    "first": _mock_first,
    "extract": _mock_extract,
    "example": _mock_example,
    "moves": _mock_moves,
    "name": _mock_name,
    "more": _mock_more,
    "modify": _mock_modify,
    "chat": _mock_chat,
    "close": _mock_close,
    "expand": _mock_expand,
    "reorder": _mock_reorder,
}


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nbye")
