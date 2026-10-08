"""
Author: Claude
Date: 10/6/26

Prototype of Dialectical activity value search

What the participant sees: the opening question, then the final message + polygon image.
What they don't see: four hidden model calls, run in order, each one a fresh, stateless
request with no shared chat history (so each is effectively its own "agent"):

  hidden 0  EXTRACT   answer        -> activity, aspect
  hidden 1  PROMPT 1  activity, aspect -> example            (saved as the variable `example`)
  hidden 2  PROMPT 2  activity, aspect -> values (10-12)
  hidden 3  PROMPT 3  activity, aspect, example, values -> polygon order + message
  then      draw the polygon locally, show the message, save the run to runs/

Run:
  python value_search.py                    # Claude via the `claude` command (your own subscription; personal testing only)
  python value_search.py --backend local    # local Qwen (Ollama / LM Studio / any OpenAI-compatible server)
  python value_search.py --backend mock     # no model at all; canned replies, for testing the flow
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
# Your bracketed placeholders ({the activity}, {that one aspect}, {an activity}, ...)
# are all mapped to two variables:
#     {activity}  e.g. "bouldering", "playing the guitar"
#     {aspect}    e.g. "grip strength", "fingerpicking speed"
# The hidden EXTRACT step returns both as phrases that already fit the slots
# ("get better at {aspect} in {activity}"), which is what keeps the grammar right
# for any answer without rewriting your sentences.
#
# Placeholders that the MODEL is meant to fill in (like "[other aspects of ...]")
# are in square brackets so Python leaves them alone.
#
# The *_FORMAT blocks are appended after your prompt text. They only tell the model
# how to package its answer so the code can read it; your wording is unchanged
# apart from two typo fixes (focues -> focuses, inconceved -> unconceived).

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

PROMPT_2_FORMAT = """

Output format (my code reads your reply, so follow it exactly): return only a JSON array of 10-12 objects and no other text. Include {aspect} itself (or the value closest to it) as one of the items.
[{"name": "a 2-4 word label for the value", "description": "one brief sentence describing the value", "relation": "one or two sentences on how it relates to {activity}"}]"""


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
Your response, written directly to my friend in the second person (I'll pass it along), in Markdown, covering in this order:
1. how to pursue getting better at {aspect} with a long-term view;
2. the benefits of a broader conception of value in {activity};
3. concrete things to try or think about, starting with the two values next to theirs on the polygon and then moving further around it;
4. a short description of where they are on the polygon right now and how they can expand from there.
</message>"""


# =============================================================================
# MODEL BACKENDS - each .complete() is one independent, stateless call
# =============================================================================
class ClaudeCodeBackend:
    """Sends each prompt through the `claude` command (Claude Code), which uses the Claude
    subscription you're logged into, not an API key. For testing on your own laptop only:
    Anthropic doesn't allow serving other people through a personal plan.
    """

    def __init__(self, model: str):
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


class LocalBackend:
    """Any OpenAI-compatible local server.
    Ollama: http://localhost:11434/v1   LM Studio: http://localhost:1234/v1
    """

    def __init__(self, model: str, base_url: str):
        from openai import OpenAI  # pip install openai (only used as a client for the local server)

        self.client = OpenAI(base_url=base_url, api_key=os.getenv("LOCAL_API_KEY", "not-needed"))
        self.model = model

    def complete(self, prompt: str, step: str = "", max_tokens: int = 4000) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
            reasoning_effort="none",  # turn off Qwen3's "thinking", which made each step take minutes
        )
        return resp.choices[0].message.content or ""


class MockBackend:
    """Canned replies so you can test the flow and the drawing without a model."""

    def __init__(self, *_, **__):
        self.model = "mock"

    def complete(self, prompt: str, step: str = "", max_tokens: int = 0) -> str:
        return MOCK_REPLIES[step]


def make_backend(kind: str, model: str | None):
    if kind == "claude":
        return ClaudeCodeBackend(model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"))
    if kind == "local":
        return LocalBackend(
            model or os.getenv("LOCAL_MODEL", "qwen3:8b"),
            os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1"),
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
    key = str(s).lower().strip()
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


# =============================================================================
# THE PIPELINE
# =============================================================================
def extract(backend, answer: str) -> tuple[str | None, str | None]:
    data, _ = ask_json(backend, fill(EXTRACT_PROMPT, question=OPENING_QUESTION, answer=answer), "extract", 500)
    return data.get("activity"), data.get("aspect")


def run_prompt_1(backend, activity: str, aspect: str) -> tuple[str, str]:
    prompt = fill(PROMPT_1_EXAMPLE + PROMPT_1_FORMAT, activity=activity, aspect=aspect)
    raw = backend.complete(prompt, step="example", max_tokens=1000)
    return tidy_example(raw), prompt


def run_prompt_2(backend, activity: str, aspect: str) -> tuple[list[dict], str]:
    prompt = fill(PROMPT_2_VALUES + PROMPT_2_FORMAT, activity=activity, aspect=aspect)
    data, _ = ask_json(backend, prompt, "values", 4000)
    values, seen = [], set()
    for v in data if isinstance(data, list) else []:
        if isinstance(v, dict) and v.get("name") and v["name"].lower() not in seen:
            seen.add(v["name"].lower())
            values.append({"name": v["name"].strip(), "description": v.get("description", ""),
                           "relation": v.get("relation", "")})
    if len(values) < 3:
        raise RuntimeError("prompt 2 returned too few values to make a polygon")
    if not 10 <= len(values) <= 12:
        print(f"  [warn] prompt 2 returned {len(values)} values (asked for 10-12)", file=sys.stderr)
    return values, prompt


def run_prompt_3(backend, activity, aspect, example, values) -> tuple[dict, str, str]:
    values_list = "\n".join(
        f"{i}. {v['name']}: {v['description']} {v['relation']}".strip() for i, v in enumerate(values, 1)
    )
    prompt = fill(PROMPT_3_POLYGON + PROMPT_3_FORMAT, activity=activity, aspect=aspect, example=example,
                  n_values=len(values), values_list=values_list)
    raw = strip_thinking(backend.complete(prompt, step="polygon", max_tokens=8000))

    poly = re.search(r"<polygon>(.*?)</polygon>", raw, flags=re.S)
    msg = re.search(r"<message>(.*?)(?:</message>|$)", raw, flags=re.S)
    try:
        layout = parse_json(poly.group(1)) if poly else parse_json(raw)
    except (ValueError, json.JSONDecodeError):
        print("  [warn] polygon: couldn't parse layout; using prompt-2 order", file=sys.stderr)
        layout = {}
    message = msg.group(1).strip() if msg else re.sub(r"<polygon>.*?</polygon>", "", raw, flags=re.S).strip()

    names = [v["name"] for v in values]
    order = repair_order(layout.get("order"), names)
    current = (match_name(layout.get("current_vertex", ""), names)
               or match_name(aspect, names) or order[0])
    return {"order": order, "current_vertex": current, "message": message}, prompt, raw


# =============================================================================
# DRAWING
# =============================================================================
# ordinal blue ramp: darker = closer to where they are now
INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
RAMP = {0: "#104281", 1: "#2a78d6", 2: "#6da7ec"}
FAR = "#b9b8b2"


def draw_polygon(values: list[dict], order: list[str], current: str, activity: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly

    by_name = {v["name"]: v for v in values}
    n = len(order)
    i0 = order.index(current)
    ring = order[i0:] + order[:i0]  # rotate so "you are here" sits at the top
    angles = [math.pi / 2 - 2 * math.pi * k / n for k in range(n)]
    pts = [(math.cos(a), math.sin(a)) for a in angles]
    hops = [min(k, n - k) for k in range(n)]  # steps around the polygon from the current value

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
    for k in (1, n - 1):  # edges out from where they are, to the two adjacent values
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
        ax.scatter([x], [y], s=size, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
        lx, ly = 1.17 * x, 1.17 * y
        ha = "left" if x > 0.2 else "right" if x < -0.2 else "center"
        va = "bottom" if y > 0.85 else "top" if y < -0.85 else "center"
        label = textwrap.fill(name, 18)
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=11.5 if h <= 1 else 10.5,
                fontweight="bold" if h == 0 else "normal", color=INK if h <= 2 else INK_2, zorder=5)
    ax.text(0, 1.39, "you are here", ha="center", va="bottom", fontsize=10, color=RAMP[0], style="italic")

    fig.text(0.03, 0.95, f"Values in {activity}", fontsize=19, fontweight="bold", color=INK)
    fig.text(0.03, 0.915, "Neighbouring vertices are the most similar values. Start with the two next to you, then keep going around.",
             fontsize=11, color=INK_2)

    # side panel: what each highlighted vertex means
    def block(y, heading, name, color, width=58):
        v = by_name[name]
        side.scatter([0.015], [y - 0.012], s=90, color=color, transform=side.transAxes, clip_on=False)
        side.text(0.05, y, f"{heading}  ·  {name}", transform=side.transAxes, fontsize=12,
                  fontweight="bold", color=INK, va="top")
        body = textwrap.fill(f"{v['description']} {v['relation']}".strip(), width)
        side.text(0.05, y - 0.045, body, transform=side.transAxes, fontsize=10, color=INK_2, va="top",
                  linespacing=1.35)
        return y - 0.075 - 0.032 * body.count("\n") - 0.04

    y = 0.98
    y = block(y, "You are here", ring[0], RAMP[0])
    y = block(y, "Explore next", ring[1], RAMP[1])
    y = block(y, "Explore next", ring[-1], RAMP[1])
    further = [ring[2], ring[-2]] if n > 4 else []
    if further and y > 0.08:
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


def show_message(md: str) -> None:
    try:
        from rich.console import Console
        from rich.markdown import Markdown

        Console().print(Markdown(md))
    except ImportError:
        print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description="Dialectical activity value search (rough sketch)")
    ap.add_argument("--backend", choices=["claude", "local", "mock"], default=os.getenv("LLM_BACKEND", "claude"))
    ap.add_argument("--model", help="model for the final, user-facing step (and hidden steps unless --hidden-model)")
    ap.add_argument("--hidden-model", help="optional cheaper/faster model for the hidden steps")
    ap.add_argument("--answer", help="skip the interactive question and use this answer")
    ap.add_argument("--out", default="runs", help="folder to save each run in")
    ap.add_argument("--no-open", action="store_true", help="don't open the polygon image automatically")
    args = ap.parse_args()

    final_llm = make_backend(args.backend, args.model)
    hidden_llm = make_backend(args.backend, args.hidden_model) if args.hidden_model else final_llm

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
    message, img = run_search(args.backend, final_llm, hidden_llm, answer, activity, aspect, args.out)

    print()
    show_message(message)
    print(f"\nPolygon saved to {img}")
    if not args.no_open:
        open_file(img)


def run_search(backend_name, final_llm, hidden_llm, answer, activity, aspect, out="runs") -> tuple[str, Path]:
    """Hidden steps 1-3, then draw the polygon and save the run folder.
    Shared by the terminal version (main above) and the website (app.py).
    Returns (message, path to polygon.png)."""
    # ---- hidden 1: prompt 1 -> example (kept as a variable for prompt 3) ----------
    example, p1 = run_prompt_1(hidden_llm, activity, aspect)

    # ---- hidden 2: prompt 2 -> 10-12 values -----------------------------------------
    values, p2 = run_prompt_2(hidden_llm, activity, aspect)

    # ---- hidden 3: prompt 3 -> polygon order + message to the participant ---------
    result, p3, raw3 = run_prompt_3(final_llm, activity, aspect, example, values)

    # ---- draw + save ------------------------------------------------------------------
    run_dir = Path(out) / f"{datetime.now():%Y%m%d-%H%M%S}-{slugify(activity)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    img = run_dir / "polygon.png"
    draw_polygon(values, result["order"], result["current_vertex"], activity, img)
    (run_dir / "message.md").write_text(result["message"], encoding="utf-8")
    (run_dir / "session.json").write_text(json.dumps({
        "backend": backend_name, "final_model": final_llm.model, "hidden_model": hidden_llm.model,
        "answer": answer, "activity": activity, "aspect": aspect, "example": example,
        "values": values, "order": result["order"], "current_vertex": result["current_vertex"],
        "message": result["message"],
        "prompts": {"prompt_1": p1, "prompt_2": p2, "prompt_3": p3}, "raw_prompt_3_reply": raw3,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return result["message"], img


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

MOCK_REPLIES = {
    "extract": '{"activity": "bouldering", "aspect": "grip strength"}',
    "example": ("If that person focuses too hard on grip strength, they will miss out on things like the quiet "
                "satisfaction of reading a problem, the flow of moving well on easier climbs, and the friendships "
                "built while spotting and trading beta."),
    "values": json.dumps(_MOCK_VALUES),
    "polygon": (
        "<polygon>\n" + json.dumps({"order": [v["name"] for v in _MOCK_VALUES], "current_vertex": "Grip strength"})
        + "\n</polygon>\n<message>\n"
        "## Getting stronger, the long way\n\nGrip strength is a real and worthwhile goal. Built slowly, over "
        "months rather than weeks, it comes with healthy tendons and a habit of training you can keep.\n\n"
        "## Why a wider view helps\n\nThe climbers who stay with bouldering for years tend to love several things "
        "about it at once...\n\n## Things to try\n\n- **Tendon and body care:** make your warm-up a ritual.\n"
        "- **Projecting persistence:** pick one problem and visit it every session for a month.\n\n"
        "## Where you are\n\nYou're at the top of the polygon, on grip strength...\n</message>"
    ),
}


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nbye")
