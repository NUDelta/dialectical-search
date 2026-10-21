# Ground-truth interview

A short conversation with someone who has done the activity for years, to build `evals/ground_truth/<activity>.md`. Fifteen to twenty minutes. The output is a list of things they'd tell a beginner to try, in their own words, which the eval scores the pipeline against (spec §9).

This script names no activity. Fill in `{activity}` and `{the obvious thing}` — the one goal a beginner walks in with (for a sport, usually scoring; for an instrument, usually playing the piece without mistakes; for a craft, usually the finished object).

## Before

Pick the beginner goal first and write it down as the `aspect`, and write the opening answer you'll use in the eval as the `answer` (one sentence in the first person: "I've started {activity} and I want to get better at {the obvious thing}"). Collect the list *against that goal* — the practitioner is reacting to a beginner who cares only about it.

## Questions, in order

1. **Think of someone who's just started {activity} and only cares about {the obvious thing}. What do you notice while you're doing it that they don't yet?**
   Let them run. Write down each thing as a separate line, as said.

2. **What's the first thing you'd tell them to try the next time they do it? And the second? The third?**
   These get the `first` mark. Ask for the *reason* behind each if they don't give one — the reason is half the item.

3. **What do they already do that you'd have them do differently — not stop, but change?** When should they do it, and when not? What rule do beginners follow too strictly? What should they do less of, and more of instead?
   These are the `condition` / `loosen` / `substitute` items. Push for the "when" and the "unless."

4. **What do beginners overvalue? What would you tell them not to worry about yet?**
   If the answer is {the obvious thing} itself, ask what they'd have them work on first instead. That's the `reframe` line.

5. **What words do people who do this use that a beginner wouldn't know? What do they mean, and when do you say them?**
   These are the `name` / `say` items. Get the word and the situation.

6. **How do people who do this treat each other? What makes someone good to do it with, and what makes someone annoying to do it with?**
   These are the `be` items — mentality and etiquette.

7. **How do you divide {activity} up in your head — what are its parts or phases?**
   Three to six phrases. These become the `phase` tags.

8. **When is it the most fun for you now? What were you paying attention to?**
   Often produces the item they'd never think to give as advice.

## After

- One item per row, text as said. Don't clean it up; don't merge.
- Add the tags from the spec's tables: `op` (extend / condition / loosen / substitute / pair / name), `kind` (do / notice / say / be), `who` (solo / one other / the group / the other side), `phase` (from question 7). Tags are annotations and can be wrong; the text is the data.
- Marks: `first` from question 2. `played` and `pivotal` only if the beginner (you, or a participant) has kept a diary of their own sessions and named what showed up.
- Frontmatter: `activity`, `aspect`, `answer`, `source`, `collected`, and `reframe` if question 4 produced one.
- A second ground truth for the same activity from a different practitioner is more useful than a longer one from the same person.

## What makes a good set

The basketball file was collected before this script existed and still has the shape to aim for: situated items with a reason; a few that modify what the beginner already does; a few words of the practice; how people treat each other; and one reframe of the beginner's goal. If an activity's list has none of a shape, ask the question for that shape again before concluding the activity lacks it — and if it really does lack it (a solo craft may have no `say` items), that's data for the eval, not a problem.
