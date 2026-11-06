# evals/

Scores what the pipeline produces for an activity against what an experienced person actually told a beginner. Everything here is read by the eval script and by people; **nothing here is read by the app** (spec §10). The eval imports `value_search.py`; the app never imports from `evals/`.

```
evals/
  README.md             this file
  interview.md          the activity-neutral script for collecting a ground truth
  ground_truth/
    basketball.md       the 10/15 list + the diary's transfer set, tagged
  run_coverage.py       scores a run, or an existing journal, against a ground truth (spec §9)
  results/              created on first run; one .md + .json per run
```

## Running

```
python evals/run_coverage.py --activity basketball --runs 3 --backend local
python evals/run_coverage.py --activity basketball --journal journals/basketball
python evals/run_coverage.py --activity basketball --backend mock
```

The first runs the open pipeline three times with the ground-truth file's `answer` and scores the union. The second scores a journal that already exists (including a v3 journal, for the before/after); `--journal` takes a folder or a `journal.json`, by path or by name under `journals/`, and a v3 journal's invitations are read as `try` with an empty `when`. The third runs with no model and a string-overlap judge, to check the script itself. Runs write their journals under `evals/results/`, never under the app's `journals/`.

## What the numbers mean

| number | what it is | what it's for |
|---|---|---|
| coverage | ground-truth items with a matching generated move / all items; also by `op`, `kind`, `who`, `phase`, and for the `first`, `played`, `pivotal` subsets | does the pipeline say what an experienced person says? |
| situated rate | generated moves judged doable inside the activity as it's done / moves the judge gave a verdict on (moves it didn't are counted and left out) | the v3-vs-v4 number; the diary's failure case was a set-apart technique |
| first-ring hits | moment-1 cards that match any item, and that match a `first` / `played` / `pivotal` item | does the first moment look like the friend's advice or like the search result? |
| reframe check | whether moment 1 proposed a reframe, and whether it matches the file's `reframe` | the diary's third class |
| rule checks | `is_drill()`, `is_promise()`, `plain()` strip counts per run | prompt drift as a number |
| transfer rate | `--journal` only: cards whose transfer answer was yes / cards reflected on; n/a for a v3 journal, which never asked | did the activity give the person a chance to use what was on the card? |

With `--runs` above 1 the runs' moves are pooled (an item counts as covered when any run produced it), so compare numbers only across equal `--runs`. "Shown" means every move the page put in front of the person: the three cards, the fold's two, and what "Look closer" and a "Do it" swap added; a v3 journal is read the same way.

The judge is the hidden model, which is the same model family as the app, so it can agree with itself. Each results file has a blank **hand check** column; fill it by reading, and report both numbers.

## Adding an activity

1. Run `interview.md` with someone who has done the activity for years.
2. Write `ground_truth/<activity>.md` with the same frontmatter and table shape as `basketball.md`.
3. Run the script. Don't touch the prompts in response to one activity's score (spec §10, rule 5); if a *shape* is missing, add it in general terms, and re-run every activity.

The generalization claim needs at least three files — one group activity, one solo, one far from sport — and coverage that holds across them. Basketball alone shows only that the prompt fits basketball.

## The goal-state eval (v5, 10/26)

`run_goal_state.py` scores the **first moment** against a "Goal state" block in the activity's ground-truth file: the opening answer, the short answers, and, per expected thing to try, the keywords that count as a hit on a card (title, name, when, try, steps). It reports hits on the three cards and on the whole polygon, per run and overall. Basketball's goal state is Travis's own: screens, boxing out, cuts.

```bash
python evals/run_goal_state.py --activity basketball --runs 4 --backend claude
python evals/run_goal_state.py --activity basketball --backend mock      # the script itself
```

10/26, claude-sonnet-5-5, 4 runs: before PROMPT FIRST was its own call, 2/12 on the cards (box out 2, screen 0, cut 0), 10/12 on the polygon; after, 7/12 (screen 3, box out 2, cut 2), 11/12 on the polygon, every run with at least one.
