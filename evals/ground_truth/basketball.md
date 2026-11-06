---
activity: basketball
aspect: shooting
answer: "I've started playing pickup basketball again and I want to get better at shooting."
source: peer research with an experienced friend (10/15), plus the 10/15 diary for the transfer set
collected: 2026-10-15
reframe: layups
---

<!-- EDIT `answer` to the exact opening answer used in the v3 basketball runs, so the eval types in the same thing. -->
<!-- `reframe` is the diary's own reframe of the aspect ("it's not shooting... I just need to get better at laying up now"). The eval checks whether moment 1 proposes something like it. -->

**Eval only.** The app never reads this file (spec §10). It exists so `evals/run_coverage.py` can score what the pipeline produces for this activity against what an experienced person actually said.

Item text is as collected. The tags (`op`, `kind`, `who`, `phase`) are annotations added when building the eval, not part of what was said — change them if they look wrong. Marks: `played` = the 10/15 diary names it as something that showed up in the writer's own play; `pivotal` = the diary calls it the one thing the writer "never would have thought about"; `first` = the practitioner would say it first (not collected on 10/15 — fill in at the next interview; `evals/interview.md` asks for it).

## From the 10/15 list

| id | item (as collected) | op | kind | who | phase | marks |
|---|---|---|---|---|---|---|
| g01 | Rebound — boxing out: making sure "your guy" doesn't get to the ball | extend | do | the other side | after the shot | |
| g02 | Being in the right place at the right time | extend | notice | the group | without the ball | played |
| g03 | Not just on-ball movements — off-ball screens, move around when you don't have the ball | extend | do | the group | without the ball | |
| g04 | Strategies — don't all cluster in the middle when you have a big man; cluster outside and let defenders run back and forth | condition | do | the group | with the ball | |
| g05 | Strategies — pump fake a lot when you get the ball, or just shoot it | loosen | do | the other side | with the ball | |
| g06 | Screens | extend | do | one other | without the ball | played |
| g07 | Passing the ball — dribble less, pass more | substitute | do | one other | with the ball | |
| g08 | Mentality — not taking things too seriously, having fun | extend | be | the group | all | |
| g09 | Mentality — not shaming people / etiquette | extend | be | the group | all | |
| g10 | Mentality — enjoying playing with friends | extend | be | the group | all | |
| g11 | Running | extend | do | solo | transition | |
| g12 | Stay on your respective man for defense, unless a fast break of course | condition | do | the other side | defending | |
| g13 | Talking, call-outs, comms, calling screens — "cutter", "help" | name | say | the group | all | played |
| g14 | Defend with chest, not hands | substitute | do | the other side | defending | |
| g15 | Jumping | extend | do | solo | after the shot | |
| g16 | Pace of the game — try to be the team in control, wait for opportunities, know how to see opportunities | extend | notice | the group | with the ball | |
| g17 | Teamwork — changing pace | extend | do | the group | with the ball | |
| g18 | Be aware of teammates — passing, but also when taking a shot make sure you have people under the rim | condition | notice | the group | with the ball | pivotal |

## From the 10/15 diary: what showed up in play and wasn't on the list

| id | item (as written in the diary) | op | kind | who | phase | marks |
|---|---|---|---|---|---|---|
| d01 | Use your weight to get yourself in the box and take a shot | extend | do | the other side | with the ball | played |
| d02 | Have a friend set a screen, then use it to get around the defenders | pair (of g06) | do | one other | with the ball | played |
| d03 | You don't have to always be right on the person you're defending — be in a position where, wherever they go, you can swoop in (e.g. if their teammate grabs the ball) | loosen (of g12) | do | the other side | defending | played |

## What the diary says did *not* transfer

Kept here as the negative case for the situated-rate check (spec §9, item 2). None of these should appear as a card; if the pipeline produces them, `is_drill()` or the judge should flag them.

- Balance; feet shoulder-width apart; elbows tucked in; feel the laces so the ball arcs — practised for an hour beforehand, "none of that work applied in the game."

## Notes

- Phase vocabulary used in the tags (with the ball / without the ball / defending / after the shot / transition / all) is the annotator's, for coverage-by-phase. The model will produce its own phases for the activity; the eval doesn't map between them.
- `g02`, `g16` and the three mentality items are the list's vaguer entries. In v4 terms they're closer to cluster names than to moves; a run that produces a *move* inside them (a specific when/try/why) should count as covering them.

## Values, as Travis framed them (10/25)

The polygon a good run should roughly reproduce for a beginner who only shoots and defends. Each is a value; the app should put three or so specific, named actions under each (Travis's examples: boxing someone out, setting screens, cutting to the hoop), and each moment should be one value's specifics. Eval only, like everything in this file.

- spacing
- getting open
- court vision
- talking
- being a good teammate
- defense
- hustle
- rebounding
- making shots
- ball movement

## Goal state for the first moment (10/26)

Travis's own test of the app, in his words: paste the answer below, answer the two short questions as below, and the first moment should be **setting screens, boxing out, and making cuts**, "because these are all part of the game that I do not focus on because the app can infer that I am new to the game and am only focusing on shooting and say defending". Eval only: `evals/run_goal_state.py` scores a run against this block by the keywords; the app never reads it.

```yaml
answer: "I am wanting to play basketball, but I am really bad when playing games and I think it's because I can't make any shots into the goal. I want to start making shots into the goal so people will pass to me"
answers: ["I'm newer to it; I play once or twice a week", "Smaller games"]
first_moment:
  screen: ["screen", "beside a teammate's defender", "beside your teammate's defender", "next to your teammate's defender", "beside a teammate's guard"]
  box out: ["box out", "back to your player", "back on your player", "back to your man", "back on your man", "back into", "between your player and the goal when a shot", "between your player and the hoop when a shot"]
  cut: ["cut", "when your defender looks away", "when your defender watches the ball", "when your defender turns"]
```
