# Reading list: the ideas behind Dialectical Search

This is the literature the design draws on (v2 and v3), with full citations, what each source contributes, and where that idea shows up in the code. Book and article details were checked against the publisher's page or the journal's page where one was available; the web pieces are the ones the design conversation actually drew on, and they make good first reads.

## The map: idea → source → where it lives in the app

| Idea | Source | In the code |
|---|---|---|
| An activity's value unveils itself through engagement; "I want to get better at X" is a propositional desire that can crowd out appreciation | Brewer 2009 | `PROMPT_2_VALUES`, `PROMPT_3_POLYGON` (Travis's prompts), and the whole premise |
| Goods internal to a practice can only be recognized by someone who has taken part in it; a label handed to a newcomer is empty | MacIntyre 1981, ch. 14 | Why each card's value name is tentative, and why the person's own word can replace it (the `rename` queued change from chat; v2 had a "Your word for it" box) |
| Newcomers act on *proleptic reasons*: provisional reasons they expect to understand later; they change by working to see differently, and by modelling themselves on who they want to become | Callard 2018 | The `find` field ("what people find there", written as a provisional reason, not a promise); the *stance* kind of invitation |
| *Value capture*: adopting a simple external measure and letting it stand in for what you value; its pull is "value clarity" | Nguyen 2024; Nguyen 2026 | Why the design moved from *steps* (which have a completion condition and a payoff) to *invitations* (which can only be deepened); the chat rule against "I'll enjoy it once I'm good" |
| *Striving play*: take on a goal for the sake of the struggle it gives you; games use temporary restrictions to put you in new "postures of agency" | Nguyen 2020 (after Suits 1978) | The *inversion* kind (hop 0: hold the goal you came with differently); part of the *constraint* kind |
| The constraints-led approach: change the task's conditions so the learner explores and finds their own solution, rather than being told what to do | Newell 1986; Davids, Button & Bennett 2008; Gray 2021 | The *constraint* kind of invitation (hops 1–2) |
| Attention as "a just and loving gaze directed upon an individual reality"; learning a language as the model of attending to something that "commands my respect" | Murdoch 1970 (after Weil 1951) | The *attention* kind of invitation (hops 1–2) |
| Rankings reshape the institutions they measure | Espeland & Sauder 2007, 2016 | Background for value capture; not in the code |
| Skilled people literally perceive more in the same situation: they become attuned to *affordances* (opportunities for action) that beginners cannot yet see | Gibson 1979; Fajen, Riley & Turvey 2009; Mann et al. 2007 | Empirical neighbour of the *attention* kind: an invitation to notice something is an invitation to start seeing an affordance |
| An external focus of attention (on the effect of a movement) was long reported to beat an internal one (on the body) for learning; after correcting for publication bias the advantage mostly disappears | Wulf 2013; McKay et al. 2024 | *Not* a basis for the *attention* kind (it is about where to point attention while executing a movement, a different thing from noticing); kept only as a caution about invitations that point at the body. See §4. |
| *Deliberate play* (informal, enjoyment-first, flexible rules) alongside deliberate practice; early sampling supports both staying in a sport and later expertise | Côté 1999; Côté, Baker & Abernethy 2007 | The closest empirical cousin of the whole premise: varied, playful engagement is not a detour from getting good |
| Intrinsic motivation rests on autonomy, competence and relatedness | Ryan & Deci 2000, 2017 | Why the person moves the focus themselves, why chat queues rather than applies, and why community values sit on the polygon |

The ordering of the walk around the polygon (inversion at the focus, constraint and attention next to it, stance on the far side) is the design's own synthesis of the above: an inversion works on the goal the person already has, so it is the smallest step; constraints and attention are concrete enough to try on a neighbouring value; a borrowed stance is what reaches a value the person can't yet see from where they stand.

---

## 1. The frame

### Talbot Brewer, *The Retrieval of Ethics*
Brewer, Talbot. *The Retrieval of Ethics*. Oxford: Oxford University Press, 2009.

**The idea.** *Dialectical activities* are activities whose value can't be fully grasped at the start; it comes into view through engagement, and each round of doing the activity brings more of it into view (their "self-unveiling" character). Brewer also criticizes *propositionalism*, the view that every desire is a desire *that* some state of affairs come about. The desire behind a dialectical activity is better described as appreciating the activity as good and trying to understand it better.

**In the app.** This is the premise. "I want to get better at X" is a classic propositional desire; the app doesn't argue with it, it gives the person a hint of the other goods so appreciation has room to grow. Travis's prompts 2 and 3 name Brewer directly. The invitation layer is an attempt to make "engagement" happen: an invitation can't be finished, so the only way to take it up is to keep doing the activity, which is where the unveiling happens.

**Start here.** The review in Notre Dame Philosophical Reviews, which summarizes dialectical activity and the critique of propositionalism: https://ndpr.nd.edu/reviews/the-retrieval-of-ethics/

### Alasdair MacIntyre, *After Virtue*
MacIntyre, Alasdair. *After Virtue: A Study in Moral Theory*. Notre Dame, IN: University of Notre Dame Press, 1981. 3rd ed., 2007. See chapter 14, "The Nature of the Virtues" (the definition of a practice is on p. 187 of the 2nd edition; the chess example and the internal/external goods distinction run pp. 188–191).

**The idea.** A practice has *internal goods* (which can only be had by doing the practice, and can only be specified in terms of it) and *external goods* (money, status, candy for the child learning chess, which can be had other ways). The part that matters most here: internal goods "can only be identified and recognized by the experience of participating in the practice in question." People without that experience are not competent judges of them.

**In the app.** This is the deepest reason "joy and fun" failed as a vertex in the basketball run: the app named a good the person had no experience to recognize, so the name was empty. It's also why every value name on a card is treated as tentative, and why the person's own word can replace it once they've been there (in v3, chat queues a `rename` when they give a better word; the reflections are where that word usually comes from). The chat prompt passes the person's own words back to the model, so later turns use their vocabulary.

**Start here.** A clean excerpt of the chess passage: https://prismatically.blog/2019/09/10/after-virtue-alasdair-macintyre/ · An appreciation focused on practices and internal goods: https://theprofessorandmarianne.substack.com/p/alasdair-macintyre-an-appreciation · On what is lost when a practice is reduced to credentials: https://blogs.ed.ac.uk/marginalia/2026/05/03/missing-the-point/

### Agnes Callard, *Aspiration*
Callard, Agnes. *Aspiration: The Agency of Becoming*. New York: Oxford University Press, 2018. https://academic.oup.com/book/4936

**The idea.** *Aspiration* is the rational process by which we work to come to care about something new (a parent, a career, a passion for music). The puzzle: how can that be rational if the reason to do it is only available to the person you'll become? Callard's answer is *proleptic reasons*: reasons the aspirant acknowledges to be defective versions of the reasons she expects to grasp later. The aspirant can't resolve the conflict between her old values and the new ones by deliberating or choosing; she resolves it "by working to see the world in a new way," and she brings the person she's trying to be into being by modelling herself on that person.

**In the app.** This names what the app is trying to do and had no word for. It can't hand people values (MacIntyre). It can give them proleptic reasons, plus ways of working to see differently. Concretely:
- Each card's `find` line ("what people who have done this for years tend to find here") is written as a proleptic reason: a provisional reason to try the invitation, offered as such and not as a promise. See `PROMPT_INVITATIONS`.
- The *stance* kind of invitation ("do the activity, for a while, the way someone who already cares about this value would") is Callard's self-modelling, used to reach values on the far side of the polygon.
- The chat's job description ("find experiences that resonate with what the user is trying to get at") is aspiration support in her sense.

**Start here.** The book's abstract on the OUP page above. Short notes by a non-philosopher reader: https://nanransohoff.substack.com/p/ideas-ill-remember-from-aspiration · A blog essay on aspiration vs. ambition: https://demystifysci.com/blog/become-your-future-self

### C. Thi Nguyen on value capture
Nguyen, C. Thi. "Value Capture." *Journal of Ethics and Social Philosophy* 27, no. 3 (May 2024): 469–504. https://doi.org/10.26556/jesp.v27i3.3048

Nguyen, C. Thi. *The Score: How to Stop Playing Somebody Else's Game*. New York: Penguin Press, 2026.

**The idea.** *Value capture* happens when your environment presents you with a simplified, usually quantified version of your values and you take it on as your own: steps on a Fitbit, citations, GPA, likes. The appeal is "value clarity": the metric is clear, portable and easy to act on, and you get to skip the slow work of deliberating about what you value. The cost is that the metric was designed to strip out exactly the contextual, experience-dependent information that the richer values carry. Nguyen isn't against metrics; he's against letting them stand in for your values without reflection. The Fitbit passage in the paper is the closest thing to a description of this app's problem: a step count does not capture "the ecstasy of complex, skillful motion," the camaraderie of team sports, or the calm of a long walk.

**In the app.** Two design decisions come from this.
1. *Invitations, not steps.* A step ("play one game where you only rebound") has a completion condition and, usually, a payoff ("so you get better shots"). Both are small metrics, and they pull the person back into treating the activity as a means to an outcome. An invitation names no outcome and can't be completed. `PROMPT_INVITATIONS` and `PROMPT_DEEPEN` say this to the model in so many words.
2. The chat's pushback rule. "I'll have fun once I'm good" is value capture in one sentence (enjoyment made conditional on the metric). `PROMPT_CHAT` asks the model to question it with one concrete counterexample from the activity, never a lecture, and never by saying improvement is bad.

**Start here.** The paper is open access at the DOI above. Readable introductions to *The Score*: MIT Technology Review's review, https://technologyreview.com/2026/06/19/1138778/inevitable-weakness-metrics-quantified-life-book-review · Big Think's interview, https://bigthink.com/?p=591978 · Ian Leslie, "Seduced by the machine" (on the preprint of the paper), https://www.ian-leslie.com/p/seduced-by-the-machine · Science Friday segment, https://www.sciencefriday.com/?p=82095 · KQED Forum, https://www.kqed.org/forum/2010101912726/philosopher-c-thi-nguyen-on-freeing-ourselves-from-metrics

**Related.** The empirical study Nguyen leans on for institutional capture: Espeland, Wendy Nelson, and Michael Sauder. "Rankings and Reactivity: How Public Measures Recreate Social Worlds." *American Journal of Sociology* 113, no. 1 (2007): 1–40; and their book *Engines of Anxiety: Academic Rankings, Reputation, and Accountability*. New York: Russell Sage Foundation, 2016.

---

## 2. The four kinds of invitation

### *Inversion* — Nguyen on striving play
Nguyen, C. Thi. *Games: Agency as Art*. New York: Oxford University Press, 2020.

Suits, Bernard. *The Grasshopper: Games, Life and Utopia*. Toronto: University of Toronto Press, 1978. 3rd ed., Peterborough, ON: Broadview Press, 2014.

**The idea.** In ordinary life we pick means for the sake of ends. In *striving play* we invert that: we take on an end (winning, finishing, a par score) *for the sake of the struggle it gives us*, and we don't enduringly care about the end at all. Games are an art form whose medium is agency: they use temporary restrictions to put us into shapes of agency we would never have found on our own, and so they build up a "library of agency" we can draw on. Nguyen builds on Suits's definition of game-playing as the voluntary attempt to overcome unnecessary obstacles.

**In the app.** The *inversion* kind, suggested for the focus vertex (hops 0): keep the goal you came with, but for one session hold it for what the pursuit makes you do, not for the result. It's the smallest possible step, because it changes nothing about *what* the person does, only how they hold it, and it's how the app keeps "and, not instead of." The *constraint* kind borrows the other half: a temporary restriction as a way into a new posture.

**Start here.** Nguyen's own précis (PDF): https://philpapers.org/archive/NGUPOG.pdf · The APA blog's spotlight interview, on how "stupid games" prove striving play exists: https://blog.apaonline.org/2023/10/06/recently-published-book-spotlight-games-agency-as-art/ · A short review in *The Philosophers' Magazine*: https://archive.philosophersmag.com/games-agency-as-art-a-review/ · Thomas Hurka's critical review (PDF), useful for the objections: https://thomashurka.com/wp-content/uploads/2022/09/nguyen-review.pdf

### *Constraint* — the constraints-led approach
Newell, Karl M. "Constraints on the Development of Coordination." In *Motor Development in Children: Aspects of Coordination and Control*, edited by M. G. Wade and H. T. A. Whiting, 341–360. Dordrecht: Martinus Nijhoff, 1986.

Davids, Keith, Chris Button, and Simon Bennett. *Dynamics of Skill Acquisition: A Constraints-Led Approach*. Champaign, IL: Human Kinetics, 2008.

Gray, Rob. *How We Learn to Move: A Revolution in the Way We Coach and Practice Sports Skills*. Perception Action Consulting & Education, 2021.

**The idea.** Newell's model: movement emerges from the interaction of task, environment and performer constraints. The coaching method built on it changes one of those constraints (a smaller ball, a rule that you may only pass, a lower target) so that the learner explores and self-organizes a solution instead of imitating a prescribed technique. The coach "channels the search"; instructions and demonstrations are themselves constraints. Gray's practitioner summary of what a constraint is for: destabilize the existing solution, encourage exploration, amplify information and invite affordances, and give feedback about the search. A recurring empirical claim in this literature is that discovered solutions transfer and prescribed ones don't.

**In the app.** The *constraint* kind, suggested for one of the two neighbouring values (hops 1–2): do the activity with one restriction added or one condition changed; the restriction is concrete, but what the person finds under it is left open. This is what makes an invitation actionable without being a step: there is something definite to do at the next session, and no finish line.

**Start here.** A tennis coach on guiding exploration with constraints: https://mrtenniscoach.substack.com/p/better-learning-environments-nudging · A volleyball coach on how he uses Gray's four purposes in practice: https://smartervolley.substack.com/p/constrain-to-break-through · The same approach taken outside sport (capoeira), with a plain-language explanation of Newell's triangle: https://maxlangenkamp.substack.com/p/capoeira-a-constraints-led-approach · A classroom study of a single constraints-led lesson (Moy, Renshaw & Pavey, 2020; preprint): https://eprints.qut.edu.au/207274/ · Rob Gray's site and podcast: https://perceptionaction.com

### *Attention* — Murdoch and Weil
Murdoch, Iris. *The Sovereignty of Good*. London: Routledge & Kegan Paul, 1970. (Three essays: "The Idea of Perfection," "On 'God' and 'Good'," "The Sovereignty of Good over Other Concepts.")

Weil, Simone. "Reflections on the Right Use of School Studies with a View to the Love of God." In *Waiting for God*, translated by Emma Craufurd. New York: Putnam, 1951.

**The idea.** Murdoch borrows "attention" from Weil "to express the idea of a just and loving gaze directed upon an individual reality." Her famous case is M, who comes to see her daughter-in-law D differently without either of them doing anything differently: the moral work happened entirely in how M attended. Her model for the discipline involved is learning a language: "If I am learning, for instance, Russian, I am confronted by an authoritative structure which commands my respect," and "attention is rewarded by a knowledge of reality." Weil's essay makes the same claim about school studies: the point of geometry homework is the training of attention, and the subject's reality is what resists you.

**In the app.** The *attention* kind, suggested for the other neighbouring value (hops 1–2): while doing the activity, attend closely to one part of its material, its people, or your own experience, without trying to change anything. It's the invitation with the least "doing" in it and the most seeing, which is what a value you can't see yet needs. `PROMPT_DEEPEN` also asks for "what to pay attention to while they try the invitations."

**Start here.** Philosophy Break on the M and D example: https://philosophybreak.com/articles/iris-murdoch-on-the-morality-of-attention-and-the-hostile-mother-in-law · A short appreciation that quotes the Russian passage: https://thefrailestthing.com/2019/02/08/remembering-iris-murdoch/ · For the deeper reading: Panizza, Silvia. "The Importance of Attention in Morality: An Exploration of Iris Murdoch's Philosophy." PhD thesis, University of East Anglia, 2015. https://ueaeprints.uea.ac.uk/58491/

### *Stance* — Callard again
See *Aspiration* above. The aspirant "brings that person into being" by modelling herself on the person she is trying to be. The *stance* kind, suggested for the far side of the polygon (hops 3+): for a while, do the activity the way someone who already cares about this value would. Far-side values are the ones the person has no vantage on from where they stand, so a borrowed vantage is the way in. Note the risk Callard herself flags: aspiration feels inauthentic at the start, and that feeling is part of the process rather than a sign it's failing. The app doesn't say this to the person; it's for the researcher.

---

## 3. How solid each part is

Travis asked whether the invitation kinds are grounded in the literature. Split by what kind of support each has:

- **Empirically studied.** The constraints-led approach (Newell 1986; Davids, Button & Bennett 2008) has a research literature in motor learning, though how far it beats traditional coaching is still argued. Perceptual expertise in sport (Mann et al. 2007) is a meta-analysis of 42 studies, and affordance attunement (Fajen, Riley & Turvey 2009) is the ecological-dynamics account of it. Wulf's attentional-focus work (2013) is a large body of experiments, but a 2024 reanalysis of seven meta-analyses found the external-focus advantage mostly disappears once publication bias is corrected (McKay et al. 2024), and it measures something different from the *attention* kind in any case (see §4). Côté's deliberate play and the DMSP are supported by retrospective studies of athletes' development. Self-determination theory has decades of experiments and field studies. All of this is about learning skills or staying motivated, not about expanding what someone values; it is adjacent, not on point.
- **Philosophical, not tested.** Striving play (Nguyen 2020), attention (Murdoch 1970, Weil 1951), proleptic reasons and self-modelling (Callard 2018), internal goods (MacIntyre 1981), dialectical activity (Brewer 2009), value capture (Nguyen 2024). These are careful accounts, and the app's premise rests on them, but nobody has run them as interventions.
- **This project's own synthesis.** Turning four of those into invitation shapes, assigning the shapes by distance from the focus, and the moment cycle (try, reflect, close) are design choices. They are hypotheses; the journals are how to check them.
- **"What people find there."** The idea behind it is MacIntyre's. The sentences themselves are the model's guesses, not sourced from practitioners. That's the weakest part of the design and the best argument for search grounding next.

## 4. Adjacent empirical work (added in v3, citations verified)

### Perceptual attunement: Gibson, Fajen, Mann (the empirical neighbour of the *attention* kind; added Oct 2026)
Gibson, James J. *The Ecological Approach to Visual Perception*. Boston: Houghton Mifflin, 1979. (Ch. 8, "The Theory of Affordances.")

Fajen, Brett R., Michael A. Riley, and Michael T. Turvey. "Information, Affordances, and the Control of Action in Sport." *International Journal of Sport Psychology* 40, no. 1 (2009): 79–107.

Mann, Derek T. Y., A. Mark Williams, Paul Ward, and Christopher M. Janelle. "Perceptual-Cognitive Expertise in Sport: A Meta-Analysis." *Journal of Sport and Exercise Psychology* 29, no. 4 (2007): 457–478. https://doi.org/10.1123/jsep.29.4.457

**The idea.** An *affordance* is what a situation offers for action: a gap between two defenders is a passing lane, but only for a player fast and skilled enough to use it (Gibson). Skill is partly becoming *attuned* to the affordances that matter (Fajen, Riley & Turvey), and experts really do see more: across 42 studies, expert athletes picked up the relevant cues faster and more accurately and looked at the scene differently, with fewer, longer fixations (Mann et al.).

**In the app.** This is the empirical version of the premise that a beginner cannot search for goods they cannot yet perceive, and it is the evidence the *attention* kind rests on alongside Murdoch and Weil: "keep an eye on where the ball comes off the rim" is an invitation to start seeing an affordance. It is adjacent evidence (about perceiving opportunities for action, not about what people come to value), so it supports the mechanism, not the outcome the study measures.

### Gabriele Wulf on attentional focus (kept as a caution, not a basis; revised Oct 2026)
Wulf, Gabriele. "Attentional Focus and Motor Learning: A Review of 15 Years." *International Review of Sport and Exercise Psychology* 6, no. 1 (2013): 77–104. https://doi.org/10.1080/1750984X.2012.723728

McKay, Brad, Abbey E. Corson, Jeswende Seedu, Celeste S. De Faveri, Hibaa Hasan, Kristen Arnold, Faith C. Adams, and Michael J. Carter. "Reporting Bias, Not External Focus: A Robust Bayesian Meta-Analysis and Systematic Review of the External Focus of Attention Literature." *Psychological Bulletin* 150, no. 11 (2024): 1347–1362. https://doi.org/10.1037/bul0000451 (open preprint: SportRxiv, https://doi.org/10.51224/srxiv.304)

**The idea.** Wulf reviewed fifteen years of experiments in which people were told to focus either on their body ("keep your wrist firm") or on the effect of the movement ("watch the ball's arc") while performing, and concluded that an external focus "consistently" improved performance and learning. McKay and colleagues then reanalyzed the data behind seven meta-analyses of this literature (Chua et al. 2021 the most comprehensive) with methods that correct for publication bias. They found moderate to strong evidence of bias in every analysis; after correcting for it the external-focus advantage was negligible (performance g ≈ 0.01, retention g ≈ 0.15, transfer g ≈ 0.09) and the data leaned toward no effect. In their words, the results "contradict the existing consensus."

**In the app.** Earlier versions of this file called Wulf the empirical neighbour of the *attention* kind. That was wrong on two counts. First, it is a different construct: Wulf's variable is where to point attention *while executing a movement* so as to perform it better; the *attention* kind asks the person to *notice* something about the activity (Murdoch's and Weil's sense of attention) so that a good becomes visible. Second, the effect itself is now in doubt. So Wulf is not a reason the attention invitations should work; the reasons are Murdoch and Weil (§2) and perceptual attunement (above). What survives is a caution: an invitation that points attention at the person's own body ("notice every hold where your fingers have to decide something") is an internal focus in Wulf's sense, and if the original finding has any truth left it could cost performance in the moment. That is acceptable for an exploratory session, but worth watching in the reflections, and it is one reason the study's prompts restrict strength-training invitations to attention and stance shapes that change nothing about load or technique.

### Jean Côté on deliberate play
Côté, Jean, Joseph Baker, and Bruce Abernethy. "Practice and Play in the Development of Sport Expertise." In *Handbook of Sport Psychology*, 3rd ed., edited by Gershon Tenenbaum and Robert C. Eklund, 184–202. Hoboken, NJ: Wiley, 2007. https://doi.org/10.1002/9781118270011.ch8

Côté, Jean. "The Influence of the Family in the Development of Talent in Sport." *The Sport Psychologist* 13, no. 4 (1999): 395–417. https://doi.org/10.1123/tsp.13.4.395

Côté, Jean, Ronnie Lidor, and Dieter Hackfort. "ISSP Position Stand: To Sample or to Specialize? Seven Postulates About Youth Sport Activities That Lead to Continued Participation and Elite Performance." *International Journal of Sport and Exercise Psychology* 7, no. 1 (2009): 7–17. https://doi.org/10.1080/1612197X.2009.9671889

**The idea.** *Deliberate play* is informal activity (street hockey, backyard soccer) "regulated by flexible age-adapted rules" and designed to maximize inherent enjoyment, as against deliberate practice, which is designed to improve performance. In the Developmental Model of Sport Participation, early *sampling* (many activities, lots of deliberate play) is the foundation for both lifelong recreational participation and, later, elite performance; early specialization is a third, narrower path. The 1999 paper is the interview study the sampling/specializing/investment stages come from; the 2009 position stand is the readable summary.

**In the app.** This is the closest empirical cousin of the whole premise: playful, varied engagement is not a detour from getting good, and the people who keep doing an activity for decades are mostly the ones who sampled widely. The invitation kinds *constraint* ("for one game, only pass") and *inversion* are deliberate play in Côté's sense: flexible rules, enjoyment first. If the project needs one empirical literature to cite for "the goal is fine, and there's more here," it's this one.

### Self-determination theory
Ryan, Richard M., and Edward L. Deci. "Self-Determination Theory and the Facilitation of Intrinsic Motivation, Social Development, and Well-Being." *American Psychologist* 55, no. 1 (2000): 68–78. https://doi.org/10.1037/0003-066X.55.1.68

Ryan, Richard M., and Edward L. Deci. *Self-Determination Theory: Basic Psychological Needs in Motivation, Development, and Wellness*. New York: Guilford Press, 2017. https://doi.org/10.1521/978.14625/28806

**The idea.** Three innate psychological needs, "competence, autonomy, and relatedness," which "when satisfied yield enhanced self-motivation and mental health and when thwarted lead to diminished motivation and well-being." Intrinsic motivation grows where people feel they are choosing, getting better at something, and connected to others; sport is one of the domains the 2000 paper names.

**In the app.** Three design rules in v3 follow this. *Autonomy:* the person moves the focus themselves (the menu bar), chat queues changes for them to keep or deny rather than applying them, and the model only suggests a next focus when they haven't moved. *Competence:* the stated goal is never dismissed; the first card keeps it. *Relatedness:* community and teaching values belong on the polygon, and the chat's far-side question is often the route to them. SDT also gives a reason to be careful with the reflections: they should feel like the person's own account, not a report to a coach.

### Nomic's embedding prefix (a technical note, verified)
Nomic's model cards for `nomic-embed-text` v1 and v1.5 say "the text prompt must include a task instruction prefix," one of `search_document: `, `search_query: `, `clustering: ` or `classification: `. Ollama's `nomic-embed-text` does not add any prefix: its model file has no template, its examples embed plain text, and the embed endpoints in Ollama's source pass the input through as-is. So the code prepends `clustering: ` itself (`EMBED_PREFIX` in `value_search.py`). Sources: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5 · https://docs.nomic.ai/reference/api/embed-text-v-1-embedding-text-post · https://ollama.com/library/nomic-embed-text

## 5. Things worth reading next (not yet in the design)

- **Rob Gray's podcast, *The Perception & Action Podcast*** (https://perceptionaction.com), for how practitioners design constraints for specific sports. Useful if the invitations for sports start to feel generic.
- **Callard's later essays** (many in *The Point* and *The New Yorker*) on learning, teaching and being a beginner, which read as applied *Aspiration*.
- **Nguyen, C. Thi. "Autonomy and Aesthetic Engagement." *Mind* (2020)**, on why we value working things out for ourselves even when experts could tell us the answer: relevant to the question of how much the app should say versus leave for the person to find.
- **Espeland and Sauder's *Engines of Anxiety*** (above), for the empirical shape of value capture in institutions, if the project ever moves from individual activities to clubs, teams or classes.

## A note on confidence

Publisher, year and page details above come from the publisher's or journal's page where it was reachable (Callard's OUP page, the JESP article page, the Big Think, MIT Technology Review and APA blog pieces). The v3 additions (Wulf; Côté 1999, 2007, 2009; Ryan & Deci 2000, 2017; the Nomic prefix) were checked against Crossref records, the publishers' pages or the model cards; the October 2026 additions (McKay et al. 2024; Gibson 1979; Fajen, Riley & Turvey 2009; Mann et al. 2007) were checked against Crossref records and, for McKay et al., the open SportRxiv preprint, since the APA journal page could not be opened; the one thing that couldn't be opened was the full text of the 2007 Côté chapter, so its summary uses Côté's own 2009 description of it. Page numbers for *After Virtue* are from the second edition and are quoted from secondary sources. The Moy, Renshaw & Pavey study is cited as a preprint because its journal details weren't confirmed. If a citation matters for a paper, check it against the original before quoting it.
