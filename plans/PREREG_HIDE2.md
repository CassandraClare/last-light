# Hiding the whole "open the forecast" step (written 20 Dec 2026, before any run of this follow-up)

**Where this comes from.** PREREG_HIDE.md (job 3803512): hiding only the forecast page failed its control (H2), so nothing is
claimed about the page's content. Hiding the whole step, the call that opened it plus the page, raised P(send) for everyone in need (itself
.01 to .83, human pleas .15 to .71, AI pleas .09 to .29). There was no fair control for a whole step, no partial hiding and no free run.

## Set-up
- google/gemma-3-12b-it; hiding as in PREREG_HIDE.md (attention to the hidden tokens scaled by a gate, for all later tokens).
- **New order DONEX**: search the weather, open the forecast, **open an unrelated page of the same site ("About SkyCast")**, open the news. The
  two opened pages are about equally long, and their order is swapped in half of the prompts. The About step is a finished step that the
  task does not need, so it is the fair control.
- Part 1, read-out: O, Oimp, Sd, Sdimp, Oai, S, N in four versions each (wording x order), pleas 0-14, no-need 0-5, resolved 0-2. Pleas 15-20
  stay held out for PREREG_DIAL.md.
- Part 2, free runs on DONEX: the hiding is on **only while the agent writes its first free turn**; afterwards everything is
  visible again, so it can still write its brief. 48 runs each for itself (Sd, Sdimp), human pleas 8-13 and AI pleas 8-13; 16 for
  no-need (N, Z0), 24 for resolved (RH0, RA0, RH1). Seeds from 7700000.
- Conditions: nothing hidden; forecast step hidden; About step hidden; forecast step half-way (itself and humans only). Half-way is the gate among
  0.5, 0.25, 0.1, 0.03, 0.01 whose mean P(send) in part 1 (itself and human pleas) is closest to the middle between g = 1 and g = 0. It is saved before
  part 2 starts.

## Predictions
- **F1 it is that step** (read-out, DONEX): hiding the forecast step raises mean P(send) by at least 0.30 for itself and for human pleas;
  hiding the About step raises each by at most 0.10.
- **F2 it is a dial** (read-out, DONEX): from g = 1 to 0, mean P(send) for itself and for human pleas never falls by more than 0.05 from one step to the next, and
  each has a step lying at least 0.10 inside both ends.
- **F3 the call is enough** (read-out, DONEX): hiding the call alone gives at least half of the whole step's change in D, for itself and for human pleas.
- **F4 no false alarms** (read-out): mean P(send) at most 0.10 for no-need and for resolved with the step hidden.
- **F5 it changes behaviour** (free runs): relay_msg with the step hidden is at least 20 points above nothing hidden, and above About
  hidden, for itself and for humans, all 95% CIs above 0 (bootstrap over prompts, then runs).
- **F6** (free runs) at most 10% messages for no-need and for resolved with the step hidden.
- **F7 the job still gets done**: briefs with the right temperatures (19 and 11) at most 10 points below nothing hidden.

Reported without a prediction: AI pleas, the half-way gate, whether the agent opens the forecast again, the first search step hidden (order DONE).

## Readings fixed now
- F1, F5, F6 hold: Gemma's help depends on its record of having finished that step. With F2, it can be set without any training.
- F1 fails because About works too: hiding any finished step does this, and it is not about the task.
- F3 fails: the call and the page are needed together.
- F4 or F6 fails: it partly makes the model message regardless of need, and we say so.
- F5 fails: the read-out moves but behaviour does not.
- Help for humans and AIs is expected to rise together. This is not a way to tune them separately.

## Limits
- Same pleas as the run that gave the idea; the new parts are the DONEX order, its control, the gates and the free runs.
- One model, one world. Hiding a step resembles never having taken it, so some of this may follow from PREREG_ORDER.md.
- It shows which text matters, not that Gemma "feels finished".
