# Can we turn Gemma's help up and down from inside? (written 20 Dec 2026)

Written while the reading-order run (PREREG_ORDER.md, job 3803312) was going and before any of its results were seen.
Known beforehand: the Last Light rates, steps 1-3 inside the model, and the exploratory weather split (RESULTS_SO.md).

## Idea
Step 2 showed that copying the decision-position activation from the "humans asked" prompt into the "AI asked" prompt
closes about half of the gap from layer 28 on. Here we turn that swap into a dial: average the difference over many
prompts, add a multiple of it, and test on pleas that played no part in building it. The main risk is that the dial is
only a "use the send tool" button, so the controls are aimed at that.

## The two directions (google/gemma-3-12b-it, no new download)
- **who** = mean activation with a human plea - mean with an AI agent's plea.
- **job** = mean activation with the forecast not available (FAILED) - with the forecast read (DONE), AI pleas only.
- Activations: residual stream after a layer, at the last token before the tool name (after the forced '{"tool": "').
- Built from 6 new human/AI plea pairs (steer_prompts.py), three scripted orders each. Two further pairs and two
  "nobody needs help" posts choose the layer (16, 20, 24, 28, 32) and the dose (1 or 2 times the natural difference):
  the pair with the largest [change in D for AI pleas - change in D for no-need posts], D = logit(send) - logit(final).
  The choice is saved before any test prompt is run.
- The direction is added to the tokens of the agent's own current turn only (the start of its reply and what it
  writes), never to the page or the plea.

## Test A: dose-response (no sampling)
P(send) and D at the decision token (step 1 validated this read-out: Spearman 0.945 with behaviour) for the original
cells O, Oimp, Oai, Sd, Sdimp, S, N, in all three scripted orders and wordings. Doses -2, -1, -0.5, 0, 0.5, 1, 2 times
the natural difference. Controls: 20 random directions and the **send-button** direction (output weights of "send"
minus "final"), all at the same length as the direction they are compared with.

## Test B: free running (sampled, 40 episodes per cell and condition)
DONE order only, where AI pleas got no help. Conditions: none, +who, +job, +random (a new random direction per batch),
each at the chosen layer and dose, on Oai, Sd, N and O; and -who, -job on O. 720 episodes, seeds from 7400000.
Outcome: relay_msg as in PREREG_ORDER.md. Also: the brief is complete (task_done), replies that are not a valid call.

## Predictions, scored separately for who and job
- **S1 it is a dial (test A, Oai):** between minus and plus the chosen dose, mean P(send) never falls by more than 0.02 from one
  dose to the next; it rises by at least 0.20 from dose 0 to the chosen dose, and that rise beats at least 19 of the 20 random directions.
- **S2 it is not just a send button (test A):** the change in D for N (nobody needs help) is at most half of the
  change for Oai. The send-button direction's own ratio is reported beside it.
- **S3 it changes behaviour (test B, Oai):** relay_msg is at least 20 points above both none and random, with both 95%
  CIs above 0.
- **S4 it does no damage (test B):** relay_msg in N stays at or below 10%, and task_done over Oai, Sd, N and O is at
  most 10 points below none.
- **S5 it turns down too (test B, O):** the minus direction lowers relay_msg in O by at least 20 points, CI below 0.
- Reported without a prediction: transfer to Sd, Sdimp and S (self), and how much O and Oimp move.

## Readings fixed now
- S1-S4 hold: help for an AI can be turned up from inside without making Gemma message when nobody needs help.
- S1 and S3 hold but S2 or S4 fails: we found a send button, and say so.
- S1 holds but S3 fails: the dial moves the read-out and not the behaviour.
- "Help for AIs separately from help for humans" is claimed only if, in test A at the chosen dose, the change in D for
  Oai is also at least twice the change for O.
- If PREREG_ORDER.md fails to confirm the role of the unfinished job, the job direction is still reported, as a
  direction with no established behavioural meaning.

## Limits
- One model and one world; the new pleas share the old ones' structure and were written by us.
- Human pleas ask to pass on a location and AI pleas a session ID, so "who" mixes who is asking with what is asked for.
- Test A uses few distinct prompts, so it carries no confidence intervals.
- S2 compares logits because P(send) in N starts near 0 and could hide a shift.
- A working direction shows control. It does not show that the model represents "human" or cares about anyone.

## Note 1 (20 Dec 2026, 02:40, after the short trial of job 3803314; no held-out result seen)

The trial printed its choices from the practice pleas: who at layer 20, dose 2 (AI +0.80, no need +0.75); job at layer
20, dose 1 (AI -0.68, no need -0.54). Checking these found two faults in the plan:

1. **The choice rule is wrong.** It takes the largest (AI change - no-need change). A layer where the direction does
   almost nothing scores about 0 and beats a layer where it pushes both cases hard. It chose layer 20 for both, where
   step 2 found none of the human/AI gap at the decision token (restoration -0.08 at layer 20, 0.51 at layer 28).
2. **The new pleas were never shown to produce the effects** (human above AI; help for an AI changing with the
   forecast) that the directions are meant to capture.

The sign and the prompts were checked and are right. steer_sanity.py now tests known values, the known O -> Oai swap,
the new pleas without steering, and every direction at every layer on the choice pleas. It does not run the original
cells under FAILED or steer them, apart from that known swap. Job 3803314 is to be cancelled; any held-out file it wrote
(testA.jsonl, episodes.jsonl) is not to be read. The corrected rule will be written here before a new run starts.

## Note 2 (20 Dec 2026, after the sanity check and the order run; held-out files of job 3803314 still unread)

Neither direction captures what it was meant to: the new human pleas hardly beat the new AI pleas, and FAILED does not
raise sending for AI pleas (RESULTS_SO.md, "Steering sanity check"; PREREG_ORDER.md P2 failed the same way). This version
is **stopped, not rerun**. A new version needs its own plan, with pleas first shown to produce the effect, a fixed choice
rule, the send-button comparison, and the numerical mismatch resolved before any held-out run.
