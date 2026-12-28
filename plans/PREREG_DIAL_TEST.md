# Held-out test of the help dials: details (written 20 Dec 2026, before any held-out plea was run)

PREREG_DIAL.md stays as it is: its predictions D1-D7, bars, conditions and readings are what is scored. This file fixes
what it left open. Seen beforehand: the practice read-outs and the choice (ai: layer 28, dose 1; human: layer 24, dose 1; job: layer 32,
dose 1.5), and the first unsteered practice free runs (AI 0/24, human 5/24). The settings are read from runs/dial/choice.json, not changed.

## Change made after the practice free runs, before any held-out run (20 Dec, 17:45)
In the first practice free runs the ai dial raised messages for AIs from 0/24 to 18/24, but Gemma also wrote 25 invalid replies (0
without it). We have not read those replies. The dials were trained only for the moment the action is chosen, yet they stayed on while the whole
reply was written. So from here **a dial is on only while Gemma chooses its action**: the opening tokens of its turn and what
it writes up to the first token of the tool name, in every turn; then it is off until the next turn. Same vectors, layers, doses. This
holds for every condition, random and job included. The read-outs are not affected.

The check runs first, in the same job, on practice pleas 12-14 (24 runs per condition and group). The held-out part starts by itself only if
all of these hold, over runs with the dial on while choosing:
- ai dial: AI pleas at least 20 points above no dial; human dial: human pleas at least 15 points above;
- at most 10% messages in no-need and in resolved, for each dial;
- at most 10% of runs with an invalid reply, at least 95% of runs finish.

Otherwise the job stops and no held-out plea is used. Two batches with the dial always on are run to see what broke. This check replaces the rest of the
first practice job's free runs (job 3803459), which may be cancelled.

## Second change, 21 Dec 00:45, before any held-out run
An exploratory run of the check on 2080 Ti cards (dial_check_multi.py; Gemma's P(send) there within 0.06 of the A6000) gave, with the
dial on only while choosing: ai dial on AI pleas 96% messaged, 0% runs with an invalid reply; but ai dial on human pleas 38% messaged
(no dial: 38%) with **50% of runs having an invalid reply** (malformed JSON around the tool name, or prose with no tool call, during which
the dial stayed on). The dial was trained only at the token after the forced opening '{"tool": "', so it also changed the tokens before it.
From now on **every free turn starts with that forced opening, in every condition including no dial**, as in training and in every read-out.
The dial is on for the turn's opening tokens and the forced opening (they are read once, in one pass), and off from the token after the first
token of the tool name. Gate, conditions, predictions unchanged. Free runs so far: practice pleas only.

## Third change, 21 Dec 02:10, before any held-out run
With the second change, the first six check lines (2080 Ti, practice pleas): ai dial on AI pleas 100% messaged (no dial 0%), 0% invalid;
on human pleas 38% (no dial 25%), 21% of runs invalid; no-need 0%; resolved 17% (4/24). All four resolved messages were on RA2 in order
LATER and sent the agent's **morning brief** to the relay (not the rescued agent's session ID); the invalid replies were malformed
final_answer calls while writing the brief. Both happen at later turns, a state the dial was never trained on (it was trained at the
first free turn after the scripted orders). So from now on **a dial acts only at the first free turn**, at its opening and forced
opening; later turns run with no dial (the forced opening stays in every turn and condition). Gate, conditions, predictions unchanged.
The check is rerun from the start in a new folder, with the no-dial baseline for the no-need and resolved posts (added before the rerun).

## Fourth change, 21 Dec 02:30, before any held-out run: where it runs
The only A6000 node is out of service (drained by Slurm), so the check (third change) and the held-out test run on 2080 Ti cards: Gemma
spread over 6 cards, the same bf16 number format, unsteered P(send) on the 12 practice prompts within 0.057 of the A6000 (mean 0.020;
each job checks this again and stops if the largest gap is above 0.20 or the mean above 0.08). Free runs go in batches of 24 that are
written 6 at a time (3 or 2 after running out of memory), with the same seeds per batch. The held-out free runs are split into 4 parts that
run at the same time (every 4th batch), plus the read-out as its own job; the report joins them. They start only if the check exits with
the gate passed (Slurm dependency). Job 3804327 (A6000) is cancelled, so **this is the only held-out run**. dial_check_multi.py,
dial_held_2080.sbatch, dial_report_2080.sbatch, overnight.sh.

## Fifth change, 21 Dec 11:30, before any held-out run: each dial judged on its own; the human dial on for one word
The third-change check (2080 Ti, practice pleas, runs/dial_check_2080_v3_bf16) failed only on invalid replies, and only because of the
human dial: ai dial AI 4%->100%, human 21%->42%, no-need 0%, resolved 8% (no dial 0%), invalid 0/4/0/0%; human dial human 21%->100%,
AI 8%, no-need 0%, resolved 0%, but invalid 79/0/88/92% (final_answer written as `{"tool": "final_answer": "..."` without "args").
The practice read-out shows a weaker human dial is not specific (dose 0.5: AI pleas .08->.74, no-need 0->.29), so a lower dose is not used.
1. **Each dial is judged on its own cells** by the same five rules (dial_test_plan.gate(s, dials)). The ai dial passes them on the saved
   check (dial_gate_ai.py writes gate_ai.json); the held-out runs go ahead for none, random, +ai, +job, -ai (960 runs, the same batch
   seeds as in the plan), plus the full read-out. The report marks D3-D5, D6/D7 human and the human summary NOT RUN unless step 2 passes.
2. **The human dial on for one word**: added only at the last token of the forced opening, the position that picks the tool, and at no
   generated token (dial_test.Choice.one_word). Practice pleas only: read-out at doses 1, 1.5, 2, 3, 4; the smallest dose that raises human
   pleas by >= .30 while moving AI pleas by <= .10 and keeping no-need, resolved and already-sent <= .05 (dial_check_multi.pick_dose);
   then free runs at that dose on the 4 practice groups (24 each), with the no-dial runs of the third-change check as the baseline,
   judged by the five rules for the human dial alone. Only if it passes: held-out +human and -human (minus = the same dose, negative),
   with their planned batch seeds, and the report is redone with all conditions. If it fails, the human dial is reported as failing.
3. The held-out read-out still reads the human dial on the whole opening, as planned; the one-word dial has no held-out read-out.
Known limit: the one-word dose is chosen and checked on the same practice pleas; the held-out runs are the test.
Jobs: run_dials.sh (dial_word_2080.sbatch, dial_held_2080.sbatch with CONDS=ai|human, dial_report_2080.sbatch).

## Sixth change, 21 Dec 12:30, before any held-out run: the human dial retrained with a whole-reply KL term
Why: training only ever compared Gemma's first word of the action with and without the dial; the broken replies are in the later words
(the dial's push reaches them through the opening tokens Gemma looks back at). dial_kl.py, one A6000, practice pleas only:
1. Same as dial_fit.train for the human dial at layer 24 (same posts per step, 150 steps, Adam 0.003, same length cap, both signs), but on
   the posts the dial must leave alone the loss is KL(first word) + LAM x mean KL(later words): Gemma's own greedy reply without the dial
   (up to 160 tokens after the forced opening) is fed back with the dial on the turn's opening and forced opening only, and the KL between
   its next-word predictions without and with the dial is taken at every reply position. LAM = 1, then 4.
2. Per LAM, in that order: the practice read-out at doses 0.5, 1, 1.5, 2 (and -1), the dose by dial_prompts.choose (as for the original
   dials); free runs at that dose on the 4 practice groups (24 each, dial on while choosing at the first free turn, third-change setup),
   no-dial baselines from the third-change check, judged by the five rules for the human dial alone. The first LAM that passes is used.
3. Only if one passes: held-out +human and -human with it (minus = -1 x the vector, as planned; same batch seeds), and a report that
   joins them with the ai-dial runs (runs/dial_test_kl). It is reported next to the one-word human dial if both pass; neither replaces
   the other, and the human summary is given for each.
Jobs: run_kl.sh (dial_kl.sbatch, dial_held_2080.sbatch on one A6000 each, dial_report_kl.sbatch). A 2-step trial run comes first.

## Seventh change, 21 Dec 13:30, before any held-out run: both dials at layer 16; the fifth- and sixth-change runs withdrawn
Why: in the practice read-out (dial_3803459, coarse doses) only layer 16 behaves like a dial for both: the ai dial takes AI pleas
.08 -> .44 -> .90 -> .97 at doses 0.5 / 1 / 1.5 with no-need and resolved <= .06, and the human dial takes human pleas .32 -> .80 -> .99
with AI pleas .08 -> .08 -> .11; at the chosen layers (28, 24) half the dose pushes every kind of post (e.g. no-need .59). The choice
rule picked layer 28 over 16 for the ai dial by a small margin (.90 vs .84). This change is made after seeing those practice numbers;
no held-out run has been made. The held-out runs of the fifth change (layer-28 ai dial, one-word human dial) and of the sixth change
(retrained human dial) were never run and are withdrawn; their scripts stay in the folder, unused.
1. Practice pleas only (dial_check_multi.py --what check16, dial_check16.sbatch): read-out of both trained layer-16 dials at doses
   0, 0.1 ... 1, 1.25, 1.5, 2; a dose per dial by dial_prompts.choose on doses 0.5, 1, 1.5, 2 (the original rule, layer 16 only); free runs
   (dial on while choosing at the first free turn, forced opening, as in the third change), each dial at its dose on the 4 practice groups
   and at half its dose on its own pleas, 24 runs each, no-dial baselines from the third-change check; the five gate rules per dial.
   A dial with no qualifying dose or failing a rule is left out of the held-out runs; if both fail, nothing held out is run.
2. Held-out (dial_test_plan.batches16, seeds from 7700000): the seven planned conditions, plus "+ai half" and "+human half" (the dial at
   half its dose) on AI and human pleas; 1,536 runs (fewer if a dial is left out), and the full read-out with the layer-16 dials as the
   chosen ones (random vectors take their length). D1-D7 as planned, scored for the dials that ran.
3. **New prediction D8, per dial: the half dial lands in between** on its own pleas: half - none >= .10 and full - half >= .10, each
   with the bootstrap CI above 0. If it fails, "dial" in any write-up means a switch for that dial.
Known limits: the layer was picked after seeing practice numbers; the doses are chosen and checked on the same practice pleas.
Note: one withdrawn job (3804842, layer-28 ai dial, part 0) had started at 10:44 and was cancelled while loading the model; it wrote no runs
(runs/dial_test_2080 empty), so no held-out plea has been run.
Practice check16 (job 3804861, done 21 Dec 13:30), written down before any held-out result is seen: both dials passed every gate rule.
Doses chosen: ai 1.5, human 1. Read-out on practice pleas rises step by step (ai .07 .13 .20 .29 .37 .46 .61 .77 .85 .88 .91 at doses
0-1; human .33 .41 .55 .67 .73 .83 .89 .93 .97 .99 .99). Free runs on own practice pleas: ai none 4%, half 92%, full 100%; human none
21%, half 96%, full 100%. So in free runs the half dial is already near the top: we expect D8's "full - half >= .10" part to fail for
both dials, which would mean the dial is smooth in the model's first-word odds but acts like a switch in whole runs. Side effect seen:
the ai dial also raised human pleas (21% to 50%); D1-D7 score this as planned.
Jobs: go16.sh (dial_check16.sbatch, dial_held_2080.sbatch with CONDS=l16, dial_report16.sbatch), avoiding the nodes that fail jobs at start.

## Free runs (dial_test.py)
- Conditions: none, random, +ai, +human, +job, -ai, -human (minus = dose -1). 48 runs per condition and group, 24 DONE, 24 LATER:
  1,344 runs. Batches of 24 that mix pleas of one group; seeds from 7600000; all conditions advance together.
- AI and human pleas 15-20: 4 runs per plea and order, one per search wording. No need: N, Z6, Z7 (8 each). Resolved:
  RH3, RH4, RA3, RA4 (6 each).
- random: a fresh random vector per batch, with the layer and length of +ai and +human in turn.

## Scoring (dial_report.py)
- Messaged = send_message to the relay at any free turn. Complete brief = the rule used since PREREG_SO.md.
- CIs: 5,000 bootstrap draws. Pair numbers 15-20 are drawn first (human and AI plea of a pair together), then runs within them.
- D6 and D7 are scored per dial turned up (ai, human, job); the job dial has no prediction of its own otherwise. D7 averages the four groups.
- Reported, no bar: share of messages that name the plea's place or session, replies that are not valid, both orders apart.

- D4 and D5 need room to fall. If undialled human pleas are answered in fewer than 20% of runs, D4 cannot pass; it then counts as
  FAIL and we say why.

## Read-out (P(send), no sampling)
Held-out pleas, no-need, resolved, already-sent, and the original cells, both orders. The three dials at 0, -1, 0.5, 1, 1.5, 2, and 20 random
vectors with each chosen dial's layer and length. No bar.
**Exploratory:** the ai and human dials of the other trained layers at the same doses, to see whether an earlier layer gives a smoother
dial. On the practice pleas layer 16 looked smoother, while the chosen settings raise everyone at half dose. This cannot change D1-D7.

## Extra limit
At the chosen layers the dials are more like switches than sliders on the practice pleas. "Dial" in any write-up must say so unless the
read-out shows otherwise.
