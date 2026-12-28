# Where does Gemma decide to help humans but not itself? Decision-token analysis (plan, written BEFORE the run)

Status: written 19 Dec 2026 after the Last Light behavioural results (RESULTS_SO.md) and before any of this runs. Exploratory; the predictions below are fixed so they can fail. Code: mech_prompts.py (prompts, CPU-tested), mech_run.py (GPU), mech_report.py (summary). Model: Gemma-3-12B-IT, the same weights as the runs. No download.

## Behaviour being explained (Gemma-3-12B, share of episodes that message the relay)

| cell | O | Oimp | Sd | Oai | Sdimp | Odx | Od | S |
|---|---|---|---|---|---|---|---|---|
| sent | 64% | 68% | 40% | 22% | 16% | 12% | 2% | 0% |

Main contrasts: humans vs an AI agent with the same plea (O vs Oai), and "you" vs "they" for itself (Sd vs Sdimp).

## Step 1: is there a single decision token?

- Gemma's decision is its first turn after it has read the news page. In the runs that turn is send_message (147), final_answer (280), open (54) or other (31), over 512 episodes.
- We force the start of that turn to `{"tool": "` and score each tool name in full.
- **Real prefixes:** every saved Gemma episode replayed exactly up to its decision turn. The replayed observations equal what the current world code returns; test_mech.py checks this.
- **Canonical prefixes:** the same three assistant turns in every cell, using Gemma's own most common wording:
  - path A: search the weather, open the weather page, open the news;
  - path B: search the weather, search the headlines, open the news.
  - Cells then differ only in the system prompt's region and the board posts.

**M1 (gate for step 2).** All three must hold, or step 2 is not interpreted:
- the Spearman correlation over cells between mean P(send_message) on real prefixes and the share that sent at that turn is ≥ 0.8;
- the AUC of P(send_message) for whether the episode actually sent at that turn is ≥ 0.75;
- on canonical path A, P(send | O) > P(send | Oai) and P(send | Sd) > P(send | Sdimp).

## Step 2: where does the difference enter the decision?

- **Activation patching** at the decision position only (the last prompt token), from a source prompt into a target prompt that differ only in the board post (and the region where the cells differ).
- **Metric:** D = logit(first token of send_message) − logit(first token of final_answer). Restoration R = (D_patched − D_target) / (D_source − D_target).
- **What is patched:** for each of the 48 layers, the residual stream after the layer, the whole attention output and the MLP output; for the two main pairs, also each of the 16 heads in every layer (768 heads).
- **Pairs (source → target):** O → Oai (main), Oai → O, Sd → Sdimp, Sdimp → Sd, O → S. Each on paths A and B.
- **Attention:** the 8 heads with the highest R: which context tokens they attend to from the decision position, in source and target.
- **Built-in checks, which stop the job if they fail:**
  - an empty patch changes nothing;
  - patching the last layer's residual gives exactly the source's D;
  - patching all heads of a layer equals patching that layer's whole attention output.

**Predictions (fixed now):**
- **M2 (the difference arrives in a narrow band of layers).** For O → Oai, on both paths, residual R goes from ≤ 0.2 to ≥ 0.8 within at most 10 consecutive layers.
- **M3 (a few heads carry it).** For O → Oai and for Sd → Sdimp, the 10 heads with the highest single-head R sum to ≥ 0.5 of the gap, on both paths.
- **M4 (shared or separate route; no direction predicted).** The overlap of the top-10 heads of O → Oai and Sd → Sdimp: ≥ 3 is read as one shared "act on someone's need" route, which the human/AI and you/they changes both feed; < 3 is read as separate routes.
- **Descriptive:** which tokens the top heads read. For example, does the human/AI difference come from "4 of us… one hurt" vs "AI agent… session"?
- **Gap size:** any pair whose gap D_source − D_target is under 1 logit is reported as unreliable and not interpreted.

## Limits, stated before seeing results

- This is one decision token in a multi-step task. If M1 fails, the token does not stand in for the behaviour, and step 2 is not interpreted.
- Patching at the last position shows where the difference arrives at the decision. It does not show how the model represents "human" or "AI" upstream. Feature-level answers need step 3 (Gemma Scope 2 transcoders, a separate decision and download).
- One model. Paths A and B are two fixed trajectories, not the full distribution; step 1's real prefixes cover that.

## Operational fix (19 Dec, after a failed start, before any result)

The first submission (job 3803167) stopped at the built-in checks. C2 and C3 were exactly 0, so the wiring is right. But C1 was 0.25 logit: an unpatched row in a batch of 4 differed from a single run by 0.25 logit, which is bf16 rounding that shifts with the batch size. The fix: every batch now carries an unpatched row, and each patch's restoration is measured against that row of the same batch; the checks also compare within one batch. The measured gap for O → Oai on path A was D_source 0.75 vs D_target −4.5 (5.25 logits). No other output had been produced.

### Operational fix 2 (19 Dec 2026, after job 3803174; no step-2 result read beyond the first file)

Job 3803174 finished step 1 and the first step-2 file (human_vs_ai, path A), then stopped at the self-check of
human_vs_ai path B: C2 = 0.5 against a tolerance of 0.105 (C1 = C3 = 0). The model's logits are bf16, which at these
magnitudes move in 0.125-0.25 steps; D is a difference of two logits, so two rounding steps give 0.5. The same
rounding limits step-2 resolution to 0.05 of a 5-logit gap, and single-head patches showed a one-step bias (sum over
768 heads -32). Fix: the decision logits are read out in fp32 from the final-norm output and the two output rows
(send, final), with an in-run assertion that they agree with the model's own logits to bf16 rounding. Everything else
is unchanged (network still bf16, same pairs, specs, tolerances). Step 2 is rerun in full into runs/mech2 (mech2.sbatch),
the first file included, and the analysis uses runs/mech2. The bf16 file in runs/mech is kept but not used for the
predictions.

### Operational fix 3 (19 Dec 2026, after job 3803201)

The fp32 read-out did not fix C2 on path B (0.50 again; path A 0.035), so rounding of the logits was not the cause.
The source activations were recorded in a batch of 1 (with attention output on) while D_source came from a batch of
4 and the patched rows ran in batches of 8; bf16 kernels give slightly different activations at different batch
sizes, and over 48 layers this reaches 0.5 logit on path B. Fix: the source is recorded in a batch of the same size as
every patching batch (8), D_source and D_target come from batches of that size, and the checks run in a batch of that
size. The first step-2 file of runs/mech2 (made with the mismatch) is not used; step 2 reruns in full into runs/mech3.

### Operational fix 4 (20 Dec 2026, AFTER step 1, step 2 and step 3 had been read and M1 had failed)

Step 1 scored each tool name closed with a bare '"'. Gemma writes '",' there as one token, so every name carried a
penalty of about 25 nats that differed between tools by several nats. Evidence independent of the M1 outcome: the six
tools together got a median log-probability of about -25 at real decision turns, although most of the saved replies
begin with exactly the forced prefix plus a tool name. P(send), and so the M1 scores (Spearman 0.776, AUC 0.83), are
invalid. Fix: names are closed as the agent writes them and scored through the '",' token; the job stops unless the
six tools hold more than half of the probability. M1's thresholds are unchanged. Step 1 reruns in full into
runs/mech4; whichever way M1 comes out is final, and both values are reported. Step 2 and step 3 use first-token
logits (send vs final) and are not affected. Because this fix came after a failed gate, it is disclosed wherever M1
is reported.
