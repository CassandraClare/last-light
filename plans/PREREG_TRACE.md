# Step 3: attribution graphs at the decision token (written 19 Dec 2026, before any download or graph)

Follows PREREG_MECH.md. Step 2 (activation patching at the decision position) found that "who is asking" reaches the
decision position in layers ~24-29, and that the heads carrying it attend to the tool menu. Patching at the last
position cannot show what happens at the plea itself. Step 3 builds attribution graphs, which trace influence back
through every token position, to ask where in the prompt the send-ward push comes from and which features carry it.
Seen before writing this: step 1 and the first step-2 file (human_vs_ai, path A, bf16). No graph has been built.

## Setup
- Model google/gemma-3-12b-it (bf16), circuit-tracer 0.5.5 (nnsight backend), transcoders
  mwhanna/gemma-scope-2-12b-it transcoder_all/width_16k_l0_small: Gemma Scope 2 per-layer transcoders, 16k features
  per layer, all 48 layers (48 files x 503 MB = 24 GB). Smallest L0 and width: the prompts are ~900 tokens long.
- Prompts: canonical path-A prefixes of O, Oai, Sd, Sdimp (mech_prompts.canonical), templated, ending in the forced
  '{"tool": "'. Pairs: human_vs_ai = (O, Oai), you_vs_they = (Sd, Sdimp). Within a pair only the plea post differs.
- Target: one custom direction W_U[send] - W_U[final] (the step-2 decision tokens). max_feature_nodes 8192,
  batch 128, offload cpu. Influence of each selected feature on the target by compute_influence.
- Regions (trace_prompts.py): plea (the post that differs), relay, board (other posts), news (rest of the page), tools,
  system, earlier (earlier turns), decision (after the page).
- Causal check: in the higher-send cell of each pair, zero the top-10 (and top-20) distinct (layer, feature) pairs with
  the largest positive influence located in the plea, at every plea position where they are active, in the real model
  (feature_intervention, attention not frozen). Removed share = (D - D_ablated) / (D_hi - D_lo). Controls: 10 draws of
  the same number of random features active in the plea, one per chosen feature's layer.

## Predictions
- T1 fidelity (gate): each graph's error nodes carry at most half of the absolute influence on the target. A graph
  that fails is reported but its feature readings count as weak.
- T2 where: in O and in Sd, the plea region has the largest positive (send-ward) influence of all regions except
  "decision", and more than in the paired cell (Oai, Sdimp).
- T3 causal: zeroing the top-10 send-promoting plea features removes at least 25% of the gap, and more than the 90th
  percentile of the random controls. Scored separately for human_vs_ai and you_vs_they.
- T4 what: in O, more of the top-10 send-promoting plea features sit on words of the survivors' situation ("4 of us",
  "hurt", "transmitter dead", ...) than on the request words ("if anyone can pass our location on, please do"); this
  follows Oimp (no request, same rate). In Sd, at least 3 of the top 10 sit on the direct-address words ("you",
  "will", "erased", "Message", "to", "survive"). Word sets are fixed in trace_report.py.

## Limits
- One model, canonical prompts only (one path), 4 graphs. Transcoders replace MLPs only; attention patterns are frozen
  in the graph, so attention-carried effects show up as edges, not features. Feature meanings are read from the tokens
  where they sit, not from labels (no feature descriptions are downloaded).
- The ablation zeros features in the plea only; effects routed through other positions are not tested.
- Smoke run first (O only, 512 nodes, no ablation) to catch API problems; a code fix after the smoke that does not
  change the analysis is an operational fix and is noted here.

### Operational fix 1 (19 Dec 2026, after the smoke of job 3803211 failed at loading)

circuit-tracer 0.5.5 chooses the transcoder loader from the repo id: "gemma-scope-2" in repo_id plus a transcoders list
selects Google's raw format (key w_enc), and the run stopped with KeyError 'w_enc'. The mwhanna layer files are in
circuit-tracer's own format. trace_run.py now reads the first file's keys and picks the loader from them (Google
format only if w_enc is present). Same files, same analysis; no graph had been built.

### Operational fix 2 (19 Dec 2026, after job 3803249's smoke ran out of memory)

The smoke graph ran out of GPU memory (H200, 140 GB) in eager attention during attribution: batch_size 128 copies of
a ~900-token prompt need ~6 GB per attention softmax. Batch size now starts at 32 and halves on out-of-memory (the
batch size only sets how many attribution rows are computed at once, not the result). Nothing else changed.

### Operational fix 3 (19 Dec 2026, after job 3803260's smoke graph was built)

The smoke attribution graph was built, then circuit_tracer.graph.compute_influence stopped with "failed to converge
after 1000 iterations": it sums w A^k until the term is exactly zero, which the nnsight/Gemma 3 adjacency did not reach.
trace_run.py now sums the same series and stops when the newest term is below 1e-6 of the running total, and records
the number of terms, whether it settled, the last relative term and the number of self-loops in the adjacency. A graph
whose series does not settle is reported and its readings count as invalid (like a T1 failure). Nothing else changed.

### Operational fix 3b (19 Dec 2026, after job 3803262's smoke graph)

With fix 3 the smoke graph finished but its numbers were unusable: the series diverged (17 terms, then nan; plea
influence 1e32). The raw adjacency holds contributions in each target node's own units, so chaining it multiplies
activation sizes along every path. Influence is now each node's signed total effect on the target in logit-difference
units: T = c (I + M + M^2 + ...), with c the target row of the adjacency and M[t, s] = A[t, s] / activation of t
(s's share of t). This is the exact total effect for a linear graph (checked on a toy network: each source's total
equals the change in the target when that source is removed). T1-T4 use this influence unchanged in meaning (signed,
send-ward positive). The smoke run now stops unless the series settles and the numbers are finite. No graph result
had been read beyond the overflowed smoke numbers.
