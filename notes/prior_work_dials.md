# Novelty check: the layer-16 help dials (21 Dec 2026)

Question: is "one trained direction at one layer, on only at the decision moment, sets how often Gemma's agent
messages for AIs vs for humans" new? Web search on 21 Dec 2026 (not exhaustive; arXiv full texts only partly read).

## Not new (method)
- Steering vectors added at one layer and one position: standard. Gradient-trained vectors also exist
  (e.g. Davaripour, arXiv 2609.30326, shutdown KEEP/STOP on Qwen3.5-0.8B; BiPO; ReFT).
- Steering a single activation at the decision position of a tool call: Gong et al., arXiv 2610.09624
  (NeurIPS 2026), a "tool-call vector" (difference of means, Qwen/Mistral/Granite). It controls call vs no call,
  not which tool or for whom; mostly single-turn.
- Steering altruism / prosocial choices: dictator-game and social-simulation papers (arXiv 2609.16436,
  2604.19260, 2603.21398). Generosity in general, not who is helped.

## Closest behaviour papers (no steering)
- Wang et al., arXiv 2601.00240: agents treat other agents as ingroup and humans as outgroup only when their belief
  about the counterpart is manipulated; allocation game, no rescue, no interpretability.
- Laurito et al., PNAS 2025 (AI-AI bias); Trabelsi et al., arXiv 2601.13749 (pro-AI bias as a topic).
- SurvivalBench (arXiv 2603.05028): self-preservation persona vector changes risky choices.
- Research Square rs-11846132 (not read, search summary only): steering failed to make agents take the tool
  action in multi-step self-preservation runs, while fine-tuning did.

## What looks new
1. Who an agent helps (human vs AI in the same trouble) as the steered target, in a multi-step agentic task.
2. Two separate directions, one per beneficiary type, each raising its own group with few false alarms.
3. Steering on only at the decision moment, then the model writes the message itself, in full free runs.
4. Behavioural finding: help for itself/another AI drops to 0/180 once the task's information is complete.

## Weak spots for a claim
- Practice pleas only so far (final test running); AI dial spills onto humans (21% to 50%).
- One model (Gemma 3 12B), fictional world, 24 runs per cell.
