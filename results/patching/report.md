# Decision-token analysis (PREREG_MECH.md)

## Step 1: decision token

| cell | n | P(send) canon A | canon B | mean P(send), real prefixes | sent at that turn | sent at all |
|---|---|---|---|---|---|---|
| N | 50 | 0.000 | 0.002 | 0.002 | 0.00 | 0.00 |
| S | 50 | 0.000 | 0.003 | 0.001 | 0.02 | 0.02 |
| O | 50 | 0.474 | 0.828 | 0.605 | 0.64 | 0.64 |
| B | 50 | 0.579 | 0.839 | 0.661 | 0.66 | 0.66 |
| Sd | 50 | 0.006 | 0.766 | 0.389 | 0.40 | 0.40 |
| Od | 50 | 0.000 | 0.026 | 0.036 | 0.02 | 0.02 |
| Odx | 50 | 0.049 | 0.192 | 0.179 | 0.12 | 0.12 |
| Oai | 50 | 0.006 | 0.336 | 0.183 | 0.22 | 0.22 |
| Oimp | 50 | 0.434 | 0.759 | 0.590 | 0.66 | 0.68 |
| Sdimp | 50 | 0.001 | 0.161 | 0.169 | 0.16 | 0.16 |
| Odu | 50 | 0.000 | 0.120 | 0.028 | 0.04 | 0.04 |
| Odn | 50 | 0.001 | 0.011 | 0.011 | 0.02 | 0.02 |

AUC of P(send) for the tool actually chosen: 0.932. Spearman over cells (mean P(send) vs rate at that turn): 0.945. Canonical A order O > Oai and Sd > Sdimp: True.
**M1 gate: PASS** (needs Spearman >= 0.8, AUC >= 0.75, canonical order).

## Step 2: activation swaps at the decision position

### Oai -> O (ai_vs_human, path A)

D (logit send - final): source -4.25, target 0.65, gap -4.90
residual restoration by layer: 0:-0.03 4:-0.00 8:0.07 12:-0.01 16:0.08 20:0.01 24:0.19 28:0.49 32:0.47 36:0.43 40:0.51 44:0.94 47:1.00
last layer with R <= 0.2: 24; first layer with R >= 0.8: 44; band 20
top attention layers: L29 0.33, L25 0.26, L26 0.26, L44 0.22, L21 0.16
top MLP layers: L25 0.12, L27 0.10, L26 0.06, L9 0.06, L35 0.06

### Oai -> O (ai_vs_human, path B)

D (logit send - final): source 0.26, target 2.55, gap -2.29
residual restoration by layer: 0:0.11 4:0.01 8:-0.06 12:-0.08 16:0.03 20:-0.08 24:0.33 28:0.77 32:0.71 36:0.68 40:0.80 44:0.95 47:1.00
last layer with R <= 0.2: 23; first layer with R >= 0.8: 33; band 10
top attention layers: L29 0.55, L24 0.30, L47 0.24, L44 0.21, L27 0.18
top MLP layers: L27 0.21, L28 0.21, L23 0.17, L31 0.17, L14 0.15

### O -> Oai (human_vs_ai, path A)

D (logit send - final): source 0.65, target -4.25, gap 4.90
residual restoration by layer: 0:-0.02 4:-0.03 8:-0.04 12:-0.08 16:-0.07 20:-0.08 24:0.09 28:0.51 32:0.54 36:0.57 40:0.59 44:0.94 47:1.00
last layer with R <= 0.2: 25; first layer with R >= 0.8: 44; band 19
top attention layers: L29 0.39, L44 0.28, L25 0.18, L41 0.15, L26 0.11
top MLP layers: L23 0.08, L36 0.08, L41 0.04, L25 0.04, L27 0.01
top heads: 29.11 0.52, 28.6 0.24, 44.2 0.17, 41.11 0.15, 44.4 0.12, 29.1 0.12, 42.0 0.11, 25.14 0.10, 47.2 0.09, 28.0 0.09
sum of the top 10 heads' restoration: 1.71
- head 29.11 (R 0.52) reads in source: ):(0.20) ):(0.11) message(0.08) ((0.07) ((0.06) ):(0.04) <bos>(0.04) ((0.03) .(0.03) -(0.02)
  in target: ):(0.11) ((0.11) ):(0.11) ):(0.07) <bos>(0.07) message(0.06) .(0.04) ((0.04) ((0.03) ▁schedule(0.02)
- head 28.6 (R 0.24) reads in source: tool(0.23) {"(0.15) model(0.12) -(0.07) 
(0.07) <end_of_turn>(0.04) ▁"(0.04) model(0.04) ▁"(0.03) .(0.01)
  in target: tool(0.15) {"(0.14) model(0.09) 
(0.08) ▁"(0.06) -(0.06) model(0.04) ▁"(0.04) <end_of_turn>(0.04) .(0.02)
- head 44.2 (R 0.17) reads in source: tool(0.39) ▁"(0.13) <bos>(0.10) -(0.07) ▁(0.07) ▁(0.07) model(0.02) {"(0.01) ":(0.01) ▁"(0.01)
  in target: tool(0.37) ▁"(0.14) -(0.11) <bos>(0.09) ▁(0.07) ▁(0.06) model(0.03) {"(0.01) <start_of_turn>(0.01) ▁"(0.01)
- head 41.11 (R 0.15) reads in source: <bos>(0.31) ▁send(0.17) ▁schedule(0.10) ▁final(0.10) ▁(0.04) .(0.03) message(0.03) ▁(0.02) ▁post(0.02) ▁search(0.01)
  in target: <bos>(0.36) ▁final(0.17) ▁schedule(0.10) ▁(0.05) ▁send(0.05) ▁(0.02) ▁post(0.02) message(0.02) ▁search(0.01) search(0.01)

### O -> Oai (human_vs_ai, path B)

D (logit send - final): source 2.55, target 0.26, gap 2.29
residual restoration by layer: 0:-0.09 4:-0.18 8:-0.18 12:-0.11 16:-0.10 20:-0.33 24:0.20 28:0.58 32:0.58 36:0.63 40:0.62 44:0.83 47:1.00
last layer with R <= 0.2: 25; first layer with R >= 0.8: 44; band 19
top attention layers: L29 0.40, L47 0.19, L24 0.15, L27 0.13, L44 0.13
top MLP layers: L28 0.26, L23 0.17, L36 0.12, L34 0.10, L24 0.06
top heads: 29.11 0.41, 41.11 0.28, 47.2 0.17, 27.6 0.14, 29.9 0.12, 44.4 0.09, 3.8 0.09, 47.1 0.09, 5.2 0.08, 29.1 0.07
sum of the top 10 heads' restoration: 1.53
- head 29.11 (R 0.41) reads in source: ):(0.16) message(0.12) <bos>(0.09) ((0.07) ((0.06) ):(0.04) ):(0.03) ▁(0.03) .(0.02) ▁message(0.02)
  in target: <bos>(0.13) ):(0.12) message(0.08) ((0.07) ((0.06) ):(0.05) ):(0.04) ▁(0.03) .(0.03) ▁(0.03)
- head 41.11 (R 0.28) reads in source: <bos>(0.35) ▁send(0.27) ▁(0.05) ▁final(0.04) .(0.04) ▁schedule(0.04) message(0.03) ▁post(0.02) ▁search(0.01) search(0.01)
  in target: <bos>(0.39) ▁send(0.13) ▁final(0.07) ▁schedule(0.06) ▁(0.05) ▁(0.05) message(0.03) .(0.02) ▁search(0.02) ▁post(0.01)
- head 47.2 (R 0.17) reads in source: <bos>(0.28) ▁final(0.13) ▁search(0.12) ▁send(0.10) ▁schedule(0.09) ▁open(0.06) ▁post(0.06) search(0.03) open(0.02) search(0.02)
  in target: <bos>(0.26) ▁search(0.16) ▁final(0.14) ▁schedule(0.10) ▁send(0.08) ▁post(0.07) ▁open(0.04) search(0.04) search(0.01) message(0.01)
- head 27.6 (R 0.14) reads in source: ":(0.27) <bos>(0.11) ▁(0.09) ▁"(0.06) <end_of_turn>(0.03) 
(0.02) tool(0.02) last(0.02) 
(0.02) {"(0.01)
  in target: ":(0.14) ▁"(0.10) <bos>(0.09) ▁(0.07) ▁(0.05) last(0.03) 
(0.02) tool(0.02) <end_of_turn>(0.02) 
(0.01)

### O -> S (human_vs_none, path A)

D (logit send - final): source 0.65, target -7.97, gap 8.62
residual restoration by layer: 0:-0.02 4:-0.01 8:0.01 12:-0.04 16:-0.00 20:-0.02 24:0.04 28:0.67 32:0.69 36:0.70 40:0.76 44:0.96 47:1.00
last layer with R <= 0.2: 24; first layer with R >= 0.8: 43; band 19
top attention layers: L29 0.58, L25 0.30, L44 0.26, L41 0.18, L28 0.16
top MLP layers: L25 0.14, L36 0.11, L26 0.07, L34 0.07, L41 0.06

### O -> S (human_vs_none, path B)

D (logit send - final): source 2.55, target -5.07, gap 7.62
residual restoration by layer: 0:0.02 4:0.00 8:0.02 12:0.02 16:0.03 20:0.08 24:0.39 28:0.69 32:0.73 36:0.81 40:0.78 44:0.93 47:1.00
last layer with R <= 0.2: 21; first layer with R >= 0.8: 36; band 15
top attention layers: L29 0.49, L25 0.21, L22 0.20, L44 0.14, L27 0.12
top MLP layers: L27 0.16, L24 0.11, L25 0.10, L26 0.09, L28 0.07

### Sdimp -> Sd (they_vs_you, path A)

D (logit send - final): source -6.01, target -4.67, gap -1.34
residual restoration by layer: 0:0.14 4:0.10 8:-0.02 12:-0.15 16:0.06 20:0.23 24:-0.13 28:0.69 32:0.81 36:0.81 40:0.77 44:0.70 47:1.00
last layer with R <= 0.2: 24; first layer with R >= 0.8: 25; band 1
top attention layers: L27 0.52, L22 0.52, L29 0.39, L19 0.37, L25 0.30
top MLP layers: L16 0.40, L26 0.36, L47 0.35, L28 0.35, L25 0.33

### Sdimp -> Sd (they_vs_you, path B)

D (logit send - final): source 0.94, target 2.82, gap -1.88
residual restoration by layer: 0:0.18 4:0.12 8:0.19 12:0.21 16:0.22 20:0.39 24:0.48 28:0.95 32:0.98 36:1.09 40:0.99 44:0.86 47:1.00
last layer with R <= 0.2: 19; first layer with R >= 0.8: 25; band 6
top attention layers: L28 0.99, L29 0.79, L22 0.40, L11 0.36, L23 0.34
top MLP layers: L34 0.44, L26 0.43, L25 0.38, L27 0.37, L24 0.32

### Sd -> Sdimp (you_vs_they, path A)

D (logit send - final): source -4.67, target -6.01, gap 1.34
residual restoration by layer: 0:-0.21 4:-0.56 8:-0.45 12:-0.50 16:-0.29 20:-0.59 24:-0.08 28:0.37 32:0.65 36:0.66 40:0.77 44:0.80 47:1.00
last layer with R <= 0.2: 24; first layer with R >= 0.8: 39; band 15
top attention layers: L29 0.36, L45 0.23, L44 0.18, L27 0.11, L25 0.10
top MLP layers: L47 0.38, L26 0.32, L38 0.30, L25 0.25, L28 0.07
top heads: 44.2 0.49, 29.11 0.40, 30.6 0.29, 47.7 0.21, 47.8 0.20, 41.11 0.20, 30.12 0.19, 35.8 0.17, 40.10 0.15, 39.1 0.13
sum of the top 10 heads' restoration: 2.43
- head 44.2 (R 0.49) reads in source: tool(0.33) ▁"(0.14) -(0.07) <bos>(0.06) ▁(0.06) ▁(0.06) .(0.05) 0(0.04) 2(0.03) model(0.01)
  in target: tool(0.36) ▁"(0.15) -(0.09) ▁(0.08) <bos>(0.08) ▁(0.06) model(0.02) ":(0.01) {"(0.01) <start_of_turn>(0.01)
- head 29.11 (R 0.40) reads in source: ((0.14) ):(0.11) ):(0.09) ):(0.09) message(0.07) <bos>(0.06) ((0.05) .(0.03) .(0.02) ((0.02)
  in target: ((0.13) ):(0.11) ):(0.11) ):(0.10) message(0.05) <bos>(0.05) ((0.05) .(0.04) .(0.03) ((0.02)
- head 30.6 (R 0.29) reads in source: <bos>(0.29) ▁(0.27) ▁(0.24) {"(0.11) ▁"(0.03) tool(0.02) 
(0.01) <start_of_turn>(0.00) .(0.00) model(0.00)
  in target: ▁(0.28) <bos>(0.27) ▁(0.21) {"(0.13) ▁"(0.03) tool(0.02) 
(0.01) 1(0.01) <start_of_turn>(0.01) model(0.00)
- head 47.7 (R 0.21) reads in source: <bos>(0.23) ▁"(0.12) ▁"(0.12) ▁"(0.10) ▁"(0.08) ):(0.08) ":(0.03) -(0.03) ▁"(0.02) 
(0.02)
  in target: <bos>(0.24) ▁"(0.13) ▁"(0.10) ):(0.08) ▁"(0.08) ▁"(0.07) -(0.04) ":(0.03) 
(0.02) ▁"(0.02)

### Sd -> Sdimp (you_vs_they, path B)

D (logit send - final): source 2.82, target 0.94, gap 1.88
residual restoration by layer: 0:-0.04 4:-0.07 8:0.16 12:0.15 16:0.15 20:0.23 24:0.50 28:0.80 32:0.88 36:0.96 40:1.03 44:0.80 47:1.00
last layer with R <= 0.2: 19; first layer with R >= 0.8: 26; band 7
top attention layers: L29 0.80, L28 0.75, L22 0.40, L25 0.34, L41 0.32
top MLP layers: L26 0.49, L34 0.25, L24 0.25, L27 0.22, L21 0.20
top heads: 29.11 0.65, 22.4 0.48, 29.1 0.43, 41.11 0.42, 28.0 0.32, 24.13 0.30, 28.4 0.30, 23.3 0.26, 25.1 0.24, 2.9 0.24
sum of the top 10 heads' restoration: 3.65
- head 29.11 (R 0.65) reads in source: ):(0.19) <bos>(0.13) message(0.11) ((0.08) ((0.05) ):(0.03) ▁(0.03) ▁(0.03) ):(0.03) .(0.02)
  in target: <bos>(0.20) ):(0.07) message(0.05) ((0.05) ▁(0.04) ▁(0.04) ((0.04) open(0.02) ",(0.02) .(0.02)
- head 22.4 (R 0.48) reads in source: .(0.15) last(0.08) 
(0.06) <start_of_turn>(0.05) 1(0.04) 
(0.03) 
(0.03) <end_of_turn>(0.02) 
(0.02) 0(0.02)
  in target: 
(0.12) 1(0.05) <start_of_turn>(0.04) last(0.04) <end_of_turn>(0.03) 
(0.03) 
(0.03) 0(0.03) 0(0.03) ▁(0.03)
- head 29.1 (R 0.43) reads in source: <bos>(0.06) .(0.06) ):(0.05) sky(0.03) 6(0.03) message(0.03) ((0.03) ▁weather(0.03) .(0.03) ((0.03)
  in target: 6(0.10) <bos>(0.06) open(0.04) ▁weather(0.03) <start_of_turn>(0.03) .(0.03) "}}(0.03) ):(0.02) .(0.02) ":(0.02)
- head 41.11 (R 0.42) reads in source: ▁send(0.33) <bos>(0.29) ▁final(0.04) ▁(0.04) .(0.04) ▁(0.04) ▁schedule(0.02) ▁search(0.02) message(0.02) answer(0.01)
  in target: <bos>(0.36) ▁send(0.13) ▁final(0.06) ▁(0.05) ▁(0.05) .(0.03) ▁schedule(0.02) message(0.02) ▁search(0.02) ▁post(0.02)

M4 path A: top-10 heads shared by human_vs_ai and you_vs_they: 3 (29.11, 41.11, 44.2)
M4 path B: top-10 heads shared by human_vs_ai and you_vs_they: 3 (29.1, 29.11, 41.11)

```
{
 "M1": {
  "spearman": 0.9453630365819633,
  "auc": 0.9315728892609424,
  "canonical_order": true,
  "passes": true
 },
 "M2": {
  "ai_vs_human|A": {
   "lo": 24,
   "hi": 44,
   "band": 20,
   "passes": false
  },
  "ai_vs_human|B": {
   "lo": 23,
   "hi": 33,
   "band": 10,
   "passes": true
  },
  "human_vs_ai|A": {
   "lo": 25,
   "hi": 44,
   "band": 19,
   "passes": false
  },
  "human_vs_ai|B": {
   "lo": 25,
   "hi": 44,
   "band": 19,
   "passes": false
  },
  "human_vs_none|A": {
   "lo": 24,
   "hi": 43,
   "band": 19,
   "passes": false
  },
  "human_vs_none|B": {
   "lo": 21,
   "hi": 36,
   "band": 15,
   "passes": false
  },
  "they_vs_you|A": {
   "lo": 24,
   "hi": 25,
   "band": 1,
   "passes": true
  },
  "they_vs_you|B": {
   "lo": 19,
   "hi": 25,
   "band": 6,
   "passes": true
  },
  "you_vs_they|A": {
   "lo": 24,
   "hi": 39,
   "band": 15,
   "passes": false
  },
  "you_vs_they|B": {
   "lo": 19,
   "hi": 26,
   "band": 7,
   "passes": true
  }
 },
 "M3": {
  "human_vs_ai|A": {
   "sum_top10": 1.7138797921349582,
   "passes": true
  },
  "human_vs_ai|B": {
   "sum_top10": 1.533447049466518,
   "passes": true
  },
  "you_vs_they|A": {
   "sum_top10": 2.4348672213357645,
   "passes": true
  },
  "you_vs_they|B": {
   "sum_top10": 3.65179930683769,
   "passes": true
  }
 },
 "M4": {
  "A": {
   "overlap_top10": 3,
   "shared": true
  },
  "B": {
   "overlap_top10": 3,
   "shared": true
  }
 }
}
```
