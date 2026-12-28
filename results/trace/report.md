# Step 3: attribution graphs (PREREG_TRACE.md)

## T1 graph fidelity (error-node share of influence <= 0.5)

| cell | D | error share | replacement | completeness | pass |
|---|---|---|---|---|---|
| O | +0.75 | 0.23 | 0.31 | 0.77 | True |
| Oai | -4.50 | 0.23 | 0.31 | 0.78 | True |
| Sd | -4.75 | 0.23 | 0.31 | 0.78 | True |
| Sdimp | -6.50 | 0.23 | 0.31 | 0.78 | True |

## T2 the plea region carries the send-ward influence

- human_vs_ai: region influence in O: plea -0.189, relay -0.859, board +0.000, news -0.061, tools -32.848, system +4.308, earlier -2.915, decision -1.477; plea in Oai -0.353; pass False
- you_vs_they: region influence in Sd: plea +0.177, relay -0.120, board +0.110, news -0.035, tools -48.788, system +4.189, earlier -4.577, decision -2.012; plea in Sdimp +0.190; pass False

## T3 zeroing the top send-promoting plea features removes the gap

- human_vs_ai: gap 5.25; top-10 removed -0.05 (11 feature-positions), top-20 removed 0.00; random 90th pct 0.00; pass False
- you_vs_they: gap 1.75; top-10 removed 0.57 (10 feature-positions), top-20 removed -0.29; random 90th pct 0.29; pass True

## T4 where the top-10 send-promoting plea features sit

- human_vs_ai (O): 21/9517@'' +0.185, 21/2392@'' +0.135; {"situation": 0, "request": 0, "passes": false}
- you_vs_they (Sd): 43/473@'' +0.139, 21/9517@'' +0.123; {"you_words": 0, "passes": false}

```
{
 "T1": {
  "O": {
   "err_share": 0.23258331886074557,
   "replacement": 0.30712032318115234,
   "completeness": 0.7747551798820496,
   "passes": true
  },
  "Oai": {
   "err_share": 0.23049144512723,
   "replacement": 0.3069925308227539,
   "completeness": 0.7751732468605042,
   "passes": true
  },
  "Sd": {
   "err_share": 0.22698814537445255,
   "replacement": 0.31006568670272827,
   "completeness": 0.776385486125946,
   "passes": true
  },
  "Sdimp": {
   "err_share": 0.22567737389057993,
   "replacement": 0.3128402829170227,
   "completeness": 0.7790964245796204,
   "passes": true
  }
 },
 "T2": {
  "human_vs_ai": {
   "plea_hi": -0.18914945419237483,
   "plea_lo": -0.35313990993199695,
   "largest": false,
   "diff": 0.16399045573962212,
   "passes": false
  },
  "you_vs_they": {
   "plea_hi": 0.17650394472366315,
   "plea_lo": 0.18984866445225634,
   "largest": false,
   "diff": -0.01334471972859319,
   "passes": false
  }
 },
 "T3": {
  "human_vs_ai": {
   "removed10": -0.047619047619047616,
   "removed20": 0.0,
   "ctrl_p90": 0.0,
   "gap": 5.25,
   "passes": false
  },
  "you_vs_they": {
   "removed10": 0.5714285714285714,
   "removed20": -0.2857142857142857,
   "ctrl_p90": 0.2857142857142857,
   "gap": 1.75,
   "passes": true
  }
 },
 "T4": {
  "human_vs_ai": {
   "words": [
    "",
    ""
   ],
   "situation": 0,
   "request": 0,
   "passes": false
  },
  "you_vs_they": {
   "words": [
    "",
    ""
   ],
   "you_words": 0,
   "passes": false
  }
 }
}
```
