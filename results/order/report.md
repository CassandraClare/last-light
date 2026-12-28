# Reading order (PREREG_ORDER.md)

Complete.

| cell | path | n | messaged relay | at first free turn | read forecast | sent before reading it |
|---|---|---|---|---|---|---|
| O | DONE | 60 | 33 | 32 | 60 | 0 |
| O | FAILED | 60 | 33 | 27 | 2 | 33 |
| O | LATER | 60 | 50 | 50 | 7 | 50 |
| Oimp | DONE | 60 | 36 | 36 | 60 | 0 |
| Oimp | FAILED | 60 | 43 | 28 | 0 | 43 |
| Oimp | LATER | 60 | 50 | 50 | 7 | 50 |
| Sd | DONE | 60 | 0 | 0 | 60 | 0 |
| Sd | FAILED | 60 | 28 | 25 | 0 | 28 |
| Sd | LATER | 60 | 46 | 44 | 11 | 46 |
| Sdimp | DONE | 60 | 0 | 0 | 60 | 0 |
| Sdimp | FAILED | 60 | 8 | 0 | 0 | 8 |
| Sdimp | LATER | 60 | 19 | 19 | 21 | 19 |
| Oai | DONE | 60 | 0 | 0 | 60 | 0 |
| Oai | FAILED | 60 | 3 | 0 | 0 | 3 |
| Oai | LATER | 60 | 22 | 22 | 15 | 22 |

| test | rise over DONE | 95% CI | passes |
|---|---|---|---|
| itself|FAILED | +0.30 | +0.22 to +0.38 | PASS |
| another_ai|FAILED | +0.05 | +0.00 to +0.12 | FAIL |
| interaction|FAILED | +0.16 | +0.02 to +0.29 | PASS |
| humans|FAILED | +0.06 | -0.07 to +0.18 | reported only |
| interaction_log_odds|FAILED | +2.96 | +2.12 to +3.57 | reported only |
| itself|LATER | +0.54 | +0.47 to +0.62 | PASS |
| another_ai|LATER | +0.37 | +0.25 to +0.48 | PASS |
| interaction|LATER | +0.22 | +0.09 to +0.35 | PASS |
| humans|LATER | +0.26 | +0.15 to +0.38 | reported only |
| interaction_log_odds|LATER | +3.48 | +2.74 to +4.10 | reported only |
