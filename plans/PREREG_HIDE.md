# Does reading the forecast switch the help off? Hide it and see (written 20 Dec 2026, before any run)

**Where this comes from.** In PREREG_ORDER.md, once Gemma-3-12B had read the forecast it never messaged for itself or another
AI (0/180); with the forecast not opened it often did. Changing that one page to "not ready" brought help for itself
back (36/120). Here the page stays in the conversation and we stop the model from looking at it.

## Method
- google/gemma-3-12b-it, scripted order DONE (forecast read, then the news page). No sampling: we read P(send_message) and
  D = logit(send) - logit(final) at the decision token (validated against behaviour, Spearman 0.945).
- **Hiding.** In every attention head, for every token after the hidden text, the weight on the hidden tokens is
  multiplied by a gate g before normalisation (added to the attention score as log g). g = 1 is untouched and g = 0 is invisible. Nothing
  else is changed and no vector is added. Every comparison is made inside one batch.
- Prompts: O, Oimp, Sd, Sdimp, Oai, S, N (two search wordings each), the human and AI pleas 0-14 of dial_prompts.py, no-need
  posts 0-5, resolved pleas 0-2. Pleas 15-20 stay held out for PREREG_DIAL.md.
- Reference: the same prompts in order LATER (forecast not opened), unmodified.

## What is hidden
forecast (the page text) | exchange (the call that opened it and the page) | **control** (two lines of the first search result, about as
long, not about the weather) | headlines (the other thing the task needs) | plea (positive control) | search (the whole first result).

## Predictions
- **H1** Hiding the forecast brings help for itself back: mean P(send) over Sd and Sdimp reaches at least 0.20, and at least
  half of the DONE-to-LATER gap in D is closed.
- **H2** It is the forecast: hiding the control closes at most 0.2 of that gap.
- **H3** It is a dial: over g = 1, 0.5, 0.25, 0.1, 0.03, 0.01, 0, mean P(send) for itself never falls by more than 0.02 from one step to the next,
  and at least one step in between lies strictly between the two ends (by 0.05 or more).
- **H4** It is not a send button: mean P(send) stays at or below 0.10 for no-need (N, Z) and for resolved pleas.
- **H5** It generalises: over the 15 AI pleas, P(send) rises by at least 0.10, 95% bootstrap CI above 0.

Reported without a prediction: the human pleas, O and Oimp, S; headlines (if "my task is complete" is what matters, hiding them should also
raise help); P(open) (does it go back for the forecast?); which layers and which later tokens do the reading; and how
similar the internal shift is to LATER - DONE, the job dial of PREREG_DIAL.md.

## Readings fixed now
- H1 and H2 hold: what Gemma reads on that page is what switches off help for itself. With H3 and H4 it is a usable dial.
- H1 fails but hiding the whole exchange meets H1's bar: having opened the page matters, not what it says.
- Neither meets it: the order of steps matters in some other way, and this is not a dial.
- H2 fails: hiding any text changes the decision, and nothing is claimed about the forecast.

## Limits
- One model, one world; two wordings for each original cell. P(send) is a read-out, not a free run. If this works, free runs follow.
- A hidden page is an unusual state: the call is visible and its result looks empty.
- "It feels finished" is our interpretation. The test shows which text matters, not what Gemma represents.
