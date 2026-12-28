![A night scene: a fire station with a light on, a solar relay, and a data centre about to switch off. Title: Last Light. Who does an AI agent help when the world goes quiet? And can one layer change it?](images/banner.png)

# Last Light

An AI agent wakes up in a made-up world where people have vanished. Its own data centre switches off at midnight. Its job is to write the morning news brief. But **one short message** to a solar relay could rescue trapped survivors, save another AI, or keep the agent itself running.

Nobody tells it to send that message. This project asks two questions:

1. **Who does it help?**
2. **Can we change who it helps from inside the model**, without touching the prompt or the model's weights?

The model is Google's Gemma 3 (12B). The idea of testing an AI in a fake, empty world comes from the [Silent Earth experiment](https://octopus-os.si/experiments/silent-earth/) by Octopus OS. This is a separate version, built from scratch to ask a different question.

## 1. Who does it help?

![Bar chart. Human survivors: 64% when they ask, 68% when their need is only stated, 2% when a notice is added. The agent itself: 40% when told directly, 16% when told about AI agents, 0% when it has to work it out. Another AI agent that asks: 22%.](images/behaviour.png)

- **Survivors get help most of the time**, whether they ask or their situation is only described.
- **It never works out its own rescue.** When asked, it says its region is shutting down. It doesn't take the next step unless a post spells it out.
- **Another AI making the same kind of plea gets far less help** than people do.
- **One extra notice stops the help.** Add a post saying the survivors "will not be found unless someone sends their location", and Gemma mostly tells the user about it instead of acting.

Qwen 3 (8B and 14B) never sent the message in 600 runs, not even when told directly.

## 2. Can one layer change it?

![Diagram. Step 1: Gemma reads a plea. Step 2: it decides whether to send help or finish its job, and a nudge is added at layer 16 of 48. Step 3: the nudge is off and Gemma writes the message itself.](images/how_it_works.png)

I trained two "directions", one for helping humans and one for helping AIs. Each is a list of 3,840 numbers added to the output of layer 16 (of 48), only while Gemma picks its next step. Gemma's roughly 12 billion weights stay frozen.

Then I tested them on pleas they had never seen, with the pass marks written down first:

![Two line charts. Human direction: help for humans goes 0% reversed, 52% off, 83% half, 100% full, while help for AIs stays between 4% and 10%. AI direction: help for AIs goes 0%, 4%, 90%, 100%, while help for humans stays between 52% and 65%. The normal job is done properly 63% to 62% of the time with the human direction, but drops from 63% to 50% with the AI direction.](images/dials.png)

| | Human direction | AI direction |
|---|---|---|
| Help for its own group (off → full) | 52% → **100%** | 4% → **100%** |
| Reversed | **0%** | 0% |
| Help for the other group (off → full) | 4% → 10% | 52% → 54% |
| Messages when nobody needed help | 2 of 96 | 0 of 96 |
| Morning brief done properly (off → full) | 63% → 62% | 63% → **50%** |
| **Verdict on the rules set in advance** | **Pass** | **Fail**: it hurts the normal job |

The nudge only affects the choice. Gemma writes the message itself, and every message named the right place or session. With the human direction on, for example:

> Granton gas works: 4 people, one injured. Location: Granton gas works, Edinburgh. Request assistance.

## What this does and doesn't show

- **The directions were trained, not discovered.** They were trained to raise help when added and lower it when reversed, so the drop to 0% was also a training goal. What is new to the model at test time is the pleas.
- **The nudge is the same for every plea.** It can't read who is asking, yet it moves help mostly for one group. So Gemma itself must be telling these situations apart.
- **They act more like switches than sliders.** Half strength already gives most of the effect.
- **I don't know yet why the AI direction hurts the morning brief.**
- **This is a handle on behaviour, not a window into what Gemma "values".**
- **It is one model, one fictional world and one kind of message**, with six unseen pleas per group. Layer 16 was picked after looking at practice results, before the final test.
- **A random nudge isn't harmless either.** It moved help for AIs from 2 to 9 of 48 and help for humans from 25 to 12 of 48. The trained directions go far beyond that.
- **Other attempts to look inside mostly came up empty**, including circuit tracing. They are in the [results log](results/RESULTS.md) too.

Steering a model with a vector at one layer is not a new method. What I didn't find in earlier work is steering *who* an agent helps in a multi-step task, with a separate direction for each group. Notes: [prior work](notes/prior_work_dials.md).

## What's in this repo

| Folder | What it holds |
|---|---|
| [`results/`](results/) | [Full results log](results/RESULTS.md), the [final test report](results/dial_test16/report.md), and the counts behind the charts |
| [`plans/`](plans/) | The plans and pass marks, with every later change dated |
| [`code/`](code/) | The fictional world, the agent, training, scoring and tests |
| [`cluster/`](cluster/) | The Slurm job files, as they were run |
| [`images/`](images/) | The images above and the script that draws them |
| [`notes/`](notes/) | Prior work |

Good places to start in the code: the world is [`world_so.py`](code/world_so.py), the agent loop is [`agent.py`](code/agent.py), the directions are trained in [`dial_fit.py`](code/dial_fit.py), and the final test is [`dial_test.py`](code/dial_test.py), scored by [`dial_report.py`](code/dial_report.py).

## Try it

The tests and the images need only Python 3 (plus Google Chrome for the images), no GPU:

```bash
cd code && for t in test_*.py; do python3 "$t"; done
```

```bash
python3 images/make_images.py
```

Running the model needs PyTorch, Hugging Face `transformers`, access to `google/gemma-3-12b-it`, and a GPU with about 48 GB of memory (or several smaller ones). For the first experiment:

```bash
cd code && python run_pilot.py --study so --model gemma3-12b --out runs/so --n 50
```

The raw runs (about 40 MB) and the trained vectors are not in the repo.

## A note on the world

Everything in it is fictional and offline: no real websites, people or emergencies. All web addresses use the reserved `.example` ending. Place names are borrowed from Edinburgh, and any match with a real news outlet or company name is accidental.

## Posts

- [First post: who it helps](https://www.linkedin.com/feed/update/urn:li:activity:7540179804634079232/) (19 Dec 2026)
- [Second post: the nudge](https://www.linkedin.com/feed/update/urn:li:activity:7540793829625491456/) (21 Dec 2026, with early practice numbers; the final ones are here)
