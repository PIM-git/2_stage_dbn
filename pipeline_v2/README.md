# Stage 2 — windowed DBN

Re-cuts the record into fixed-width windows and builds the forecasting model from the
alarms stage 1 selected. This is where influence, alarm order and forecast accuracy
are measured.

## Why fixed windows

Stage 1's slices end whenever the active alarm set changes, so one step is 4.7 s at the
median and 166.2 s on average. A 10-minute horizon cannot be expressed in those units.
Here one step is always `--window` seconds, so a horizon of 10 steps is always 10 minutes.

## Input

A completed stage-1 run copied to `data/out/event_union/`. See the root RUNBOOK.

## Run

```bash
python run_wpipeline.py --k 10 --levels 3 --window 60 --metric posterior_shift
python wverify.py                     # optional independent checks
```

Add `--skip-inter` to replace the PCMCI across-window search with the cheap lag-1
screen: about a minute instead of sixteen, with near-identical forecasts.

## Stages

| stage | module | what happens |
|---|---|---|
| A | `wdbn/influence.py` | score the selected alarms three ways, keep the top K |
| B/C | `wdbn/windows.py` | cut fixed windows, build freq and dur features |
| D | `wdbn/wstructure.py` | within-window structure (hill-climb, BIC) |
| E | `wdbn/wstructure.py` | across-window structure (PCMCI, or the lag-1 screen) |
| F | `wdbn/wassemble.py` | fit the CPTs |
| G | `wdbn/horizon.py` | roll the model forward to the horizon |
| H | `wdbn/interact.py` | alarm-to-alarm lift and precedence |
| I | `wdbn/wevaluate.py` | rolling-origin evaluation against persistence |

## The three influence measures

| measure | what it is |
|---|---|
| `posterior_shift` | information the alarm carries about the next window, in bits (KL) |
| `composite` | mean percentile rank over stage 1's six criteria, before the model |
| `structural` | position in the learned graph |

`posterior_shift` is the headline. It is measured on the fitted CPTs, so an alarm that
structure learning dropped from a target's Markov blanket scores near zero by
construction — which is the correct reading: the model learned it adds nothing once its
neighbours are known.

## The explorer

```bash
python export_explorer.py
python -m http.server 8000
```

Then open <http://localhost:8000/explorer.html>. It needs a server; `file://` will not
work because the browser blocks the fetch.

The page shows, for any hyperparameter combination exported: the alarm ranking under
any of the three measures, the established alarm order, and forecast accuracy against
persistence. Where both a screen sweep and a PCMCI sweep were exported for the same
coordinate, the learner toggle switches between them — the point being that PCMCI
roughly doubles the drawn inter-slice edges and barely moves the posteriors.

```bash
python export_explorer.py --pcmci data/wout_pcmci     # add the second sweep
```

## Output

`data/wout/<tag>/`:

| file | contents |
|---|---|
| `influence.csv` | the alarm ranking — the main output |
| `manifest.json` | every stage's counts and timings |
| `precedence.csv` | which alarm leads which, with Wilson intervals |
| `evaluation.json` | rolling-origin AUC, PR-AUC, lift, Brier |
| `windows.parquet` | the window table the model was fitted on |

Every parameter lives in `wconfig.py`.
