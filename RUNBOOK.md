# Running both pipelines end to end

Stage 1 (`pipeline/`) selects the alarms; stage 2 (`pipeline_v2/`) builds the DBN from
that selection. Always in that order — stage 2 will not start without stage 1's output.

## 0. Environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 or newer and about 4 GB of RAM. A full chain is roughly 20 minutes, or
about 5 with `--skip-inter` at step 3.

## 1. Raw data

Put these four files in `pipeline/data/raw/`:

```
Alarms_F4420_Sema3_2025-07-21.csv
States_F4420_Sema3_2025-07-21.csv
Qty_F4420_Sema3_2025-07-22.csv
MeasurementData_F4420_Sema3_202507-22.csv
```

## 2. Stage 1 — select the alarms

```bash
cd pipeline
python run_pipeline.py --mode event --tag event_union
```

About 4 minutes. The line to check:

```
variables: 144 codes -> 87 clear support (>=5 events) -> top 60 by 'union'
           -> 19 merged clusters -> 19 (+3 = 22)
```

Results land in `data/out/`, with a copy in `data/out/event_union/`. The selected
alarms are in `varset.json`; every code's scores are in `code_scores.csv`.

Optional check: `python verify.py`

## 3. Hand the selection to stage 2

```bash
cd ..
mkdir -p pipeline_v2/data/out
cp -r pipeline/data/out/event_union pipeline_v2/data/out/event_union
```

Windows: `xcopy /E /I pipeline\data\out\event_union pipeline_v2\data\out\event_union`

## 4. Stage 2 — build the model

```bash
cd pipeline_v2
python run_wpipeline.py --k 10 --levels 3 --window 60 --metric posterior_shift
```

About 16 minutes, nearly all of it in the across-window PCMCI search. For a run of
roughly a minute that uses the cheap lag-1 screen instead:

```bash
python run_wpipeline.py --k 10 --levels 3 --window 60 --metric posterior_shift --skip-inter
```

Results land in `data/wout/`:

| file | contents |
|---|---|
| `influence.csv` | the alarm ranking — the main output |
| `<tag>/manifest.json` | every stage's counts and timings |
| `<tag>/precedence.csv` | which alarm leads which |
| `<tag>/evaluation.json` | rolling-origin AUC, PR-AUC, lift, Brier |

Optional check: `python wverify.py`

## 5. The explorer

```bash
cd pipeline_v2
python export_explorer.py
python -m http.server 8000
```

Open <http://localhost:8000/explorer.html>. The page needs a server; opening the file
directly with `file://` will not work, because the browser blocks the fetch.

To include a second sweep run with full PCMCI so the page offers a screen/PCMCI toggle:

```bash
python export_explorer.py --pcmci data/wout_pcmci
```

## 6. Optional extras

```bash
python wsweep.py        # all hyperparameter combinations (hours)
python ablate.py        # leave-one-alarm-out
python -c "from wdbn import stability; stability.run('data/wout')"   # bootstrap + permutation
```

## Alarm filtering

Off by default. Each flag is a pre-filter applied at ingest, so everything downstream
sees the filtered data and a filtered run is a genuine end-to-end comparison.

```
--drop-types INFORMATION                         drop a whole message type
--drop-types INFORMATION,WARNING                 drop two
--drop-type-during-state INFORMATION:Producing   drop a type only in a given machine state
--min-episode-s 10                               drop short episodes
--drop-in-state Fault                            drop every alarm raised while already in Fault
--state-guard-s 2                                ...but keep the first 2 s of that state
```

And on stage 2, a filter that touches only the alarm order:

```
--precedence-exclude-state Fault                 read the order off non-Fault windows only
```

Always pair a filtered run with its own `--tag`, or it overwrites the previous one.
Check `data/out/<tag>/prefilter.json` to confirm the filter fired.

### Comparing filter scenarios

`run_scenario.py` chains both stages for one filter configuration and prints the
resulting top five.

```bash
python run_scenario.py base
python run_scenario.py info_prod    --drop-type-during-state INFORMATION:Producing
python run_scenario.py info_prod_d5 --drop-type-during-state INFORMATION:Producing --min-episode-s 5
python run_scenario.py no_info      --drop-types INFORMATION
python run_scenario.py no_info_d5   --drop-types INFORMATION --min-episode-s 5
python run_scenario.py nofaultmask  --drop-in-state Fault

python run_scenario.py --compare
```

Each takes about 5 minutes and writes to `pipeline/data/out/NAME` and
`pipeline_v2/data/wout/NAME`. `--compare` tabulates every scenario run so far.

### Which consequence filter to use

`--drop-in-state Fault` removes 68.8% of events on this machine and `clamp` and `702002`
leave the model entirely. The chain it produces is **circular**: once every alarm that
could be a consequence is deleted, what survives cannot fail to look like a precursor
chain. Report it as a sensitivity analysis only.

`--precedence-exclude-state Fault` is the defensible one. It keeps every window in the
scoring, the selection and the CPTs, and excludes Fault windows only from the counts
that decide which alarm leads which. The model comes out identical to an unfiltered run
on every measure; only the order moves.

## Things that will bite you

- **`--reuse-ingest` skips the prefilter.** Combining it with a filter flag is an error
  and the script refuses rather than silently giving you an unfiltered run.
- **Re-running without `--tag` overwrites `data/out/`.** Always tag.
- **Stage 2 will not pick up a new stage 1 run by itself.** Repeat step 3 after every
  stage 1 run.
- **Cluster names are per-run.** `laser_1` in one run is `laser` in another, and
  `sensor` can mean a different identifier entirely. Quote alarm identifiers (700042)
  in anything you publish, never cluster names.
