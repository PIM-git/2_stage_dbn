# Stage 1 — event-sliced alarm selection

Turns the raw alarm, state and quantity logs into a scored, de-duplicated set of alarm
variables for stage 2. Nothing here forecasts; it decides what is worth forecasting with.

## Input

Four CSVs in `data/raw/`:

```
Alarms_F4420_Sema3_2025-07-21.csv        alarm events, start and end timestamps
States_F4420_Sema3_2025-07-21.csv        machine state changes
Qty_F4420_Sema3_2025-07-22.csv           parts produced and scrapped, cycle times
MeasurementData_F4420_Sema3_202507-22.csv
```

## Run

```bash
python run_pipeline.py --mode event --tag event_union
python verify.py                      # optional independent checks
```

## What it does

| stage | module | what happens |
|---|---|---|
| 1 | `dbn/ingest.py` | parse, repair timestamps, apply any alarm pre-filter |
| 2 | `dbn/slices.py` | cut the record where the active alarm set changes |
| 3 | `dbn/scoring.py` | score every identifier on six criteria |
| 4 | `dbn/variables.py` | rank, merge collinear identifiers, select the final set |
| 5 | `dbn/intra.py` | within-slice structure (hill-climb, BIC) |
| 6 | `dbn/inter.py` | across-slice edges |
| 7 | `dbn/assemble.py` | fit the CPTs, write `dbn_2tbn.pkl` |
| 8 | `dbn/regimes.py` | regime split |
| 9 | `dbn/infer.py` | queries |
| 10 | `dbn/validate.py` | model checks |
| 11 | `dbn/report.py` | `diagnostics.md` |
| 12 | `dbn/evaluate.py` | rolling-origin evaluation against baselines |

## Selection

144 identifiers reduce to 19 model variables:

- **144 → 87** keep identifiers with at least 5 events; below that the CPT is guesswork
- **87 → 60** keep the 60 best-scoring; the next step is expensive
- **60 → 28** merge identifiers that are almost always on together (Jaccard ≥ 0.55)
- **28 → 19** each merged group becomes one variable, plus machine state, cycle_slow
  and scrap for 22 in total

The six criteria are `frequency`, `intensity`, `f1`, `relevance`, `lift` and `prec_lo`,
each converted to a percentile rank and averaged. Five of the six correlate strongly
with how long an alarm stays on, so the union selection reserves slots for the top of
the `lift` ranking — otherwise a short but specific alarm could never be selected.

## Output

`data/out/` (and a copy under `data/out/<tag>/`):

| file | contents |
|---|---|
| `varset.json` | the selected variables and which identifiers each merges |
| `code_scores.csv` | every identifier's six scores and ranks |
| `dbn_2tbn.pkl` | the fitted two-slice network |
| `prefilter.json` | what any alarm filter removed |
| `diagnostics.md` | human-readable run summary |

Every parameter lives in `config.py`, each with the reasoning for its value.
