"""Central configuration for the ReMAIntAIn DBN pipeline (SEMA3, data-driven, no external dictionary).

Two things are switchable from here, and both are the subject of this round's experiment:

  SLICING_MODE        how time is cut into slices  ("fixed" grid vs "event" = alarm-duration driven)
  SELECTION_CRITERION how the 144 alarm codes are reduced to a workable variable set
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"       # put the 4 SEMA3 CSVs here
OUT_DIR = ROOT / "data" / "out"       # clean parquet + results land here
TZ = "Europe/Vienna"                  # window is fully CEST (+02:00)

# ----------------------------------------------------------------------------------
# Stage 4 - slicing
# ----------------------------------------------------------------------------------
# "fixed" : regular grid of CYCLE_S seconds (the original approach).
# "event" : slice boundaries are alarm start/end and state-change instants, so every slice
#           holds exactly one constant alarm configuration and its width IS that
#           configuration's duration. A 7-day alarm becomes ONE row instead of ~20 000.
SLICING_MODE = "event"
CYCLE_S = 30.0                        # nominal production cycle (s); fixed-grid slice width
SLICE_MULTIPLIERS = [0.5, 1.0, 2.0]   # fixed-mode widths tested: 15 / 30 / 60 s
MIN_SLICE_S = 0.5                     # event mode: drop slices shorter than this (boundary noise)

# Event mode exposes slice duration as a variable ("dwell"). This is the node that only
# duration-based slicing can give you. Binned, because the DBN is discrete.
EVENT_ADD_DWELL = True
DWELL_BIN_EDGES = [0, 2, 10, 60, 600, float("inf")]
DWELL_BIN_LABELS = ["instant", "brief", "short", "medium", "long"]

# Event slices have unequal width, so "did any scrap occur in this slice?" is length-biased:
# P(scrap) measured 0.004 in sub-10s slices and 0.607 in >600s slices, purely because a long
# slice contains more cycles.
#
#   "presence" scrap = any scrap in the slice.           Badly length-biased (r = +0.167).
#   "rate"     scrap = scrap fraction above base rate.   Looks better (r = +0.087) but is a
#              MIRAGE: 91.7 % of event slices contain no production at all, and the chance a
#              slice contains any production runs from 0.008 (instant) to 0.638 (long). The
#              zero-production slices are scored 0, which is "nothing was made", not "quality
#              was fine". Among slices that did produce, the bias is still there (r = +0.115).
#   "ternary"  scrap in {none, normal, high}: "none" IS the no-production case, made an explicit
#              state instead of being hidden inside 0. The model then conditions on whether the
#              symptom was observable at all, which separates "long slices produce nothing" from
#              "long slices produce bad parts". This is the defensible option on unequal slices.
EVENT_SYMPTOM_MODE = "ternary"        # "ternary" | "rate" | "presence"
SYMPTOM_STATE_NONE = "none"           # no production in the slice -> symptom unobservable
SYMPTOM_STATE_OK = "normal"
SYMPTOM_STATE_HIGH = "high"           # above the global base rate

# ----------------------------------------------------------------------------------
# Stage 3 - variable selection
# ----------------------------------------------------------------------------------
# A code must clear this to be eligible as a NODE. This is a support guard, not a selection
# criterion. Two independent reasons it exists, both measured on this data:
#
#  1. Estimability, which is the binding one. A code with 4 episodes is active in ~4 of 15,139
#     slices (0.026 %). Conditioned on even ONE binary parent, a CPT cell then holds ~2
#     observations, so the BDeu prior dominates and the node's table returns the prior rather
#     than the data. That is exactly the defect the audit found and fixed (0.70 % occupancy);
#     admitting rare nodes recreates it.
#  2. It changes nothing anyway. Ranking by the Wilson lower bound on precision instead (see
#     scoring.wilson_lower) selects the SAME variables: the best bound among the 57 sub-5-event
#     codes is 0.510, the 20th best among eligible codes is 0.581.
#
# The set dropped is 39.6 % of distinct codes but only 0.97 % of alarm events: vocabulary, not
# data. The guard is also not conservative in practice - the current selection includes codes
# with n = 5, 6, 6 and 7.
MIN_CODE_EVENTS = 5

# ----------------------------------------------------------------------------------
# Alarm pre-filtering, for comparison with the ESREL curation framework.
#
# All three are OFF by default, because measurement says they cost accuracy on this
# machine: the control system's message type is a poor guide to predictive value here.
# Our two highest-influence alarms are 700061 (INFORMATION) and 700005 (WARNING), and
# dropping INFORMATION + WARNING retains only 48.6 % of the selected codes.
#
# DROP_MESSAGE_TYPES         drop every episode of these types outright (paper Filter 1/2)
# DROP_TYPE_DURING_STATE     drop episodes of <type> only while the machine is in <state>
#                            (the narrow filter: ("INFORMATION", "Producing") removes 446
#                            episodes, 3.78 % of the log)
# MIN_EPISODE_S              drop episodes shorter than this (paper duration-based filter)
DROP_MESSAGE_TYPES: list[str] = []
DROP_TYPE_DURING_STATE: tuple[str, str] | None = None
MIN_EPISODE_S = 0.0

# "frequency"  episode count                     (the original, naive)
# "intensity"  share of wall-clock time active    (duration-weighted: a long alarm matters)
# "f1"         precision/recall as an early-warning signal for Fault onset / scrap
# "relevance"  mutual information with Fault / scrap
# "lift"       precision over the Poisson baseline for an episode of that length - the only
#              criterion that is NOT a duration proxy (Spearman vs occupancy: intensity +1.00,
#              relevance +0.92, frequency +0.71, f1 +0.69, but lift -0.75). It was computed and
#              then never used, which made the four-criteria set far less independent than
#              claimed. Including it is what actually decorrelates the composite.
# "composite"  flat mean percentile rank across the five above. NOTE: four of the five are
#              duration proxies, so on this data `composite` selects exactly the same variable
#              set as plain `frequency`.
# "balanced"   duration-proxy group and duration-corrected group weighted 50/50. Achieves
#              duration coupling r=+0.05, but overshoots: `lift` at half the weight evicts
#              `clamp` and the spindle codes, i.e. it trades one bias for the opposite one.
# "union"      the honest answer, and the default. The two signal classes in this dataset are
#              not commensurable on one scale: slow degradation indicators (spindle warnings,
#              active for hours, high occupancy, low lift) and rare high-precision triggers
#              (fire 6-26 times, precision 0.73-1.00 for Fault onset, near-zero occupancy).
#              Ranking forces a choice between them; `union` reserves UNION_LIFT_SLOTS of the
#              variable budget for the lift class and fills the rest by composite, so the
#              model carries both.
SELECTION_CRITERION = "union"
CRITERIA = ["frequency", "intensity", "f1", "relevance", "lift", "prec_lo"]
DERIVED_CRITERIA = ["composite", "balanced", "union"]
DURATION_PROXY_CRITERIA = ["frequency", "intensity", "f1", "relevance"]
DURATION_CORRECTED_CRITERIA = ["lift"]
UNION_LIFT_SLOTS = 6                  # variables reserved for the high-precision/low-occupancy class

PRE_MERGE_TOP_K = 60                  # codes carried into the Jaccard merge
JACCARD_MERGE = 0.55                  # merge codes whose co-activity Jaccard >= this
TOP_N_VARIABLES = 22                  # final variable set (incl. state, cycle_slow, scrap)

# precision / recall framing: an alarm "predicts" a target if it is active within
# LEAD_WINDOW_S *before* the target event. That makes it an early-warning score
# rather than a co-occurrence score.
LEAD_WINDOW_S = 300.0
PR_TARGETS = ["fault_onset", "scrap"]

# ----------------------------------------------------------------------------------
# Stages 5-8 - structure learning
# ----------------------------------------------------------------------------------
INTRA_SCORE = "bic-d"                 # pgmpy hill-climb score
INTRA_MAX_INDEGREE = 4
TAU_MAX = 5                           # inter-slice max lag (slices)
PC_ALPHA = 0.005                      # PCMCI significance
INTER_MIN_ACTIVE = 0.02               # drop ultra-sparse nodes from inter stage
INTER_MAX_SAMPLES = 40000             # contiguous slice cap for PCMCI tractability
INTER_MAX_CONDS_DIM = 3
INTER_MIN_ABS_VAL = 0.03
REGIME_STATES = ["Producing", "Fault"]

# Stage 7 in-degree bound. INTRA_MAX_INDEGREE only bounds the intra search; the assembled
# 2-TBN unions intra parents, inter parents and the persistence loop, so in-degree used to
# blow up (sensor@t1 reached 15 parents = 737 280 CPT cells, 0.14 % of them occupied - those
# CPTs were returning the BDeu prior, not the data). Keep only the strongest PCMCI parents.
INTER_MAX_PARENTS = 3                 # per target node, ranked by |PCMCI val|
CPT_MIN_OCCUPANCY = 0.02              # validation warns below this occupied-cell fraction

# A 2-TBN pairs slice t with t+1 and fits CPTs on consecutive slices. Wiring a lag-5 PCMCI
# finding as a t0->t1 edge fits it at the wrong offset, and 39 of 97 pairs had their strongest
# lag at 2-5. Keep lag 1 in the transition model; higher lags are still reported from
# inter.json as early-warning findings, they are just not claimed as one-step transitions.
ASSEMBLE_LAG1_ONLY = True

# `state` is a 6-level UNORDERED categorical. Feeding it to PCMCI's linear ParCorr as integer
# category codes makes every result depend on the arbitrary alphabetical ordering: across 200
# random relabelings the lag-1 correlation of `sensor` with `state` spanned -0.625..+0.611 and
# was positive in only 47 % of them. One-hot encoding gives ParCorr a set of binary indicators,
# where the sign is meaningful. Edges are mapped back to `state` for assembly, with the level
# that drove them recorded on the edge.
INTER_ONEHOT_STATE = True

# Symptom / outcome nodes: no edges from a symptom to a non-symptom (the one causal-role prior).
# Edges BETWEEN symptoms are allowed, because "a slow cycle yields a bad part" is one of the
# findings this project is looking for. Within a slice both symptoms are aggregates over the
# same interval, so their direction is not identifiable from the data and hill-climb picks one
# arbitrarily (it chose scrap -> cycle_slow, which is backwards). SYMPTOM_ORDER fixes the
# direction to the physically sensible one: edges may only run forward along this list.
SYMPTOMS = ["cycle_slow", "scrap"]
SYMPTOM_ORDER = ["cycle_slow", "scrap"]

# ----------------------------------------------------------------------------------
# Stage 12 - held-out evaluation
# ----------------------------------------------------------------------------------
# Chronological, never random: adjacent slices are strongly autocorrelated, so a shuffled
# split would let the model see the answer either side of each test point.
# Three-way chronological split. The middle window exists because the raw DBN ranks well but
# is badly over-confident: measured on a 75/25 split, cycle_slow's top risk bin predicted
# 0.206 where only 0.120 occurred, and the 0.063 bin observed 0.0095. BDeu pulls sparse CPT
# cells toward uniform and the windows are not identically distributed. An isotonic calibrator
# is fit on EVAL_CALIB_FRAC - held out from training, and still never touching the test window.
# Isotonic is monotone so it preserves the ranking, but it is a STEP function and introduces
# ties, which can move AUC a little in either direction. Its real job is the magnitudes:
# measured expected calibration error fell 0.117 -> 0.053 for Fault and 0.0076 -> 0.0049 for
# cycle_slow. Caveat: this window is short, so the calibrator is fit on limited data.
EVAL_TRAIN_FRAC = 0.60
EVAL_CALIB_FRAC = 0.15                # the remaining 0.25 is the test window
EVAL_CALIBRATION_BINS = 5

RAW_FILES = {"alarms": "Alarms", "states": "States", "qty": "Qty", "meas": "Measurement"}
