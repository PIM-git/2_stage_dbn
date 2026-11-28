"""Alarm-code scoring for Stage 3. Four independent criteria, all computed for every code, so
the selection step is a choice of ranking rather than a hard-coded frequency floor.

  frequency  episode count                        - how often it fires
  intensity  share of wall-clock time active      - duration-weighted; a 7-day alarm is not
                                                    the same event as a 2-second one
  f1         precision / recall of the code as an EARLY WARNING for a target event
             (active within LEAD_WINDOW_S before Fault onset / scrap)
  relevance  mutual information with Fault state and with scrap

All four are computed from raw timestamps or from a fixed 30 s scoring grid, never from the
final slice table, so variable selection is identical under both slicing modes and the
fixed-vs-event comparison isolates the slicing change alone.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.metrics import mutual_info_score

import config
from dbn.common import ns, log

# Node naming comes from the machine's own German alarm text - this is a naming aid for
# readability, not a source of structure, and no external dictionary is consulted.
FAMILY_KEYWORDS = {
    "clamp": ["spanner"], "laser": ["laser"], "safety": ["sicher", "zaun", "schutz", "nothalt"],
    "sensor": ["sensor", "lichtschranke", "kontrolle"], "rotary": ["drehtisch", "dreh", "rundschalt"],
    "delivery": ["liefer", "förder", "foerder", "transport", "band"], "drill": ["bohr", "spindel"],
    "pneumatic": ["druck", "luft", "pneumat", "vakuum"], "power": ["strom", "spannung", "motor", "antrieb", "umrichter"],
    "stop": ["halt", "stop", "stillstand", "taktende"], "marking": ["markier", "datamatrix", "stempel"],
}


def family(text: str) -> str:
    t = (text or "").lower()
    for f, ks in FAMILY_KEYWORDS.items():
        if any(k in t for k in ks):
            return f
    return "other"


# ----------------------------------------------------------------------------------
# targets for the supervised criteria
# ----------------------------------------------------------------------------------
def target_times(states: pd.DataFrame, qty: pd.DataFrame) -> dict[str, np.ndarray]:
    """Event instants we would like an alarm to warn about, in int64 ns."""
    s = states.sort_values("state_t")
    prev = s["state"].shift(1)
    onset = s.loc[(s["state"] == "Fault") & (prev != "Fault"), "state_t"]
    return {"fault_onset": ns(onset), "scrap": ns(qty.loc[qty["is_scrap"], "t"])}


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    """Wilson score lower bound on a proportion - the confidence-aware version of precision.

    This is the principled answer to "why not just rank by precision, and why exclude rare
    codes?". Raw precision cannot tell 1/1 from 25/25: both are 1.000, and 48 of the 144 codes
    in this dataset reach exactly 1.000, which is a 48-way tie, not a ranking. The lower bound
    builds the sample size into the number:

        n= 1, all hits -> 0.207      n= 6, all hits -> 0.610
        n= 3, all hits -> 0.438      n=20, all hits -> 0.839
        n= 5, all hits -> 0.566      n=50, all hits -> 0.929

    Measured on this data, the best lower bound among the 57 codes with fewer than 5 episodes
    is 0.510, while the 20th best among the codes that clear the guard is 0.581 - so removing
    the support guard entirely and ranking by this bound would select the SAME variables. The
    guard is not what excludes them; the statistics are.
    """
    if n <= 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, float((centre - half) / d))


def precision_recall(ep_start, ep_end, tgt, window_ns, span_ns):
    """Early-warning precision/recall for one code against one target set.

    recall    : fraction of target events with the code active in [t-W, t]
    precision : fraction of code episodes followed by a target within W of being active
    lift      : precision / the precision a Poisson-random target stream would give,
                so a long alarm is not rewarded merely for covering a lot of time
    """
    n_ep, n_tg = len(ep_start), len(tgt)
    if n_ep == 0 or n_tg == 0:
        return dict(precision=0.0, recall=0.0, f1=0.0, lift=0.0)

    t = np.sort(tgt)

    # recall: episode [s,e] covers target x iff s <= x <= e + 0 ... we want the code active
    # in the lead window [x-W, x], i.e. s <= x and e >= x - W.
    s_sorted = np.sort(ep_start)
    e_bywin = ep_end[np.argsort(ep_start)]
    # for each target, is there an episode with start <= x whose end >= x - W?
    # running max of end over episodes with start <= x
    run_max_end = np.maximum.accumulate(e_bywin) if n_ep else np.array([])
    idx = np.searchsorted(s_sorted, t, side="right") - 1
    covered = (idx >= 0) & (run_max_end[np.clip(idx, 0, n_ep - 1)] >= t - window_ns)
    recall = float(covered.mean())

    # precision: episode i hits iff some target lies in [s_i, e_i + W]
    lo = np.searchsorted(t, ep_start, side="left")
    hi = np.searchsorted(t, ep_end + window_ns, side="right")
    hits = hi > lo
    precision = float(hits.mean())

    # Poisson baseline: P(>=1 target in a window of length d+W) = 1 - exp(-rate*(d+W))
    rate = n_tg / max(span_ns, 1)
    length = (ep_end - ep_start).astype(float) + window_ns
    base = float(np.mean(1.0 - np.exp(-rate * length)))

    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return dict(precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4),
                lift=round(precision / base, 3) if base > 0 else 0.0)


# ----------------------------------------------------------------------------------
# the score table
# ----------------------------------------------------------------------------------
def score_codes(alarms, states, qty, cyc, grid, act, fault_vec, scrap_vec) -> pd.DataFrame:
    """One row per alarm code, every criterion as a column."""
    span_ns = int(ns(pd.Series([grid[-1]]))[0] - ns(pd.Series([grid[0]]))[0])
    tgts = target_times(states, qty)
    win = int(config.LEAD_WINDOW_S * 1e9)

    g = alarms.groupby("code")
    rows = []
    for code, a in g:
        s, e = ns(a["start"]), ns(a["end"])
        dur = a["dur_s"].to_numpy(float)
        rec = {
            "code": code,
            "atype": a["atype"].mode().iat[0] if len(a["atype"].mode()) else "",
            "part": a["part"].mode().iat[0] if len(a["part"].mode()) else "",
            "text": a["text"].mode().iat[0] if len(a["text"].mode()) else "",
            # --- frequency
            "events": int(len(a)),
            # --- intensity (duration-weighted)
            "total_s": round(float(dur.sum()), 1),
            "med_dur_s": round(float(np.median(dur)), 1),
            "p90_dur_s": round(float(np.percentile(dur, 90)), 1),
            "occupancy": round(float(dur.sum() * 1e9 / max(span_ns, 1)), 5),
        }
        # --- precision / recall per target
        for name, tt in tgts.items():
            pr = precision_recall(s, e, tt, win, span_ns)
            for k, v in pr.items():
                rec[f"{k}_{name}"] = v
            hits = int(round(pr["precision"] * len(a)))
            rec[f"prec_lo_{name}"] = round(wilson_lower(hits, len(a)), 4)
        rec["f1"] = round(max(rec[f"f1_{n}"] for n in tgts), 4)
        rec["best_pr_target"] = max(tgts, key=lambda n: rec[f"f1_{n}"])
        # --- relevance (MI on the fixed scoring grid)
        if code in act.columns:
            v = act[code].to_numpy()
            rec["mi_fault"] = round(float(mutual_info_score(v, fault_vec)), 6)
            rec["mi_scrap"] = round(float(mutual_info_score(v, scrap_vec)), 6)
        else:
            rec["mi_fault"] = rec["mi_scrap"] = 0.0
        rec["family"] = family(rec["text"])
        rows.append(rec)

    S = pd.DataFrame(rows)
    # criterion columns, each a single number per code
    S["frequency"] = S["events"]
    S["intensity"] = S["occupancy"]
    S["relevance"] = S[["mi_fault", "mi_scrap"]].max(axis=1)
    S["lift"] = S[[f"lift_{n}" for n in tgts]].max(axis=1)
    S["prec_lo"] = S[[f"prec_lo_{n}" for n in tgts]].max(axis=1)

    for c in config.CRITERIA:
        S[f"rank_{c}"] = S[c].rank(pct=True)
    S["composite"] = S[[f"rank_{c}" for c in config.CRITERIA]].mean(axis=1).round(4)
    S["rank_composite"] = S["composite"].rank(pct=True)

    # A flat mean over the five criteria is 4:1 duration-proxy to duration-corrected, so
    # `composite` selects the same variable set as plain `frequency` on this data. `balanced`
    # gives the two groups equal weight, so the long-running degradation indicators (spindle
    # warnings) and the rare high-precision triggers can both get in.
    prox = [f"rank_{c}" for c in config.DURATION_PROXY_CRITERIA if f"rank_{c}" in S.columns]
    corr = [f"rank_{c}" for c in config.DURATION_CORRECTED_CRITERIA if f"rank_{c}" in S.columns]
    if prox and corr:
        S["balanced"] = (0.5 * S[prox].mean(axis=1) + 0.5 * S[corr].mean(axis=1)).round(4)
    else:
        S["balanced"] = S["composite"]
    S["rank_balanced"] = S["balanced"].rank(pct=True)
    return S.sort_values("composite", ascending=False).reset_index(drop=True)


def duration_coupling(S: pd.DataFrame) -> dict:
    """Spearman correlation of each criterion with raw occupancy. A criterion near +1 is
    mostly re-expressing how long the alarm was active, which on this dataset is easy to do
    by accident - the point of reporting it is so the criteria are not described as
    independent when they are not."""
    return {c: round(float(S[c].corr(S["occupancy"], method="spearman")), 3)
            for c in config.CRITERIA + config.DERIVED_CRITERIA if c in S.columns}


def criterion_table(S: pd.DataFrame, k: int = 15) -> dict:
    """Top-k codes under each criterion, so the effect of the choice is visible."""
    out = {}
    base = ["code", "family", "events", "occupancy", "f1", "relevance", "composite"]
    for c in config.CRITERIA + config.DERIVED_CRITERIA:
        if c not in S.columns:
            continue          # e.g. "union" is a selection strategy, not a per-code score
        cols = base if c in base else base + [c]
        out[c] = S.nlargest(k, c)[cols].to_dict("records")
    return out
