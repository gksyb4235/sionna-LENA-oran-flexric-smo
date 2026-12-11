"""Extract observed native 60-second targets; never replace missing KPIs by zero.

Pooling follows GNN_experiments/benchmark/data.py:aggregate_sufficient and
agora/transition_study/prepare.py:extract. The RSRP P10 is pooled over UE samples,
as in GNN_experiments/unique1000/data.py:reconstruct. These source modules and
Results/4_Result/code/vendor/raw_slots.py depend on pandas; this adapter uses
their sufficient-statistic formulas with only csv and NumPy.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from core import CELLS, PARAMETERS, TARGETS

P_COLUMNS = ["tx_power_dbm", "ret_tilt_deg", "cio_bias_db", "ttt_ms", "hysteresis_db"]
RATIOS = [(0, "delivered_megabits_interval", "interval_s", 1),
          (1, "prb_used_reg", "prb_capacity_reg", 100),
          (2, "tb_corrupt_interval", "tb_total_interval", 100)]
EVENTS = [(5, "ho_attempts_interval"), (6, "pingpongs_interval"),
          (7, "rlfs_interval"), (9, "ho_successes_interval")]
DELAY_BINS = ["delay_bin_100_200ms_count", "delay_bin_200_500ms_count",
              "delay_bin_500_1000ms_count", "delay_bin_gt_1000ms_count"]


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def rows(path, start, end, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required CSV columns: {path.name}")
        for row in reader:
            time = numeric(row["time_s"])
            if not np.isfinite(time):
                raise ValueError(f"Nonfinite timestamp: {path.name}")
            if start <= time < end:
                if time % 1 != .5 or numeric(row["interval_s"]) != 1:
                    raise ValueError(f"Expected one-second half-second grid: {path.name}")
                yield int(time) - start, row


def verify_controls(control_seconds, horizon, timing="static", expected_controls=None):
    control_seconds=np.asarray(control_seconds,float)
    if timing not in ("static","slotwise") or control_seconds.shape!=(horizon*60,11) or not np.isfinite(control_seconds).all():
        raise ValueError("Invalid observed control grid or timing mode")
    if timing=="static" and not np.allclose(control_seconds,control_seconds[:1],rtol=0,atol=1e-5):
        raise ValueError("Static observation window contains a control change")
    controls=control_seconds.reshape(horizon,60,11)[:,0].copy()
    if not np.allclose(control_seconds.reshape(horizon,60,11),controls[:,None,:],rtol=0,atol=1e-5):
        raise ValueError("Control changed inside a 60-second observation slot")
    if expected_controls is not None:
        expected=np.asarray(expected_controls,float)
        if expected.shape!=(horizon,11) or not np.isfinite(expected).all() or not np.allclose(controls,expected,rtol=0,atol=1e-5):
            raise ValueError("Observed controls do not match the planned schedule")
    return controls


def extract(directory, start_s=180, horizon_slots=6, *, diagnostics=None, timing="static", expected_controls=None):
    """Return (kpis[H,3,11], valid[H,3,11], actual_controls[H,11]).

    Structural grid/control errors raise ValueError with a reason. Undefined or
    incomplete numeric KPIs remain NaN/False. Optional diagnostics receives the
    per-KPI reasons, observed coverage and static readback verification result.
    """
    if type(start_s) is not int or start_s < 0 or start_s % 60 or type(horizon_slots) is not int or not 1 <= horizon_slots <= 12:
        raise ValueError("start_s must be a nonnegative minute and horizon_slots in [1,12]")
    if timing not in ("static","slotwise"):
        raise ValueError("timing must be static or slotwise")
    directory = Path(directory)
    seconds, h = horizon_slots * 60, horizon_slots
    columns = list(dict.fromkeys(P_COLUMNS + [c for _, n, d, _ in RATIOS for c in (n, d)]
                    + [c for _, c in EVENTS] + ["sinr_avg_linear_db", "sinr_sample_count"]))
    values = np.full((seconds, 3, len(columns)), np.nan)
    seen = np.zeros((seconds, 3), bool)
    for second, row in rows(directory / "cell_kpi.csv", start_s, start_s+seconds, ["time_s", "cell_id", *columns]):
        cell = numeric(row["cell_id"])
        if cell not in (1, 2, 3):
            raise ValueError("Invalid cell ID in observed grid")
        cell = int(cell)-1
        if seen[second, cell]:
            raise ValueError("Duplicate observed cell/time grid coordinate")
        values[second, cell] = [numeric(row[c]) for c in columns]
        seen[second, cell] = True
    if not seen.all():
        raise ValueError(f"Incomplete observed cell grid: {int(seen.sum())}/{seconds*3} rows")
    raw = {c: values[..., j] for j, c in enumerate(columns)}
    local = np.stack([raw[c] for c in P_COLUMNS], -1)
    if not np.isfinite(local).all():
        raise ValueError("Nonfinite control readback")
    if not np.allclose(local[:, :, 3:], local[:, :1, 3:], rtol=0, atol=1e-5):
        raise ValueError("TTT/HYS control readback is not shared across cells")
    control_seconds = np.concatenate([local[:, :, j] for j in range(3)] + [local[:, 0, 3:]], -1)
    controls=verify_controls(control_seconds,h,timing,expected_controls)
    kpis = np.full((h, 3, len(TARGETS)), np.nan)
    sums = lambda array: np.asarray(array).reshape(h, 60, 3).sum(1)
    reasons = {}
    for index, numerator, denominator, factor in RATIOS:
        n, d = sums(raw[numerator]), sums(raw[denominator])
        np.divide(factor*n, d, out=kpis[..., index], where=np.isfinite(n) & np.isfinite(d) & (d > 0))
        reasons[index] = "nonfinite_sufficient_statistics_or_nonpositive_denominator"
    sinr_valid = np.isfinite(raw["sinr_avg_linear_db"]) & np.isfinite(raw["sinr_sample_count"]) & (raw["sinr_sample_count"] > 0)
    weights = np.where(sinr_valid, raw["sinr_sample_count"], 0)
    n, d = sums(np.where(sinr_valid, raw["sinr_avg_linear_db"], 0)*weights), sums(weights)
    np.divide(n, d, out=kpis[..., 4], where=d > 0)
    reasons[4] = "no_valid_weighted_sinr_samples"
    for index, column in EVENTS:
        kpis[..., index] = sums(raw[column])
        reasons[index] = "nonfinite_event_counts"
    radio = [[[] for _ in CELLS] for _ in range(h)]
    delay = np.zeros((h, 3, 2))
    ue_seen, identities, ue_count = np.zeros(seconds, bool), set(), 0
    required = ["time_s", "interval_s", "session_uid", "serving_cell_id", "rsrp_serving_dbm", "delay_samples_interval", *DELAY_BINS]
    for second, row in rows(directory / "ue_kpi.csv", start_s, start_s+seconds, required):
        uid = row["session_uid"]
        if not uid or (second, uid) in identities:
            raise ValueError("Missing or duplicate observed UE time/session identity")
        identities.add((second, uid))
        ue_seen[second] = True
        ue_count += 1
        cell = numeric(row["serving_cell_id"])
        if not np.isfinite(cell) or not cell.is_integer():
            raise ValueError("Invalid serving cell ID")
        if cell not in (1, 2, 3):
            continue
        cell, slot = int(cell)-1, second//60
        rsrp = numeric(row["rsrp_serving_dbm"])
        if np.isfinite(rsrp) and -200 <= rsrp <= 0:
            radio[slot][cell].append(rsrp)
        delay[slot, cell] += [sum(numeric(row[c]) for c in DELAY_BINS), numeric(row["delay_samples_interval"])]
    for slot in range(h):
        for cell in range(3):
            if radio[slot][cell]:
                kpis[slot, cell, 3] = np.mean(radio[slot][cell])
                kpis[slot, cell, 8] = np.quantile(radio[slot][cell], .1, method="linear")
    n, d = delay[..., 0], delay[..., 1]
    np.divide(100*n, d, out=kpis[..., 10], where=np.isfinite(n) & np.isfinite(d) & (d > 0))
    reasons.update({3: "no_valid_serving_ue_rsrp", 8: "no_valid_serving_ue_rsrp", 10: "nonfinite_delay_statistics_or_no_positive_samples"})
    incomplete_ue = ~ue_seen.reshape(h, 60).all(1)
    for slot in np.flatnonzero(incomplete_ue):
        kpis[slot, :, [3, 8, 10]] = np.nan
    valid = np.isfinite(kpis)
    if diagnostics is not None:
        diagnostics.update(cell_rows=int(seen.sum()), expected_cell_rows=seconds*3, cell_grid_complete=True,
            ue_rows=ue_count, ue_seconds_observed=int(ue_seen.sum()), expected_ue_seconds=seconds,
            static_control_readback_verified=timing=="static", slotwise_control_readback_verified=True,
            expected_schedule_verified=expected_controls is not None, timing=timing,
            parameter_order=PARAMETERS, target_order=TARGETS,
            issues=[dict(slot=int(slot), cell=CELLS[cell], metric=TARGETS[index],
                         reason="missing_ue_seconds" if incomplete_ue[slot] and index in (3, 8, 10) else reasons[index])
                    for slot, cell, index in zip(*np.where(~valid))])
    return kpis, valid, controls
