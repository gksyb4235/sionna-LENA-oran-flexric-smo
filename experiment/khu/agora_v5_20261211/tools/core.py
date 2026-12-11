"""Frozen intent metrics and streamed, legal Candidate search domains.

Canonical spatial/EE/PP formulas follow Results/4_Result's archived
planning/runtime.py and evaluation/build_inputs.py; no archived runtime import.
"""
from __future__ import annotations

import copy
import itertools
import math
from numbers import Real

import numpy as np

CELLS = ["5g", "4g1", "4g2"]
PARAMETERS = [f"{p}_{c}" for p in ("txp", "ret", "cio") for c in CELLS] + ["ttt_ms", "hys_db"]
TARGETS = ["goodput_mbps", "prb_pct", "bler_pct", "rsrp_mean_dbm", "sinr_mean_db",
           "ho_attempts", "pingpongs", "rlfs", "rsrp_p10_dbm", "ho_successes", "delay_over_100ms_pct"]
HIGH = {"goodput", "ee", "rsrp_p10"}
METRICS = {"goodput": 0, "prb_imbalance": 1, "rlf": 7, "rsrp_p10": 8, "delay_over_100ms": 10}
REDUCERS = {"min": np.min, "max": np.max, "mean": np.mean, "sum": np.sum}
PROFILES = {"ALL_MEAN": [0, 1, 2], "ALL_WORST": [0, 1, 2], "RIC_WORST": [0, 1, 2],
            "B18_MEAN": [1, 2], "B35_ONLY": [0]}


def number(value, name="value"):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, not bool/string")
    return float(value)


def fields(obj, allowed, required=()):
    if not isinstance(obj, dict) or set(obj) - set(allowed) or set(required) - set(obj):
        raise ValueError(f"Expected fields {sorted(allowed)}; required {sorted(required)}")


def indices(values, size, name):
    if not isinstance(values, list) or not values or any(type(v) is not int or not 0 <= v < size for v in values):
        raise ValueError(f"{name} must be nonempty integer indices in [0,{size - 1}]")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {name}")
    return sorted(values)


def spatial(values, profile, metric):
    if metric == "prb_imbalance":
        if profile == "ALL_MEAN":
            return np.abs(values - values.mean(-1, keepdims=True)).mean(-1)
        if profile == "ALL_WORST":
            return np.ptp(values, axis=-1)
        if profile == "B18_MEAN":
            return np.abs(values[..., 1] - values[..., 2])
        raise ValueError("Unsupported PRB imbalance profile")
    if profile == "ALL_MEAN":
        return values.mean(-1)
    if profile == "ALL_WORST":
        return values.min(-1) if metric in HIGH else values.max(-1)
    if profile == "B18_MEAN":
        return values[..., 1:3].mean(-1)
    if profile == "B35_ONLY":
        return values[..., 0]
    if profile == "RIC_WORST":
        return (np.minimum if metric in HIGH else np.maximum)(values[..., 0], values[..., 1:3].mean(-1))
    raise ValueError("Unsupported spatial profile")


def validate_intent(intent, H):
    if type(H) is not int or not 1 <= H <= 12 or not isinstance(intent, dict):
        raise ValueError("Intent must be an object and H an integer in [1,12]")
    result = copy.deepcopy(intent)
    for role in ("objectives", "constraints"):
        rules = result.setdefault(role, [])
        if not isinstance(rules, list):
            raise ValueError(f"{role} must be an array")
        for i, rule in enumerate(rules):
            if not isinstance(rule, dict):
                raise ValueError("Each expectation must be an object")
            for key in ("canonical_metric", "profile", "cells", "time_agg", "op", "threshold", "scale"):
                if key not in rule:
                    raise ValueError(f"Missing {role}[{i}].{key}")
            metric, profile = rule["canonical_metric"], rule["profile"]
            if metric not in set(METRICS) | {"ee", "pingpong_ratio"} or profile not in PROFILES:
                raise ValueError("Unsupported canonical metric/profile")
            rule["cells"] = indices(rule["cells"], 3, "cells")
            if rule["cells"] != PROFILES[profile]:
                raise ValueError("Intent cells disagree with its frozen spatial profile")
            spatial(np.ones((H, 3)), profile, metric)
            rule["slots"] = indices(rule.get("slots", list(range(H))), H, "slots")
            if rule["time_agg"] not in REDUCERS:
                raise ValueError("Unsupported time aggregation")
            rule["op"] = {"≥": ">=", "≤": "<="}.get(rule["op"], rule["op"])
            if rule["op"] not in (">=", "<="):
                raise ValueError("Expectation op must be >= or <=")
            for key in ("threshold", "scale"):
                rule[key] = number(rule[key], key)
            if rule["scale"] <= 0:
                raise ValueError("Expectation scale must be positive")
            rule.setdefault("metric", metric)
            rule.setdefault("expectation_id", f"{role}_{i + 1}")
            if role == "objectives":
                rule["weight"] = number(rule.get("weight", 1), "weight")
                if rule["weight"] <= 0:
                    raise ValueError("Objective weights must be positive")
        if role == "objectives" and rules:
            total = sum(r["weight"] for r in rules)
            for rule in rules:
                rule["weight"] /= total
    return result


def score(pred, schedule, intent, original_schedule, p_std, q):
    q = number(q, "q")
    if q < 0:
        raise ValueError("q must be nonnegative")
    pred, schedule, original_schedule, p_std = [np.asarray(x, dtype=float) for x in (pred, schedule, original_schedule, p_std)]
    H = len(schedule)
    if pred.shape != (H, 3, 11) or schedule.shape != (H, 11) or original_schedule.shape != (H, 11) or p_std.shape != (11,):
        raise ValueError("Expected predictions [H,3,11], schedules [H,11] and p_std [11]")
    if not all(np.isfinite(x).all() for x in (pred, schedule, original_schedule, p_std)) or np.any(p_std <= 0):
        raise ValueError("Nonfinite input or invalid control standard deviations")
    intent = validate_intent(intent, H)

    def evaluate(rule):
        metric = rule["canonical_metric"]
        if metric == "ee":
            values = pred[..., 0] / (130 + 4.7 * 10 ** ((schedule[:, :3] - 30) / 10))
        elif metric == "pingpong_ratio":
            values = 100 * pred[..., 6] / np.maximum(pred[..., 5], 1)
        else:
            values = pred[..., METRICS[metric]]
        slots = spatial(values, rule["profile"], metric)
        selected = slots[rule["slots"]]
        value = float(REDUCERS[rule["time_agg"]](selected))
        sign = 1 if rule["op"] == ">=" else -1
        margin = sign * (value - rule["threshold"])
        margins = sign * (selected - rule["threshold"]) / rule["scale"]
        return dict(rule, predicted_value=value, signed_margin=margin, normalized_margin=margin / rule["scale"],
                    shortfall=max(0., -margin), normalized_shortfall=max(0., -margin) / rule["scale"],
                    satisfied=bool(margin >= 0), per_slot_values=slots.tolist(), selected_slot_values=selected.tolist(),
                    selected_normalized_margins=margins.tolist(), entire_horizon_satisfied=bool(np.all(margins >= 0)))

    guards, goals = [[evaluate(r) for r in intent[role]] for role in ("constraints", "objectives")]
    margins = [m for r in guards for m in r["selected_normalized_margins"]]
    nominal = all(r["satisfied"] for r in guards)
    return dict(nominal_feasible=nominal, robust_feasible=nominal and all(m >= q for m in margins),
                U=1 - sum(r["weight"] * r["normalized_shortfall"] for r in goals),
                D=float(np.mean(np.abs(schedule - original_schedule) / p_std)),
                min_margin=min(margins, default=0.), C=float(np.mean([r["entire_horizon_satisfied"] for r in guards])) if guards else 1.,
                slot_C=float(np.mean(np.asarray(margins) >= 0)) if margins else 1.,
                joint_success=all(m >= 0 for m in margins), guards=guards, goals=goals)


class Domain:
    def __init__(self, config, baseline, bounds, control_values, H):
        if type(H) is not int or not 1 <= H <= 12 or not isinstance(config, dict):
            raise ValueError("config must be an object and H an integer in [1,12]")
        self.H, self.config = H, copy.deepcopy(config)
        self.bounds, self.control_values = copy.deepcopy(bounds), copy.deepcopy(control_values)
        if not isinstance(baseline, (list, tuple, np.ndarray)) or len(baseline) != 11:
            raise ValueError("baseline must have 11 controls")
        self.baseline = np.array([number(v) for v in baseline])
        for p, v in zip(PARAMETERS, self.baseline):
            self._legal(p, v)
        self.kind = config.get("kind")
        if self.kind == "txp":
            fields(config, {"kind", "dimensions", "values", "cells", "delays_s", "original"}, {"kind", "dimensions", "values", "cells", "delays_s", "original"})
            self.dimensions = config["dimensions"]
            if self.dimensions not in ("A", "S", "T", "AS", "AT", "ST", "AST"):
                raise ValueError("dimensions must be A/S/T/AS/AT/ST/AST")
            self.original = copy.deepcopy(config["original"])
            fields(self.original, {"value", "cell", "delay_s"}, {"value", "cell", "delay_s"})
            self._txp_schedule(self.original)
            self.options = {}
            for axis, key, field in (("A", "values", "value"), ("S", "cells", "cell"), ("T", "delays_s", "delay_s")):
                values = self._values(config[key])
                for v in values:
                    probe = dict(self.original, **{field: v})
                    self._txp_schedule(probe)
                self.options[key] = values if axis in self.dimensions else [self.original[field]]
            # Every intensity must be legal at every allowed target cell.
            for value, cell in itertools.product(self.options["values"], self.options["cells"]):
                self._legal(f"txp_{cell}", value)
        elif self.kind == "all_rcp":
            fields(config, {"kind", "values", "original_controls", "timing"}, {"kind", "values", "original_controls"})
            if config.get("timing", "static") != "static" or not isinstance(config["values"], dict):
                raise ValueError("all_rcp supports only a static frozen value grid")
            original = config["original_controls"]
            if not isinstance(original, list) or len(original) != 11:
                raise ValueError("original_controls must have 11 controls")
            for p, v in zip(PARAMETERS, original):
                self._legal(p, v)
            self.options = {p: self._values(values) for p, values in config["values"].items()}
            for p, values in self.options.items():
                for value in values:
                    self._legal(p, value)
        else:
            raise ValueError("kind must be txp or all_rcp")

    @staticmethod
    def _values(values):
        if (not isinstance(values, list) or not values
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (str, Real)) for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("Values must be a nonempty array without duplicates")
        for value in values:
            if not isinstance(value, str):
                number(value)
        return copy.deepcopy(values)

    def _legal(self, parameter, value):
        value = number(value)
        if parameter not in PARAMETERS or parameter not in self.bounds:
            raise ValueError(f"Unsupported parameter {parameter}")
        low, high = self.bounds[parameter]
        if not low <= value <= high:
            raise ValueError(f"Out of bounds: {parameter}={value}")
        if parameter in self.control_values and value not in self.control_values[parameter]:
            raise ValueError(f"Not a legal discrete value: {parameter}={value}")
        return value

    def _txp_schedule(self, plan):
        fields(plan, {"value", "cell", "delay_s"}, {"value", "cell", "delay_s"})
        cell, delay = plan["cell"], plan["delay_s"]
        if cell not in CELLS or type(delay) is not int or delay < 0 or delay % 60 or delay >= self.H * 60:
            raise ValueError("TxP requires one legal cell and an integer 60s delay inside the horizon")
        value = self._legal(f"txp_{cell}", plan["value"])
        schedule = np.tile(self.baseline, (self.H, 1))
        schedule[delay // 60:, CELLS.index(cell)] = value
        return schedule

    def context(self):
        return dict(kind=self.kind, horizon_slots=self.H, slot_seconds=60,
                    baseline_controls=dict(zip(PARAMETERS, self.baseline.tolist())),
                    configuration=copy.deepcopy(self.config), allowed=copy.deepcopy(self.options),
                    omitted_controls="pre-event baseline", timing="apply then hold through the common evaluation end")

    def validate(self, plan):
        if self.kind == "txp":
            schedule = self._txp_schedule(plan)
            for key, field in (("values", "value"), ("cells", "cell"), ("delays_s", "delay_s")):
                if plan[field] not in self.options[key]:
                    raise ValueError(f"Disabled axis or value outside frozen {key}")
            return schedule
        fields(plan, {"actions"}, {"actions"})
        if not isinstance(plan["actions"], list) or len(plan["actions"]) > 11:
            raise ValueError("actions must be an array of at most 11 static controls")
        schedule, used = np.tile(self.baseline, (self.H, 1)), set()
        for action in plan["actions"]:
            fields(action, {"parameter", "value", "slots"}, {"parameter", "value", "slots"})
            p, value = action["parameter"], self._legal(action["parameter"], action["value"])
            if p in used or indices(action["slots"], self.H, "action slots") != list(range(self.H)):
                raise ValueError("all_rcp requires nonoverlapping, full-horizon static actions")
            if p not in self.options or value not in self.options[p]:
                raise ValueError("Action outside frozen value grid")
            used.add(p)
            schedule[:, PARAMETERS.index(p)] = value
        return schedule

    def search(self, spec):
        if self.kind == "txp":
            fields(spec, {"values", "cells", "delays_s"}, {"values", "cells", "delays_s"})
            choices = [self._values(spec[k]) for k in ("values", "cells", "delays_s")]
            for key, values in zip(("values", "cells", "delays_s"), choices):
                if any(value not in self.options[key] for value in values):
                    raise ValueError(f"Search outside frozen {key}")
            for value, cell, delay in itertools.product(*choices):
                plan = dict(value=value, cell=cell, delay_s=delay)
                yield plan, self.validate(plan)
            return
        fields(spec, {"axes", "fixed_actions", "search_id", "reason"}, {"axes"})
        axes, fixed = spec["axes"], copy.deepcopy(spec.get("fixed_actions", []))
        if not isinstance(axes, list) or len(axes) > 11:
            raise ValueError("axes must be an array of at most 11 static controls")
        self.validate(dict(actions=fixed))
        used = {a["parameter"] for a in fixed}
        choices = []
        for axis in axes:
            fields(axis, {"parameter", "values", "slots"}, {"parameter", "values", "slots"})
            p = axis["parameter"]
            if p in used:
                raise ValueError("Overlapping fixed actions/search axes")
            used.add(p)
            values = self._values(axis["values"])
            for value in values:
                self.validate(dict(actions=[dict(parameter=p, value=value, slots=axis["slots"])]))
            choices.append(values)
        for values in itertools.product(*choices):
            plan = dict(actions=fixed + [dict(parameter=a["parameter"], value=v, slots=copy.deepcopy(a["slots"])) for a, v in zip(axes, values)])
            yield plan, self.validate(plan)

    def counterfactuals(self, plan):
        schedule = self.validate(plan)
        result = []
        if self.kind == "txp":
            for axis, field in (("A", "value"), ("S", "cell"), ("T", "delay_s")):
                if axis in self.dimensions and plan[field] != self.original[field]:
                    restored = dict(plan, **{field: self.original[field]})
                    result.append((axis, restored, self._txp_schedule(restored)))
        else:
            for j, p in enumerate(PARAMETERS):
                if np.any(schedule[:, j] != self.baseline[j]):
                    restored = dict(actions=[copy.deepcopy(a) for a in plan["actions"] if a["parameter"] != p])
                    result.append((p, restored, self.validate(restored)))
        return result
