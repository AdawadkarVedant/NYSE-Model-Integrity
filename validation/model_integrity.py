"""Pre-deployment integrity checks for regression models on time-ordered data.

Each check targets a way a model can look accurate without being useful:

* duplicate timestamps   - the same moment appears in several rows, so a random
                           split can put copies of one row in train and test
* target bounds          - two inputs bracket the target (e.g. a day's high and
                           low bracket its close), so the answer is in the inputs
* single-feature dominance - one input alone explains almost all of the target
* temporal split         - error on a chronological split is much worse than on a
                           random split, so the model is interpolating, not forecasting
* naive baseline         - the model does not beat a trivial forecast (e.g.
                           "tomorrow equals today") on held-out future data
* generalisation gap     - test error is much worse than training error

`run_integrity_checks` runs them all and returns an `IntegrityReport`;
`assert_deployable` raises if any check failed, so it can be used as a gate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    values: dict = field(default_factory=dict)
    severity: str = "error"  # "warning" results are reported but do not block deployment

    @property
    def label(self) -> str:
        return "PASS" if self.passed else ("FAIL" if self.severity == "error" else "WARN")


@dataclass
class IntegrityReport:
    results: list[CheckResult]

    @property
    def passed(self) -> bool:
        return not self.failed()

    def failed(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity == "error"]

    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity == "warning"]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"check": r.name, "result": r.label, "detail": r.detail} for r in self.results]
        )

    def __str__(self) -> str:
        lines = [f"[{r.label}] {r.name}: {r.detail}" for r in self.results]
        lines.append(f"Overall: {'deployable' if self.passed else 'NOT deployable'}")
        return "\n".join(lines)


class IntegrityError(RuntimeError):
    """Raised by `assert_deployable` when a model fails an integrity check."""


def _as_frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


def _chronological_split(X: pd.DataFrame, y: np.ndarray, order: np.ndarray, test_size: float):
    idx = np.argsort(order, kind="stable")
    cut = int(round(len(idx) * (1 - test_size)))
    tr, te = idx[:cut], idx[cut:]
    return X.iloc[tr], X.iloc[te], y[tr], y[te], te


# ---------------------------------------------------------------- checks

def check_duplicate_timestamps(order) -> CheckResult:
    order = pd.Series(np.asarray(order))
    n_dup = int(order.duplicated().sum())
    if n_dup:
        return CheckResult(
            "duplicate timestamps", False,
            f"{n_dup} of {len(order)} rows repeat a timestamp; a random split can put copies of the same "
            "moment in both train and test. Deduplicate or fix the join that created them.",
            {"duplicates": n_dup},
        )
    return CheckResult("duplicate timestamps", True, "each timestamp appears once", {"duplicates": 0})


def check_target_bounds(X, y, coverage_threshold: float = 0.99, max_width: float = 0.25) -> CheckResult:
    """Flag pairs of inputs that tightly bracket the target.

    A pair counts only if the target lies between them in nearly every row AND the
    bracket is narrow (median width under `max_width` of the target's spread), so
    features on unrelated scales do not trigger it.
    """
    X, y = _as_frame(X), np.asarray(y, dtype=float).ravel()
    numeric = X.select_dtypes("number")
    spread = np.nanstd(y)
    flagged = {}
    for a, b in combinations(numeric.columns, 2):
        lo = np.minimum(numeric[a].to_numpy(), numeric[b].to_numpy())
        hi = np.maximum(numeric[a].to_numpy(), numeric[b].to_numpy())
        # ignore pairs that are almost always equal: they bracket nothing
        if np.mean(np.isclose(lo, hi)) > 0.5 or np.nanmedian(hi - lo) > max_width * spread:
            continue
        coverage = float(np.mean((y >= lo - 1e-9) & (y <= hi + 1e-9)))
        if coverage >= coverage_threshold:
            flagged[f"{a} / {b}"] = coverage
    if flagged:
        pairs = ", ".join(f"{k} ({v:.1%} of rows)" for k, v in flagged.items())
        return CheckResult(
            "target bounds", False,
            f"the target lies between {pairs}: the inputs contain the answer. "
            "Check whether these features are known before the target is.",
            {"pairs": flagged},
        )
    return CheckResult("target bounds", True, "no pair of inputs brackets the target", {"pairs": {}})


def check_single_feature_dominance(X, y, r2_threshold: float = 0.98) -> CheckResult:
    X, y = _as_frame(X), np.asarray(y, dtype=float).ravel()
    scores = {}
    for col in X.select_dtypes("number").columns:
        x = X[[col]].to_numpy()
        if np.nanstd(x) == 0:
            continue
        scores[col] = float(r2_score(y, LinearRegression().fit(x, y).predict(x)))
    dominant = {k: v for k, v in scores.items() if v >= r2_threshold}
    if dominant:
        feats = ", ".join(f"{k} (R² {v:.4f})" for k, v in dominant.items())
        return CheckResult(
            "single-feature dominance", False,
            f"{feats} alone explain the target almost perfectly; treat as a leakage suspect, "
            "or prove the model beats a naive baseline built from it.",
            {"r2": scores}, severity="warning",
        )
    return CheckResult("single-feature dominance", True,
                       f"no single input explains more than {r2_threshold:.0%} of variance", {"r2": scores},
                       severity="warning")


def check_temporal_split(model, X, y, order, test_size: float = 0.3, max_ratio: float = 1.5,
                         random_state: int = 0, baseline=None) -> CheckResult:
    """Compare test error on a random split with test error on a chronological split.

    If `baseline` is given, errors are divided by the baseline's error on the same
    rows, so a series whose scale drifts over time (e.g. a rising share price) is
    not mistaken for a model that fails on future data.
    """
    X, y = _as_frame(X), np.asarray(y, dtype=float).ravel()
    base = None if baseline is None else np.asarray(baseline, dtype=float).ravel()
    idx = np.arange(len(y))
    tr_r, te_r = train_test_split(idx, test_size=test_size, random_state=random_state)
    Xc_tr, Xc_te, yc_tr, yc_te, te_c = _chronological_split(X, y, np.asarray(order), test_size)
    tr_c = np.setdiff1d(idx, te_c)

    def err(tr, te):
        pred = clone(model).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        mae = mean_absolute_error(y[te], pred)
        return mae / mean_absolute_error(y[te], base[te]) if base is not None else mae

    e_random, e_chrono = err(tr_r, te_r), err(tr_c, te_c)
    ratio = e_chrono / e_random if e_random > 0 else np.inf
    unit = "error relative to baseline" if base is not None else "MAE"
    vals = {"random": e_random, "chronological": e_chrono, "ratio": ratio}
    detail = f"{unit} {e_random:.4g} on a random split vs {e_chrono:.4g} on a chronological split ({ratio:.2f}x)"
    if ratio > max_ratio:
        return CheckResult("temporal split", False,
                           detail + ": a random split overstates performance on future data.", vals)
    return CheckResult("temporal split", True, detail, vals)


def check_naive_baseline(model, X, y, order, baseline, test_size: float = 0.3,
                         min_skill: float = 0.02, baseline_name: str = "naive baseline") -> CheckResult:
    """Fit on the earliest data, compare with `baseline` on the latest data.

    Skill = 1 - MAE(model) / MAE(baseline). The model must beat the baseline by `min_skill`.
    """
    X, y = _as_frame(X), np.asarray(y, dtype=float).ravel()
    baseline = np.asarray(baseline, dtype=float).ravel()
    X_tr, X_te, y_tr, y_te, te = _chronological_split(X, y, np.asarray(order), test_size)
    mae_model = mean_absolute_error(y_te, clone(model).fit(X_tr, y_tr).predict(X_te))
    mae_base = mean_absolute_error(y_te, baseline[te])
    skill = 1 - mae_model / mae_base if mae_base > 0 else -np.inf
    vals = {"mae_model": mae_model, "mae_baseline": mae_base, "skill": skill}
    detail = (f"test MAE {mae_model:.4g} vs {mae_base:.4g} for the {baseline_name} "
              f"(skill {skill:+.1%}, needs at least {min_skill:+.0%})")
    return CheckResult("naive baseline", skill >= min_skill, detail, vals)


def check_generalisation_gap(model, X, y, order, test_size: float = 0.3, max_ratio: float = 1.5,
                             baseline=None) -> CheckResult:
    """Compare training and test error on a chronological split.

    With `baseline`, each error is divided by the baseline's error on the same rows
    (see `check_temporal_split`), so drift in the target's scale is not counted.
    """
    X, y = _as_frame(X), np.asarray(y, dtype=float).ravel()
    X_tr, X_te, y_tr, y_te, te = _chronological_split(X, y, np.asarray(order), test_size)
    m = clone(model).fit(X_tr, y_tr)
    e_tr = mean_absolute_error(y_tr, m.predict(X_tr))
    e_te = mean_absolute_error(y_te, m.predict(X_te))
    unit = "MAE"
    if baseline is not None:
        base = np.asarray(baseline, dtype=float).ravel()
        tr = np.setdiff1d(np.arange(len(y)), te)
        e_tr /= mean_absolute_error(y_tr, base[tr])
        e_te /= mean_absolute_error(y_te, base[te])
        unit = "error relative to baseline"
    ratio = e_te / e_tr if e_tr > 0 else np.inf
    vals = {"train": e_tr, "test": e_te, "ratio": ratio}
    detail = f"train {unit} {e_tr:.4g} vs test {e_te:.4g} ({ratio:.2f}x)"
    if ratio > max_ratio:
        return CheckResult("generalisation gap", False, detail + ": the model does not generalise.", vals)
    return CheckResult("generalisation gap", True, detail, vals)


# ---------------------------------------------------------------- runner

def run_integrity_checks(model, X, y, order, baseline=None, baseline_name: str = "naive baseline",
                         test_size: float = 0.3) -> IntegrityReport:
    """Run every check. `order` gives each row's time position; `baseline` is a
    per-row forecast the model must beat (if omitted, the training mean is used)."""
    X, y = _as_frame(X), np.asarray(y, dtype=float).ravel()
    scale_baseline = baseline
    if baseline is None:
        _, _, y_tr, _, _ = _chronological_split(X, y, np.asarray(order), test_size)
        baseline, baseline_name = np.full_like(y, y_tr.mean()), "training-mean baseline"
    return IntegrityReport([
        check_duplicate_timestamps(order),
        check_target_bounds(X, y),
        check_single_feature_dominance(X, y),
        check_temporal_split(model, X, y, order, test_size, baseline=scale_baseline),
        check_naive_baseline(model, X, y, order, baseline, test_size, baseline_name=baseline_name),
        check_generalisation_gap(model, X, y, order, test_size, baseline=scale_baseline),
    ])


def assert_deployable(report: IntegrityReport) -> None:
    if not report.passed:
        raise IntegrityError("Model failed integrity checks:\n" +
                             "\n".join(f"- {r.name}: {r.detail}" for r in report.failed()))
