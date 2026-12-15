"""Advanced Statistics and Probability Project

Desktop application for confidence intervals and hypothesis testing
for a population mean (mu), population variance (sigma^2), and population
proportion (p).

Run:
    python advanced_statistics_project.py
"""

from __future__ import annotations

import math
import os
import sys
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

import matplotlib

try:
    matplotlib.use("TkAgg")
except Exception:
    matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import customtkinter as ctk

    CUSTOMTKINTER_AVAILABLE = True
except Exception:
    ctk = None
    CUSTOMTKINTER_AVAILABLE = False


# ===========================================================================
# [FRONT / UI THEME] Colors and parameter labels
# ===========================================================================

COLORS = {
    "app": "#10141c",
    "panel": "#191f2b",
    "panel_alt": "#202938",
    "input": "#111824",
    "text": "#edf2f8",
    "muted": "#b4c0d2",
    "accent": "#4f8cff",
    "accent_hover": "#3975df",
    "green": "#43c59e",
    "orange": "#f3ad55",
    "red": "#f07178",
    "border": "#303b4d",
}

PARAMETER_ORDER = ("Mean", "Variance", "Proportion")
PARAMETER_TITLES = {
    "Mean": "Mean (μ)",
    "Variance": "Variance (σ²)",
    "Proportion": "Proportion (p)",
}


# ===========================================================================
# [BACK / VALIDATION & FORMATTING] Input checks and text helpers
# ===========================================================================

def _finite_number(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Enter a valid number for {name}.")
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number.")
    return result


def _positive_int(value: Any, name: str, minimum: int = 1) -> int:
    number = _finite_number(value, name)
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number.")
    number_int = int(number)
    if number_int < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return number_int


def _validate_confidence(confidence: float) -> float:
    confidence = _finite_number(confidence, "confidence level")
    if not 0.0 < confidence < 1.0:
        raise ValueError(
            "Confidence level must be between 0 and 1 (exclusive), for example 0.95."
        )
    return confidence


def _validate_alpha(alpha: float) -> float:
    alpha = _finite_number(alpha, "alpha")
    if not 0.0 < alpha < 1.0:
        raise ValueError(
            "Alpha must be between 0 and 1 (exclusive), for example 0.05."
        )
    return alpha


def _validate_tail(tail: str) -> str:
    tail = str(tail).strip().lower()
    aliases = {
        "two sided": "two-sided",
        "two_sided": "two-sided",
        "two-sided": "two-sided",
        "left": "left",
        "right": "right",
    }
    if tail not in aliases:
        raise ValueError("Choose a valid test tail: two-sided, left, or right.")
    return aliases[tail]


def _format_number(value: Any, digits: int = 8) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(value):
        return "undefined"
    if math.isinf(value):
        return "∞" if value > 0 else "−∞"
    return f"{value:.{digits}g}"


def _parse_sample(text: str) -> np.ndarray:
    tokens = [
        token
        for token in text.replace(";", " ").replace(",", " ").split()
        if token.strip()
    ]
    if not tokens:
        raise ValueError("Enter sample values or summary statistics.")
    values: List[float] = []
    bad: List[str] = []
    for token in tokens:
        try:
            number = float(token)
            if not math.isfinite(number):
                bad.append(token)
            else:
                values.append(number)
        except ValueError:
            bad.append(token)
    if bad:
        preview = ", ".join(bad[:4])
        raise ValueError(f"Invalid sample values: {preview}.")
    return np.asarray(values, dtype=float)


def _get_optional_entry(entry: Any, name: str) -> Optional[float]:
    value = entry.get().strip()
    if value == "":
        return None
    return _finite_number(value, name)


def _validate_probability(value: float, name: str) -> float:
    value = _finite_number(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _decision_text(reject: bool) -> str:
    return "Reject H0 (Significant)" if reject else "Fail to Reject H0 (Not Significant)"


def _tail_description(tail: str) -> str:
    return {"two-sided": "different from", "left": "less than", "right": "greater than"}[
        tail
    ]


def _calculate_p_value(distribution: Any, statistic: float, tail: str) -> float:
    if tail == "left":
        return float(distribution.cdf(statistic))
    if tail == "right":
        return float(distribution.sf(statistic))
    return float(
        min(1.0, 2.0 * min(distribution.cdf(statistic), distribution.sf(statistic)))
    )


def _critical_labels_for_tail(tail: str) -> List[str]:
    if tail == "two-sided":
        return ["Lower cutoff", "Upper cutoff"]
    if tail == "left":
        return ["Lower cutoff"]
    return ["Upper cutoff"]


def _mean_conclusion(reject: bool, tail: str, null_value: float) -> str:
    relation = _tail_description(tail)
    if reject:
        return (
            f"There is sufficient evidence that the population mean is {relation} "
            f"μ₀ = {_format_number(null_value)}."
        )
    return (
        f"There is not sufficient evidence that the population mean is {relation} "
        f"μ₀ = {_format_number(null_value)}."
    )


def _variance_conclusion(reject: bool, tail: str, null_value: float) -> str:
    relation = _tail_description(tail)
    if reject:
        return (
            f"There is sufficient evidence that the population variance is {relation} "
            f"σ₀² = {_format_number(null_value)}."
        )
    return (
        f"There is not sufficient evidence that the population variance is {relation} "
        f"σ₀² = {_format_number(null_value)}."
    )


def _proportion_conclusion(reject: bool, tail: str, null_value: float) -> str:
    relation = _tail_description(tail)
    if reject:
        return (
            f"There is sufficient evidence that the population proportion is {relation} "
            f"p₀ = {_format_number(null_value)}."
        )
    return (
        f"There is not sufficient evidence that the population proportion is {relation} "
        f"p₀ = {_format_number(null_value)}."
    )


# ===========================================================================
# [BACK / STATISTICAL LAWS] Confidence intervals & hypothesis tests
# ===========================================================================

def mean_confidence_interval(
    n: int,
    sample_mean: float,
    sample_std: Optional[float],
    population_sigma: Optional[float],
    confidence: float,
) -> Dict[str, Any]:
    n = _positive_int(n, "n")
    confidence = _validate_confidence(confidence)
    sample_mean = _finite_number(sample_mean, "sample mean")
    alpha_ci = 1.0 - confidence

    if population_sigma is not None:
        sigma = _finite_number(population_sigma, "population sigma")
        if sigma < 0:
            raise ValueError("Population sigma cannot be negative.")
        standard_error = 0.0 if sigma == 0 else sigma / math.sqrt(n)
        critical = float(stats.norm.ppf(1.0 - alpha_ci / 2.0))
        margin = 0.0 if sigma == 0 else critical * standard_error
        method, distribution, df = "z (known population σ)", "z", None
    else:
        if n < 2:
            raise ValueError("Mean CI with unknown population σ needs n ≥ 2.")
        if sample_std is None:
            raise ValueError("Provide sample standard deviation s or known population σ.")
        sample_std = _finite_number(sample_std, "sample standard deviation")
        if sample_std < 0:
            raise ValueError("Sample standard deviation cannot be negative.")
        df = n - 1
        critical = float(stats.t.ppf(1.0 - alpha_ci / 2.0, df))
        standard_error = sample_std / math.sqrt(n)
        margin = critical * standard_error
        method, distribution = "t (unknown population σ)", "t"

    return {
        "estimate": sample_mean,
        "lower": max(-float("inf"), sample_mean - margin),
        "upper": sample_mean + margin,
        "confidence": confidence,
        "n": n,
        "method": method,
        "distribution": distribution,
        "df": df,
        "standard_error": standard_error,
        "critical_value": critical,
    }


def mean_hypothesis_test(
    n: int,
    sample_mean: float,
    sample_std: Optional[float],
    population_sigma: Optional[float],
    mu0: float,
    alpha: float,
    tail: str,
) -> Dict[str, Any]:
    n = _positive_int(n, "n")
    alpha = _validate_alpha(alpha)
    tail = _validate_tail(tail)
    sample_mean = _finite_number(sample_mean, "sample mean")
    mu0 = _finite_number(mu0, "mu0")

    if population_sigma is not None:
        sigma = _finite_number(population_sigma, "population sigma")
        if sigma < 0:
            raise ValueError("Population sigma cannot be negative.")
        se = sigma / math.sqrt(n)
        dist = stats.norm
        dist_name, df = "z", None
    else:
        if n < 2:
            raise ValueError("One-sample t test needs n ≥ 2.")
        if sample_std is None:
            raise ValueError("Provide sample standard deviation s or known population σ.")
        sample_std = _finite_number(sample_std, "sample standard deviation")
        if sample_std < 0:
            raise ValueError("Sample standard deviation cannot be negative.")
        se = sample_std / math.sqrt(n)
        df = n - 1
        dist = stats.t(df)
        dist_name = "t"

    difference = sample_mean - mu0
    if se == 0:
        statistic = 0.0 if difference == 0 else math.copysign(float("inf"), difference)
    else:
        statistic = difference / se

    if tail == "two-sided":
        critical = [float(dist.ppf(alpha / 2.0)), float(dist.ppf(1.0 - alpha / 2.0))]
    elif tail == "left":
        critical = [float(dist.ppf(alpha))]
    else:
        critical = [float(dist.ppf(1.0 - alpha))]

    p_value = _calculate_p_value(dist, statistic, tail)
    reject = bool(p_value <= alpha)
    return {
        "null": mu0,
        "statistic": statistic,
        "distribution": dist_name,
        "df": df,
        "critical_values": critical,
        "critical_labels": _critical_labels_for_tail(tail),
        "p_value": p_value,
        "alpha": alpha,
        "tail": tail,
        "reject": reject,
        "decision": _decision_text(reject),
        "conclusion": _mean_conclusion(reject, tail, mu0),
        "standard_error_under_h0": se,
    }


def variance_confidence_interval(
    n: int, sample_variance: float, confidence: float
) -> Dict[str, Any]:
    n = _positive_int(n, "n", minimum=2)
    confidence = _validate_confidence(confidence)
    sample_variance = _finite_number(sample_variance, "sample variance")
    if sample_variance < 0:
        raise ValueError("Sample variance cannot be negative.")
    df = n - 1
    alpha_ci = 1.0 - confidence
    chi2_lower = float(stats.chi2.ppf(alpha_ci / 2.0, df))
    chi2_upper = float(stats.chi2.ppf(1.0 - alpha_ci / 2.0, df))
    if sample_variance == 0:
        lower = upper = 0.0
    else:
        lower = max(0.0, df * sample_variance / chi2_upper)
        upper = max(0.0, df * sample_variance / chi2_lower)
    return {
        "estimate": sample_variance,
        "lower": lower,
        "upper": upper,
        "confidence": confidence,
        "n": n,
        "method": "Chi-square (χ²)",
        "distribution": "chi2",
        "df": df,
        "chi2_critical_values": [chi2_lower, chi2_upper],
    }


def variance_hypothesis_test(
    n: int,
    sample_variance: float,
    sigma0_sq: float,
    alpha: float,
    tail: str,
) -> Dict[str, Any]:
    n = _positive_int(n, "n", minimum=2)
    sample_variance = _finite_number(sample_variance, "sample variance")
    sigma0_sq = _finite_number(sigma0_sq, "sigma0_sq")
    alpha = _validate_alpha(alpha)
    tail = _validate_tail(tail)
    if sample_variance < 0:
        raise ValueError("Sample variance cannot be negative.")
    if sigma0_sq <= 0:
        raise ValueError("Null population variance σ₀² must be greater than 0.")

    df = n - 1
    statistic = df * sample_variance / sigma0_sq
    dist = stats.chi2(df)
    if tail == "two-sided":
        critical = [float(dist.ppf(alpha / 2.0)), float(dist.ppf(1.0 - alpha / 2.0))]
    elif tail == "left":
        critical = [float(dist.ppf(alpha))]
    else:
        critical = [float(dist.ppf(1.0 - alpha))]

    p_value = _calculate_p_value(dist, statistic, tail)
    reject = bool(p_value <= alpha)
    return {
        "null": sigma0_sq,
        "statistic": statistic,
        "distribution": "chi2",
        "df": df,
        "critical_values": critical,
        "critical_labels": _critical_labels_for_tail(tail),
        "p_value": p_value,
        "alpha": alpha,
        "tail": tail,
        "reject": reject,
        "decision": _decision_text(reject),
        "conclusion": _variance_conclusion(reject, tail, sigma0_sq),
    }


def proportion_confidence_interval(
    n: int, p_hat: float, confidence: float
) -> Dict[str, Any]:
    n = _positive_int(n, "n")
    p_hat = _validate_probability(p_hat, "sample proportion p-hat")
    confidence = _validate_confidence(confidence)
    alpha_ci = 1.0 - confidence
    critical = float(stats.norm.ppf(1.0 - alpha_ci / 2.0))
    standard_error = math.sqrt(p_hat * (1.0 - p_hat) / n)
    margin = critical * standard_error
    return {
        "estimate": p_hat,
        "lower": max(0.0, p_hat - margin),
        "upper": min(1.0, p_hat + margin),
        "confidence": confidence,
        "n": n,
        "method": "z normal approximation (Wald)",
        "distribution": "z",
        "standard_error": standard_error,
        "critical_value": critical,
    }


def proportion_hypothesis_test(
    n: int,
    p_hat: float,
    p0: float,
    alpha: float,
    tail: str,
) -> Dict[str, Any]:
    n = _positive_int(n, "n")
    p_hat = _validate_probability(p_hat, "sample proportion p-hat")
    p0 = _validate_probability(p0, "p0")
    alpha = _validate_alpha(alpha)
    tail = _validate_tail(tail)

    warnings: List[str] = []
    if n * p0 < 5 or n * (1.0 - p0) < 5:
        warnings.append(
            "Normal-approximation note: under H0, np0 < 5 or n(1−p0) < 5."
        )

    se0 = math.sqrt(p0 * (1.0 - p0) / n)
    if se0 == 0:
        return {
            "null": p0,
            "statistic": None,
            "distribution": "z",
            "df": None,
            "critical_values": [],
            "critical_labels": [],
            "p_value": None,
            "alpha": alpha,
            "tail": tail,
            "reject": None,
            "decision": "Test not computed",
            "conclusion": "One-proportion z test is undefined when p₀ is 0 or 1.",
            "standard_error_under_h0": se0,
            "warnings": warnings,
        }

    statistic = (p_hat - p0) / se0
    dist = stats.norm
    if tail == "two-sided":
        critical = [float(dist.ppf(alpha / 2.0)), float(dist.ppf(1.0 - alpha / 2.0))]
    elif tail == "left":
        critical = [float(dist.ppf(alpha))]
    else:
        critical = [float(dist.ppf(1.0 - alpha))]

    p_value = _calculate_p_value(dist, statistic, tail)
    reject = bool(p_value <= alpha)
    return {
        "null": p0,
        "statistic": statistic,
        "distribution": "z",
        "df": None,
        "critical_values": critical,
        "critical_labels": _critical_labels_for_tail(tail),
        "p_value": p_value,
        "alpha": alpha,
        "tail": tail,
        "reject": reject,
        "decision": _decision_text(reject),
        "conclusion": _proportion_conclusion(reject, tail, p0),
        "standard_error_under_h0": se0,
        "warnings": warnings,
    }


# ===========================================================================
# [FRONT / PLOTS & FORMATTING] Charts and output summary
# ===========================================================================

def _style_axis(ax: Any) -> None:
    ax.set_facecolor("#151c28")
    ax.tick_params(colors=COLORS["muted"], labelsize=9.5)
    ax.xaxis.label.set_color(COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["muted"])
    ax.title.set_color(COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color(COLORS["border"])
    ax.grid(True, color="#344052", alpha=0.42, linewidth=0.7)


def _distribution_for_test(test: Dict[str, Any]) -> Any:
    if test["distribution"] == "t":
        return stats.t(test["df"])
    if test["distribution"] == "chi2":
        return stats.chi2(test["df"])
    return stats.norm


def create_parameter_figure(
    parameter: str, ci: Dict[str, Any], test: Optional[Dict[str, Any]]
) -> Figure:
    fig = Figure(figsize=(13.2, 5.0), dpi=100, facecolor=COLORS["app"])
    ax_ci = fig.add_subplot(1, 2, 1)
    ax_test = fig.add_subplot(1, 2, 2)
    _style_axis(ax_ci)
    _style_axis(ax_test)

    estimate = float(ci["estimate"])
    lower = float(ci["lower"])
    upper = float(ci["upper"])
    ax_ci.set_title(
        f"{PARAMETER_TITLES[parameter]} — Confidence Interval", fontsize=12.5, pad=12
    )
    ax_ci.hlines(0, lower, upper, color=COLORS["green"], linewidth=5.5, zorder=2)
    ax_ci.vlines([lower, upper], -0.12, 0.12, color=COLORS["green"], linewidth=2.2)
    ax_ci.scatter(
        [estimate],
        [0],
        color=COLORS["orange"],
        edgecolor="#10141c",
        linewidth=1.1,
        s=105,
        zorder=4,
        label="Point estimate",
    )
    ax_ci.annotate(
        f"Lower\n{_format_number(lower, 6)}",
        (lower, 0),
        xytext=(0, 18),
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=COLORS["text"],
        fontsize=9.5,
    )
    ax_ci.annotate(
        f"Upper\n{_format_number(upper, 6)}",
        (upper, 0),
        xytext=(0, 18),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=COLORS["text"],
        fontsize=9.5,
    )
    ax_ci.annotate(
        f"Estimate\n{_format_number(estimate, 6)}",
        (estimate, 0),
        xytext=(0, -26),
        textcoords="offset points",
        ha="center",
        va="top",
        color=COLORS["orange"],
        fontsize=9.5,
    )
    ax_ci.set_yticks([])
    ax_ci.set_xlabel("Value", fontsize=10)
    ax_ci.set_ylim(-0.65, 0.65)
    if parameter == "Proportion":
        ax_ci.set_xlim(0.0, 1.0)
    else:
        span = max(upper - lower, abs(estimate) * 0.08, 0.1)
        pad = span * 0.28
        ax_ci.set_xlim(lower - pad, upper + pad)
    ax_ci.legend(
        loc="lower center", frameon=False, labelcolor=COLORS["muted"], fontsize=9.5
    )

    ax_test.set_title("Hypothesis Test Distribution", fontsize=12.5, pad=12)
    if not test or test.get("statistic") is None:
        ax_test.grid(False)
        ax_test.set_xticks([])
        ax_test.set_yticks([])
        message = test["conclusion"] if (test and test.get("conclusion")) else "No hypothesis test run."
        ax_test.text(
            0.5,
            0.5,
            message,
            transform=ax_test.transAxes,
            ha="center",
            va="center",
            color=COLORS["muted"],
            fontsize=11,
            wrap=True,
        )
        fig.tight_layout(pad=2.2)
        return fig

    dist = _distribution_for_test(test)
    tail = test["tail"]
    criticals = test["critical_values"]
    statistic = test["statistic"]
    finite_stat = (
        float(statistic)
        if statistic is not None and math.isfinite(float(statistic))
        else None
    )

    if test["distribution"] == "chi2":
        base_hi = float(dist.ppf(0.999))
        candidates = [base_hi, 1.0]
        candidates.extend([float(v) * 1.12 for v in criticals])
        if finite_stat is not None:
            candidates.append(max(0.5, finite_stat * 1.12))
        x_max = max(candidates)
        x = np.linspace(0.0, x_max, 700)
        x_min = 0.0
    else:
        base_lo, base_hi = float(dist.ppf(0.001)), float(dist.ppf(0.999))
        candidates_lo = [base_lo]
        candidates_hi = [base_hi]
        candidates_lo.extend([float(v) - 0.5 for v in criticals])
        candidates_hi.extend([float(v) + 0.5 for v in criticals])
        if finite_stat is not None:
            candidates_lo.append(finite_stat - 0.7)
            candidates_hi.append(finite_stat + 0.7)
        x_min, x_max = min(candidates_lo), max(candidates_hi)
        x = np.linspace(x_min, x_max, 700)

    y = dist.pdf(x)
    ax_test.plot(
        x,
        y,
        color=COLORS["accent"],
        linewidth=2.4,
        label=f"{test['distribution']} distribution",
    )

    if tail == "two-sided":
        if len(criticals) >= 2:
            ax_test.fill_between(
                x,
                0,
                y,
                where=(x <= criticals[0]),
                color=COLORS["red"],
                alpha=0.35,
                label="Rejection region",
            )
            ax_test.fill_between(
                x, 0, y, where=(x >= criticals[1]), color=COLORS["red"], alpha=0.35
            )
    elif tail == "left" and criticals:
        ax_test.fill_between(
            x,
            0,
            y,
            where=(x <= criticals[0]),
            color=COLORS["red"],
            alpha=0.35,
            label="Rejection region",
        )
    elif tail == "right" and criticals:
        ax_test.fill_between(
            x,
            0,
            y,
            where=(x >= criticals[0]),
            color=COLORS["red"],
            alpha=0.35,
            label="Rejection region",
        )

    ymax = max(float(np.max(y)) if len(y) else 1.0, 0.01)
    for index, critical_value in enumerate(criticals):
        ax_test.axvline(
            critical_value,
            color=COLORS["red"],
            linestyle="--",
            linewidth=1.5,
            label="Critical value" if index == 0 else None,
        )
        ax_test.text(
            critical_value,
            ymax * 0.84,
            f"CV={_format_number(critical_value, 4)}",
            rotation=90,
            ha="right",
            va="top",
            color=COLORS["red"],
            fontsize=8.5,
        )

    if finite_stat is not None:
        stat_x = finite_stat
        ax_test.axvline(
            stat_x,
            color=COLORS["orange"],
            linewidth=2.0,
            linestyle="-",
            label=f"Test statistic = {_format_number(statistic, 5)}",
        )
        ax_test.scatter(
            [stat_x], [float(dist.pdf(stat_x))], color=COLORS["orange"], s=48, zorder=5
        )
    else:
        stat_x = (
            x_min + 0.02 * (x_max - x_min)
            if float(statistic) < 0
            else x_max - 0.02 * (x_max - x_min)
        )
        ax_test.axvline(
            stat_x,
            color=COLORS["orange"],
            linewidth=2.0,
            linestyle="-",
            label=f"Test statistic = {_format_number(statistic, 5)}",
        )

    ax_test.set_xlim(x_min, x_max)
    ax_test.set_ylim(bottom=0, top=ymax * 1.18)
    ax_test.set_xlabel("Test-statistic value", fontsize=10)
    ax_test.set_ylabel("Density", fontsize=10)
    ax_test.legend(
        loc="upper right", frameon=False, labelcolor=COLORS["muted"], fontsize=8.5
    )
    fig.tight_layout(pad=2.2)
    return fig


def format_result_text(parameter: str, result: Dict[str, Any]) -> str:
    ci = result["ci"]
    test = result.get("test")
    lines = [
        f"{PARAMETER_TITLES[parameter]}",
        "=" * 78,
        f"Sample size (n): {ci['n']}",
        f"Point estimate: {_format_number(ci['estimate'], 10)}",
        f"Confidence level: {ci['confidence']:.6g} ({ci['confidence'] * 100:.4g}%)",
        f"Confidence interval: ({_format_number(ci['lower'], 8)}, {_format_number(ci['upper'], 8)})",
        f"Method: {ci['method']}",
    ]
    if ci.get("df") is not None:
        lines.append(f"Degrees of freedom (df): {ci['df']}")
    lines.append("")
    lines.append("Hypothesis Test")
    lines.append("-" * 78)
    if test is None:
        lines.append("Not computed (no null value entered).")
    elif test.get("statistic") is None:
        lines.append(f"Decision: {test.get('decision', 'Test not computed')}")
        lines.append(test.get("conclusion", ""))
        if test.get("warnings"):
            lines.extend(test["warnings"])
    else:
        symbol = {"Mean": "μ", "Variance": "σ²", "Proportion": "p"}[parameter]
        lines.append(f"H0: {symbol} = {_format_number(test['null'])}")
        alt_symbol = {"two-sided": "≠", "left": "<", "right": ">"}[test["tail"]]
        lines.append(f"H1: {symbol} {alt_symbol} {_format_number(test['null'])}")
        lines.append(f"Alpha (α): {test['alpha']:.6g}")
        lines.append(
            f"Test statistic ({test['distribution']}): {_format_number(test['statistic'], 8)}"
        )
        if test.get("df") is not None:
            lines.append(f"Degrees of freedom (df): {test['df']}")
        if test["critical_values"]:
            critical_text = ", ".join(
                f"{label}: {_format_number(value, 8)}"
                for label, value in zip(
                    test.get("critical_labels", []), test["critical_values"]
                )
            )
            lines.append(f"Critical value(s): {critical_text}")
        else:
            lines.append("Critical value(s): N/A")
        lines.append(f"p-value: {_format_number(test['p_value'], 8)}")
        lines.append(f"Decision: {test['decision']}")
        lines.append(f"Conclusion: {test['conclusion']}")
        if test.get("warnings"):
            lines.extend(test["warnings"])
    return "\n".join(lines)


# ===========================================================================
# [FRONT / WIDGETS] UI components
# ===========================================================================

def make_frame(parent: Any, card: bool = False, **kwargs: Any) -> Any:
    if CUSTOMTKINTER_AVAILABLE:
        fg = kwargs.pop("fg_color", COLORS["panel"] if card else COLORS["app"])
        corner = kwargs.pop("corner_radius", 14 if card else 0)
        border = kwargs.pop("border_width", 1 if card else 0)
        return ctk.CTkFrame(
            parent,
            fg_color=fg,
            corner_radius=corner,
            border_width=border,
            border_color=COLORS["border"],
            **kwargs,
        )
    kwargs.pop("fg_color", None)
    kwargs.pop("corner_radius", None)
    kwargs.pop("border_width", None)
    kwargs.pop("border_color", None)
    bg = kwargs.pop("bg", "#00000000")
    return tk.Frame(
        parent,
        bg=COLORS["panel"] if card else (COLORS["app"] if bg == "#00000000" else bg),
        highlightthickness=1 if card else 0,
        highlightbackground=COLORS["border"] if card else COLORS["app"],
        **kwargs,
    )


def make_label(
    parent: Any,
    text: str,
    font: Tuple[Any, ...] = ("Segoe UI", 12),
    color: str = "text",
    **kwargs: Any,
) -> Any:
    fg = COLORS.get(color, color)
    if CUSTOMTKINTER_AVAILABLE:
        return ctk.CTkLabel(
            parent,
            text=text,
            font=font,
            text_color=fg,
            anchor=kwargs.pop("anchor", "w"),
            justify=kwargs.pop("justify", "left"),
            **kwargs,
        )
    return tk.Label(
        parent,
        text=text,
        font=font,
        fg=fg,
        bg=kwargs.pop("bg", COLORS["panel"]),
        anchor=kwargs.pop("anchor", "w"),
        justify=kwargs.pop("justify", "left"),
        **kwargs,
    )


def make_entry(parent: Any, width: int = 180, placeholder: str = "") -> Any:
    if CUSTOMTKINTER_AVAILABLE:
        return ctk.CTkEntry(
            parent,
            width=width,
            height=38,
            placeholder_text=placeholder,
            font=("Segoe UI", 12),
            fg_color=COLORS["input"],
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            placeholder_text_color=COLORS["muted"],
        )
    return tk.Entry(
        parent,
        width=max(12, int(width / 8)),
        font=("Segoe UI", 12),
        bg=COLORS["input"],
        fg=COLORS["text"],
        insertbackground=COLORS["text"],
        relief="flat",
        highlightthickness=1,
        highlightbackground=COLORS["border"],
        highlightcolor=COLORS["accent"],
    )


def make_button(
    parent: Any,
    text: str,
    command: Any,
    primary: bool = False,
    width: Optional[int] = None,
) -> Any:
    if CUSTOMTKINTER_AVAILABLE:
        return ctk.CTkButton(
            parent,
            text=text,
            command=command,
            fg_color=COLORS["accent"] if primary else COLORS["panel_alt"],
            hover_color=COLORS["accent_hover"] if primary else "#2b3749",
            text_color="#ffffff",
            height=40,
            corner_radius=10,
            width=width or 170,
            font=("Segoe UI", 12, "bold" if primary else "normal"),
        )
    return tk.Button(
        parent,
        text=text,
        command=command,
        bg=COLORS["accent"] if primary else COLORS["panel_alt"],
        fg="#ffffff",
        activebackground=COLORS["accent_hover"],
        activeforeground="#ffffff",
        relief="flat",
        bd=0,
        padx=14,
        pady=8,
        cursor="hand2",
        font=("Segoe UI", 11, "bold" if primary else "normal"),
    )


def make_textbox(
    parent: Any, height: int = 5, width: int = 34, state: str = "normal"
) -> Any:
    if CUSTOMTKINTER_AVAILABLE:
        return ctk.CTkTextbox(
            parent,
            height=height * 24,
            width=width * 9,
            font=("Consolas", 12),
            fg_color=COLORS["input"],
            text_color=COLORS["text"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=10,
            wrap="word",
        )
    return tk.Text(
        parent,
        height=height,
        width=width,
        font=("Consolas", 12),
        bg=COLORS["input"],
        fg=COLORS["text"],
        insertbackground=COLORS["text"],
        relief="flat",
        wrap="word",
        highlightthickness=1,
        highlightbackground=COLORS["border"],
        highlightcolor=COLORS["accent"],
        state=state,
    )


def make_combo(parent: Any, values: Sequence[str], width: int = 170) -> Any:
    if CUSTOMTKINTER_AVAILABLE:
        combo = ctk.CTkComboBox(
            parent,
            values=list(values),
            width=width,
            height=38,
            font=("Segoe UI", 12),
            dropdown_font=("Segoe UI", 12),
            fg_color=COLORS["input"],
            border_color=COLORS["border"],
            button_color=COLORS["panel_alt"],
            button_hover_color=COLORS["accent_hover"],
            text_color=COLORS["text"],
            dropdown_fg_color=COLORS["panel"],
            dropdown_text_color=COLORS["text"],
        )
        if values:
            combo.set(values[0])
        return combo
    combo = ttk.Combobox(
        parent,
        values=list(values),
        width=max(14, int(width / 8)),
        font=("Segoe UI", 11),
        state="readonly",
    )
    if values:
        combo.set(values[0])
    return combo


def set_textbox_content(widget: Any, text: str, disabled: bool = False) -> None:
    try:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        if disabled:
            widget.configure(state="disabled")
    except Exception:
        pass


def get_textbox_content(widget: Any) -> str:
    return widget.get("1.0", "end-1c")


def create_field(
    parent: Any,
    label_text: str,
    default: str = "",
    width: int = 180,
    row: int = 0,
    column: int = 0,
    colspan: int = 1,
) -> Any:
    field_frame = (
        make_frame(parent, fg_color="transparent")
        if CUSTOMTKINTER_AVAILABLE
        else tk.Frame(parent, bg=COLORS["panel"])
    )
    field_frame.grid(
        row=row, column=column, columnspan=colspan, sticky="ew", padx=6, pady=5
    )
    make_label(field_frame, label_text, ("Segoe UI", 11), "muted").pack(
        anchor="w", pady=(0, 4)
    )
    entry = make_entry(field_frame, width=width)
    entry.pack(fill="x")
    if default != "":
        entry.insert(0, default)
    return entry


# ===========================================================================
# [FRONT & CONTROLLER] Application window and event handlers
# ===========================================================================

class AdvancedStatisticsApp(ctk.CTk if CUSTOMTKINTER_AVAILABLE else tk.Tk):
    def __init__(self) -> None:
        if CUSTOMTKINTER_AVAILABLE:
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("blue")
        super().__init__()
        self.title("Statistics Calculator")
        self.geometry("1520x960")
        self.minsize(1160, 780)
        try:
            self.configure(fg_color=COLORS["app"])
        except Exception:
            self.configure(bg=COLORS["app"])

        self.results: Dict[str, Dict[str, Any]] = {}
        self.current_parameter = "Mean"
        self._build_ttk_style()
        self._build_ui()
        self._show_result("Mean")

    def _build_ttk_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TNotebook", background=COLORS["app"], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            padding=(22, 11),
            borderwidth=0,
            font=("Segoe UI", 11, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["accent"])],
            foreground=[("selected", "#ffffff")],
        )

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = make_frame(self, fg_color=COLORS["app"])
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(16, 10))
        header.grid_columnconfigure(0, weight=1)
        make_label(
            header,
            "Confidence Intervals & Hypothesis Testing",
            ("Segoe UI", 22, "bold"),
            "text",
        ).grid(row=0, column=0, sticky="w")
        make_label(
            header,
            "Mean (μ)  •  Variance (σ²)  •  Proportion (p)",
            ("Segoe UI", 12),
            "muted",
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.status_label = make_label(header, "Ready", ("Segoe UI", 11, "bold"), "green")
        self.status_label.grid(row=0, column=1, rowspan=2, sticky="e", padx=(15, 0))

        self.notebook = ttk.Notebook(self)
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 18))
        self.manual_tab = make_frame(self.notebook)
        self.results_tab = make_frame(self.notebook)
        self.notebook.add(self.manual_tab, text="  Inputs  ")
        self.notebook.add(self.results_tab, text="  Results & Charts  ")
        self._build_manual_tab()
        self._build_results_tab()

    def _set_status(self, message: str, color: str = "green") -> None:
        if CUSTOMTKINTER_AVAILABLE:
            self.status_label.configure(
                text=message, text_color=COLORS.get(color, color)
            )
        else:
            self.status_label.configure(text=message, fg=COLORS.get(color, color))

    def _settings_row(self, parent: Any) -> Dict[str, Any]:
        panel = make_frame(parent, card=True)
        fields: Dict[str, Any] = {}
        labels = [("Confidence level", "0.95"), ("Alpha (α)", "0.05")]
        for index, (label_text, default) in enumerate(labels):
            fields["confidence" if index == 0 else "alpha"] = create_field(
                panel, label_text, default, width=160, row=0, column=index * 2
            )
        tail_frame = (
            make_frame(panel, fg_color="transparent")
            if CUSTOMTKINTER_AVAILABLE
            else tk.Frame(panel, bg=COLORS["panel"])
        )
        tail_frame.grid(row=0, column=4, columnspan=2, sticky="ew", padx=6, pady=5)
        make_label(tail_frame, "Tail", ("Segoe UI", 11), "muted").pack(
            anchor="w", pady=(0, 4)
        )
        tail_combo = make_combo(tail_frame, ["two-sided", "left", "right"], width=170)
        tail_combo.pack(fill="x")
        fields["tail"] = tail_combo
        for col in range(6):
            panel.grid_columnconfigure(col, weight=1)
        return {"frame": panel, **fields}

    def _build_manual_tab(self) -> None:
        tab = self.manual_tab
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        settings = self._settings_row(tab)
        settings["frame"].grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 12))
        self.manual_confidence = settings["confidence"]
        self.manual_alpha = settings["alpha"]
        self.manual_tail = settings["tail"]

        cards = make_frame(tab, fg_color="transparent")
        cards.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        for col in range(3):
            cards.grid_columnconfigure(col, weight=1, uniform="manual")
        cards.grid_rowconfigure(0, weight=1)

        self.manual_fields: Dict[str, Dict[str, Any]] = {}
        self.manual_fields["Mean"] = self._build_mean_card(cards, 0)
        self.manual_fields["Variance"] = self._build_variance_card(cards, 1)
        self.manual_fields["Proportion"] = self._build_proportion_card(cards, 2)

        actions = make_frame(tab, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", padx=15, pady=(0, 12))
        make_button(
            actions, "Run All", self.run_all_manual, primary=True, width=180
        ).pack(side="left", padx=(0, 10))
        make_button(
            actions, "Clear", self.clear_manual_inputs, width=150
        ).pack(side="left")

    def _card_base(self, parent: Any, title: str, column: int) -> Any:
        card = make_frame(parent, card=True)
        card.grid(row=0, column=column, sticky="nsew", padx=6, pady=4)
        card.grid_columnconfigure(0, weight=1)
        make_label(card, title, ("Segoe UI", 17, "bold"), "text").grid(
            row=0, column=0, sticky="w", padx=14, pady=(14, 10)
        )
        return card

    def _build_mean_card(self, parent: Any, column: int) -> Dict[str, Any]:
        card = self._card_base(parent, "Mean (μ)", column)
        make_label(
            card,
            "Sample values (comma / space / newline)",
            ("Segoe UI", 11),
            "muted",
        ).grid(row=1, column=0, sticky="w", padx=14, pady=(2, 4))
        raw = make_textbox(card, height=5, width=42)
        raw.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
        fields = {}
        field_grid = make_frame(card, fg_color="transparent")
        field_grid.grid(row=3, column=0, sticky="ew", padx=8)
        field_grid.grid_columnconfigure(0, weight=1)
        field_grid.grid_columnconfigure(1, weight=1)
        fields["n"] = create_field(field_grid, "n", "", 150, 0, 0)
        fields["xbar"] = create_field(field_grid, "x̄", "", 150, 0, 1)
        fields["s"] = create_field(field_grid, "s", "", 150, 1, 0)
        fields["sigma"] = create_field(field_grid, "σ (optional)", "", 150, 1, 1)
        fields["mu0"] = create_field(card, "μ₀ (H0 value)", "", 320, 4, 0)
        make_button(
            card,
            "Calculate Mean",
            lambda: self.run_manual_parameter("Mean"),
            primary=True,
            width=190,
        ).grid(row=5, column=0, sticky="ew", padx=14, pady=(12, 16))
        return {"raw": raw, **fields}

    def _build_variance_card(self, parent: Any, column: int) -> Dict[str, Any]:
        card = self._card_base(parent, "Variance (σ²)", column)
        make_label(
            card,
            "Sample values (comma / space / newline)",
            ("Segoe UI", 11),
            "muted",
        ).grid(row=1, column=0, sticky="w", padx=14, pady=(2, 4))
        raw = make_textbox(card, height=5, width=42)
        raw.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
        fields = {}
        field_grid = make_frame(card, fg_color="transparent")
        field_grid.grid(row=3, column=0, sticky="ew", padx=8)
        field_grid.grid_columnconfigure(0, weight=1)
        field_grid.grid_columnconfigure(1, weight=1)
        fields["n"] = create_field(field_grid, "n", "", 150, 0, 0)
        fields["s"] = create_field(field_grid, "s", "", 150, 0, 1)
        fields["s2"] = create_field(field_grid, "s²", "", 150, 1, 0)
        fields["sigma0_sq"] = create_field(field_grid, "σ₀² (H0 value)", "", 150, 1, 1)
        make_button(
            card,
            "Calculate Variance",
            lambda: self.run_manual_parameter("Variance"),
            primary=True,
            width=190,
        ).grid(row=5, column=0, sticky="ew", padx=14, pady=(12, 16))
        return {"raw": raw, **fields}

    def _build_proportion_card(self, parent: Any, column: int) -> Dict[str, Any]:
        card = self._card_base(parent, "Proportion (p)", column)
        fields = {}
        field_grid = make_frame(card, fg_color="transparent")
        field_grid.grid(row=1, column=0, sticky="ew", padx=8, pady=(6, 0))
        field_grid.grid_columnconfigure(0, weight=1)
        field_grid.grid_columnconfigure(1, weight=1)
        fields["k"] = create_field(field_grid, "k (successes)", "", 150, 0, 0)
        fields["n"] = create_field(field_grid, "n", "", 150, 0, 1)
        fields["phat"] = create_field(field_grid, "p̂", "", 150, 1, 0)
        fields["p0"] = create_field(field_grid, "p₀ (H0 value)", "", 150, 1, 1)
        make_button(
            card,
            "Calculate Proportion",
            lambda: self.run_manual_parameter("Proportion"),
            primary=True,
            width=190,
        ).grid(row=5, column=0, sticky="ew", padx=14, pady=(24, 16))
        return fields

    def _build_results_tab(self) -> None:
        tab = self.results_tab
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        top = make_frame(tab, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 8))
        top.grid_columnconfigure(0, weight=1)
        make_label(top, "Results", ("Segoe UI", 17, "bold"), "text").grid(
            row=0, column=0, sticky="w"
        )
        export_holder = make_frame(top, fg_color="transparent")
        export_holder.grid(row=0, column=1, sticky="e")
        make_button(
            export_holder, "Save Chart", self.save_current_chart, width=155
        ).pack(side="left", padx=5)
        make_button(
            export_holder, "Export Report", self.export_report, width=165
        ).pack(side="left", padx=5)

        nav = make_frame(tab, card=True)
        nav.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))
        self.nav_buttons: Dict[str, Any] = {}
        for parameter in PARAMETER_ORDER:
            button = make_button(
                nav,
                PARAMETER_TITLES[parameter],
                lambda p=parameter: self._show_result(p),
                width=195,
            )
            button.pack(side="left", padx=8, pady=9)
            self.nav_buttons[parameter] = button

        content = make_frame(tab, fg_color="transparent")
        content.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 16))
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(1, weight=1)
        text_panel = make_frame(content, card=True)
        text_panel.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        text_panel.grid_columnconfigure(0, weight=1)
        self.result_text = make_textbox(text_panel, height=12, width=140)
        self.result_text.grid(row=0, column=0, sticky="ew", padx=12, pady=12)
        self.plot_panel = make_frame(content, card=True)
        self.plot_panel.grid(row=1, column=0, sticky="nsew")
        self.plot_panel.grid_columnconfigure(0, weight=1)
        self.plot_panel.grid_rowconfigure(0, weight=1)
        self.current_canvas: Optional[FigureCanvasTkAgg] = None
        self.current_figure: Optional[Figure] = None

    def _read_manual_settings(self) -> Tuple[float, float, str]:
        confidence = _validate_confidence(
            _finite_number(self.manual_confidence.get(), "confidence level")
        )
        alpha = _validate_alpha(_finite_number(self.manual_alpha.get(), "alpha"))
        tail = _validate_tail(self.manual_tail.get())
        return confidence, alpha, tail

    def _manual_mean_inputs(
        self,
    ) -> Tuple[int, float, Optional[float], Optional[float], Optional[float]]:
        fields = self.manual_fields["Mean"]
        raw_text = get_textbox_content(fields["raw"]).strip()
        sigma = _get_optional_entry(fields["sigma"], "population σ")
        if raw_text:
            data = _parse_sample(raw_text)
            n = int(data.size)
            xbar = float(np.mean(data))
            sample_std = float(np.std(data, ddof=1)) if n >= 2 else None
        else:
            n_text = fields["n"].get().strip()
            xbar_text = fields["xbar"].get().strip()
            if not n_text or not xbar_text:
                raise ValueError("Mean: enter sample values or both n and x̄.")
            n = _positive_int(n_text, "n")
            xbar = _finite_number(xbar_text, "x̄")
            sample_std = _get_optional_entry(fields["s"], "s")
        mu0 = _get_optional_entry(fields["mu0"], "μ₀")
        return n, xbar, sample_std, sigma, mu0

    def _manual_variance_inputs(self) -> Tuple[int, float, Optional[float]]:
        fields = self.manual_fields["Variance"]
        raw_text = get_textbox_content(fields["raw"]).strip()
        if raw_text:
            data = _parse_sample(raw_text)
            n = int(data.size)
            if n < 2:
                raise ValueError("Variance needs at least 2 sample values (n ≥ 2).")
            sample_variance = float(np.var(data, ddof=1))
        else:
            n_text = fields["n"].get().strip()
            if not n_text:
                raise ValueError("Variance: enter sample values or n with s² / s.")
            n = _positive_int(n_text, "n", minimum=2)
            s2 = _get_optional_entry(fields["s2"], "s²")
            s = _get_optional_entry(fields["s"], "s")
            if s2 is None and s is None:
                raise ValueError("Variance: enter s² or s.")
            if s2 is not None and s2 < 0:
                raise ValueError("s² cannot be negative.")
            if s is not None and s < 0:
                raise ValueError("s cannot be negative.")
            sample_variance = s2 if s2 is not None else s * s  # type: ignore[operator]
        sigma0_sq = _get_optional_entry(fields["sigma0_sq"], "σ₀²")
        return n, sample_variance, sigma0_sq

    def _manual_proportion_inputs(self) -> Tuple[int, float, Optional[float]]:
        fields = self.manual_fields["Proportion"]
        n_text = fields["n"].get().strip()
        if not n_text:
            raise ValueError("Proportion: enter n.")
        n = _positive_int(n_text, "n")
        k_text = fields["k"].get().strip()
        phat_text = fields["phat"].get().strip()
        if k_text:
            k_num = _finite_number(k_text, "k")
            if not k_num.is_integer():
                raise ValueError("k must be a whole number.")
            k = int(k_num)
            if not 0 <= k <= n:
                raise ValueError("k must satisfy 0 ≤ k ≤ n.")
            p_hat = k / n
        elif phat_text:
            p_hat = _validate_probability(_finite_number(phat_text, "p̂"), "p̂")
        else:
            raise ValueError("Proportion: enter k or p̂.")
        p0 = _get_optional_entry(fields["p0"], "p₀")
        if p0 is not None:
            p0 = _validate_probability(p0, "p₀")
        return n, p_hat, p0

    def _build_manual_result(self, parameter: str) -> Dict[str, Any]:
        confidence, alpha, tail = self._read_manual_settings()
        if parameter == "Mean":
            n, xbar, sample_std, sigma, mu0 = self._manual_mean_inputs()
            ci = mean_confidence_interval(n, xbar, sample_std, sigma, confidence)
            test = (
                mean_hypothesis_test(n, xbar, sample_std, sigma, mu0, alpha, tail)
                if mu0 is not None
                else None
            )
        elif parameter == "Variance":
            n, sample_variance, sigma0_sq = self._manual_variance_inputs()
            ci = variance_confidence_interval(n, sample_variance, confidence)
            test = (
                variance_hypothesis_test(n, sample_variance, sigma0_sq, alpha, tail)
                if sigma0_sq is not None
                else None
            )
        else:
            n, p_hat, p0 = self._manual_proportion_inputs()
            ci = proportion_confidence_interval(n, p_hat, confidence)
            test = (
                proportion_hypothesis_test(n, p_hat, p0, alpha, tail)
                if p0 is not None
                else None
            )
        return {"ci": ci, "test": test}

    def run_manual_parameter(self, parameter: str) -> None:
        try:
            result = self._build_manual_result(parameter)
            self._store_result(parameter, result)
            self._set_status(f"{parameter} done", "green")
            self.notebook.select(self.results_tab)
            self._show_result(parameter)
        except Exception as exc:
            self._set_status(f"{parameter} error", "orange")
            messagebox.showerror(f"{parameter} input error", str(exc), parent=self)

    def run_all_manual(self) -> None:
        successful: List[str] = []
        errors: List[str] = []
        for parameter in PARAMETER_ORDER:
            try:
                result = self._build_manual_result(parameter)
                self._store_result(parameter, result)
                successful.append(parameter)
            except Exception as exc:
                fields = self.manual_fields[parameter]
                if parameter in ("Mean", "Variance"):
                    has_input = bool(get_textbox_content(fields["raw"]).strip()) or any(
                        fields[key].get().strip()
                        for key in ("n", "xbar", "s", "sigma", "s2")
                        if key in fields
                    )
                else:
                    has_input = any(
                        fields[key].get().strip() for key in ("k", "n", "phat")
                    )
                if has_input:
                    errors.append(f"{parameter}: {exc}")
        if not successful:
            messagebox.showwarning(
                "No input", "Fill at least one parameter.", parent=self
            )
            self._set_status("No input", "orange")
            return
        self.notebook.select(self.results_tab)
        self._show_result(successful[0])
        if errors:
            messagebox.showwarning("Skipped", "\n\n".join(errors), parent=self)
        self._set_status(f"Done: {', '.join(successful)}", "green" if not errors else "orange")

    def clear_manual_inputs(self) -> None:
        for _parameter, fields in self.manual_fields.items():
            for key, widget in fields.items():
                try:
                    if key == "raw":
                        widget.delete("1.0", "end")
                    else:
                        widget.delete(0, "end")
                except Exception:
                    pass
        self._set_status("Cleared", "muted")

    def _store_result(self, parameter: str, result: Dict[str, Any]) -> None:
        result["figure"] = create_parameter_figure(
            parameter, result["ci"], result.get("test")
        )
        result["text"] = format_result_text(parameter, result)
        self.results[parameter] = result

    def _show_result(self, parameter: str) -> None:
        self.current_parameter = parameter
        for key, button in self.nav_buttons.items():
            if CUSTOMTKINTER_AVAILABLE:
                button.configure(
                    fg_color=COLORS["accent"] if key == parameter else COLORS["panel_alt"]
                )
            else:
                button.configure(
                    bg=COLORS["accent"] if key == parameter else COLORS["panel_alt"]
                )
        result = self.results.get(parameter)
        if result is None:
            set_textbox_content(
                self.result_text,
                f"{PARAMETER_TITLES[parameter]}\n\nNo result yet.",
                disabled=True,
            )
            self._render_placeholder_plot()
            return
        set_textbox_content(self.result_text, result.get("text", ""), disabled=True)
        self._render_figure(result.get("figure"))

    def _clear_plot_widget(self) -> None:
        if self.current_canvas is not None:
            try:
                self.current_canvas.get_tk_widget().destroy()
            except Exception:
                pass
            self.current_canvas = None
        for child in self.plot_panel.winfo_children():
            try:
                child.destroy()
            except Exception:
                pass

    def _render_figure(self, figure: Optional[Figure]) -> None:
        self._clear_plot_widget()
        if figure is None:
            self._render_placeholder_plot()
            return
        self.current_figure = figure
        self.current_canvas = FigureCanvasTkAgg(figure, master=self.plot_panel)
        widget = self.current_canvas.get_tk_widget()
        widget.configure(bg=COLORS["panel"], highlightthickness=0)
        widget.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.current_canvas.draw_idle()

    def _render_placeholder_plot(self) -> None:
        self._clear_plot_widget()
        placeholder = make_label(
            self.plot_panel,
            "No chart yet.",
            ("Segoe UI", 13),
            "muted",
        )
        placeholder.grid(row=0, column=0, sticky="nsew", padx=20, pady=40)
        self.current_figure = None

    def save_current_chart(self) -> None:
        result = self.results.get(self.current_parameter)
        if not result or result.get("figure") is None:
            messagebox.showinfo("No chart", "Calculate a parameter first.", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save chart",
            defaultextension=".png",
            initialfile=f"{self.current_parameter.lower()}_chart.png",
            filetypes=[("PNG image", "*.png"), ("PDF file", "*.pdf"), ("SVG file", "*.svg")],
        )
        if not path:
            return
        try:
            result["figure"].savefig(
                path,
                dpi=220,
                facecolor=result["figure"].get_facecolor(),
                bbox_inches="tight",
            )
            self._set_status(f"Saved: {os.path.basename(path)}", "green")
            messagebox.showinfo("Saved", f"Saved to:\n{path}", parent=self)
        except Exception as exc:
            messagebox.showerror("Error", str(exc), parent=self)

    def export_report(self) -> None:
        if not self.results:
            messagebox.showinfo("No results", "Calculate at least one parameter first.", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Export report",
            defaultextension=".txt",
            initialfile="statistics_report.txt",
            filetypes=[("Text file", "*.txt"), ("Markdown file", "*.md")],
        )
        if not path:
            return
        try:
            sections = [
                "STATISTICS REPORT",
                f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "=" * 80,
            ]
            for parameter in PARAMETER_ORDER:
                if parameter in self.results:
                    sections.append(self.results[parameter].get("text", ""))
                    sections.append("\n" + "#" * 80 + "\n")
            with open(path, "w", encoding="utf-8") as report_file:
                report_file.write("\n\n".join(sections))
            self._set_status(f"Exported: {os.path.basename(path)}", "green")
            messagebox.showinfo("Exported", f"Saved to:\n{path}", parent=self)
        except Exception as exc:
            messagebox.showerror("Error", str(exc), parent=self)


def main() -> None:
    try:
        app = AdvancedStatisticsApp()
        app.mainloop()
    except Exception as exc:
        try:
            messagebox.showerror(
                "Startup error", f"{exc}\n\n{traceback.format_exc()}"
            )
        except Exception:
            print(f"Startup error: {exc}", file=sys.stderr)
            traceback.print_exc()


if __name__ == "__main__":
    main()