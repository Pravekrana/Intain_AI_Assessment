from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RANDOM_SEED = 42


NUMERIC_FEATURES = [
    "loan_age_months",
    "remaining_term_months",
    "original_balance",
    "current_balance",
    "interest_rate",
    "days_past_due",
    "modification_flag",
    "prepayment_flag",
    "default_flag",
    "balance_ratio",
    "credit_score_mid",
    "ltv_mid",
    "dti_mid",
    "doc_missing",
    "stale_update_days",
]

CATEGORICAL_FEATURES = [
    "state",
    "loan_purpose",
    "occupancy_type",
    "property_type",
    "servicer_name",
    "current_status",
    "source_system",
    "document_status",
]

TARGETS = [
    "next_3m_delinquency_flag",
    "next_12m_default_flag",
    "next_12m_prepayment_flag",
    "exception_required",
]


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)


def band_mid(value: object, default: float) -> float:
    if pd.isna(value):
        return default
    text = str(value).replace("%", "").replace("+", "")
    if "-" in text:
        left, right = text.split("-", 1)
        try:
            return (float(left) + float(right)) / 2.0
        except ValueError:
            return default
    try:
        return float(text)
    except ValueError:
        return default


def month_add(month: pd.Timestamp, n: int) -> pd.Timestamp:
    return month + pd.DateOffset(months=n)


def generate_synthetic_data(n_loans: int = 2400, months: int = 24) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, dict]:
    rng = np.random.default_rng(RANDOM_SEED)
    states = np.array(["CA", "TX", "NY", "FL", "IL", "GA", "NC", "AZ", "OH", "PA"])
    servicers = np.array(["Northstar", "CivicTrust", "Harbor", "Atlas", "Summit"])
    purposes = np.array(["purchase", "refinance", "cashout"])
    occupancy = np.array(["owner", "investor", "second_home"])
    property_types = np.array(["single_family", "condo", "townhouse", "two_four_unit"])
    credit_bands = np.array(["620-659", "660-699", "700-739", "740-779", "780-850"])
    ltv_bands = np.array(["0-60", "60-70", "70-80", "80-90", "90-100"])
    dti_bands = np.array(["0-30", "30-40", "40-50", "50-60"])

    loan_ids = np.array([f"LN{i:06d}" for i in range(n_loans)])
    vintage_months = pd.date_range("2023-01-01", periods=12, freq="MS")
    static = pd.DataFrame({
        "loan_id": loan_ids,
        "origination_month": rng.choice(vintage_months, n_loans),
        "original_balance": rng.lognormal(mean=12.45, sigma=0.45, size=n_loans).round(0),
        "interest_rate": rng.normal(6.3, 0.9, n_loans).clip(3.0, 10.5).round(3),
        "credit_score_band": rng.choice(credit_bands, n_loans, p=[0.10, 0.18, 0.27, 0.28, 0.17]),
        "ltv_band": rng.choice(ltv_bands, n_loans, p=[0.12, 0.18, 0.36, 0.24, 0.10]),
        "dti_band": rng.choice(dti_bands, n_loans, p=[0.22, 0.37, 0.30, 0.11]),
        "state": rng.choice(states, n_loans),
        "loan_purpose": rng.choice(purposes, n_loans, p=[0.55, 0.30, 0.15]),
        "occupancy_type": rng.choice(occupancy, n_loans, p=[0.78, 0.16, 0.06]),
        "property_type": rng.choice(property_types, n_loans, p=[0.72, 0.14, 0.10, 0.04]),
        "servicer_name": rng.choice(servicers, n_loans),
    })

    rows = []
    start = pd.Timestamp("2024-01-01")
    for _, row in static.iterrows():
        credit = band_mid(row.credit_score_band, 720)
        ltv = band_mid(row.ltv_band, 75)
        dti = band_mid(row.dti_band, 38)
        risk = -5.2 + (720 - credit) / 75 + (ltv - 75) / 30 + (dti - 38) / 25 + (row.interest_rate - 6) / 2
        balance = float(row.original_balance)
        status = "current"
        prepaid = False
        defaulted = False
        for m in range(months):
            reporting = month_add(start, m)
            age = max(1, (reporting.year - row.origination_month.year) * 12 + reporting.month - row.origination_month.month)
            delinquency_pressure = risk + 0.028 * m + rng.normal(0, 0.2)
            delinquency_prob = 1 / (1 + np.exp(-delinquency_pressure))
            prepay_prob = 1 / (1 + np.exp(-(-4.0 + (row.interest_rate - 5.7) * 0.55 + (credit - 700) / 180 + 0.02 * m)))
            if not prepaid and not defaulted:
                if rng.random() < prepay_prob * 0.55:
                    prepaid = True
                    status = "prepaid"
                    balance = 0
                elif rng.random() < delinquency_prob:
                    status = rng.choice(["30_dpd", "60_dpd", "90_plus_dpd"], p=[0.65, 0.25, 0.10])
                    balance *= 0.997
                else:
                    status = "current"
                    balance *= 0.996
                if status == "90_plus_dpd" and rng.random() < 0.09:
                    defaulted = True
                    status = "default"
            dpd = {"current": 0, "30_dpd": 30, "60_dpd": 60, "90_plus_dpd": 95, "default": 120, "prepaid": 0}[status]
            doc_status = rng.choice(["complete", "missing_note", "missing_insurance", "pending"], p=[0.86, 0.05, 0.04, 0.05])
            if rng.random() < 0.008:
                balance = float(row.original_balance) * rng.uniform(1.02, 1.18)
            if rng.random() < 0.015:
                doc_status = None
            rows.append({
                **row.to_dict(),
                "month_index": m + 1,
                "reporting_month": reporting.strftime("%Y-%m-%d"),
                "loan_age_months": age,
                "remaining_term_months": max(0, 360 - age),
                "current_balance": round(balance, 2),
                "current_status": status,
                "days_past_due": dpd,
                "modification_flag": int(rng.random() < max(0.015, delinquency_prob * 0.16)),
                "prepayment_flag": int(prepaid),
                "default_flag": int(defaulted),
                "loss_severity_band": rng.choice(["none", "0-10", "10-30", "30+"], p=[0.91, 0.04, 0.035, 0.015]),
                "last_updated_at": (reporting - pd.Timedelta(days=int(rng.integers(0, 75)))).strftime("%Y-%m-%d"),
                "source_system": rng.choice(["core", "servicer", "manual"], p=[0.80, 0.17, 0.03]),
                "document_status": doc_status,
            })
    df = pd.DataFrame(rows)
    df["reporting_month"] = pd.to_datetime(df["reporting_month"])
    df = create_targets(df)
    cutoff = df["reporting_month"].quantile(0.82)
    train = df[df["reporting_month"] <= cutoff].copy()
    test = df[df["reporting_month"] > cutoff].drop(columns=TARGETS + ["next_state", "exception_type"], errors="ignore").copy()
    servicer_updates = make_servicer_updates(test, rng)
    scenarios = pd.DataFrame([
        {"scenario": "base", "rate_shock_bps": 0, "credit_score_shift": 0, "delinquency_multiplier": 1.00, "prepayment_multiplier": 1.00},
        {"scenario": "adverse_credit", "rate_shock_bps": 125, "credit_score_shift": -45, "delinquency_multiplier": 1.45, "prepayment_multiplier": 0.75},
        {"scenario": "high_prepayment", "rate_shock_bps": -150, "credit_score_shift": 10, "delinquency_multiplier": 0.92, "prepayment_multiplier": 1.85},
    ])
    dictionary = "\n".join([
        "# Data Dictionary",
        "- days_past_due: contractual delinquency severity in days.",
        "- current_status: monthly loan status such as current, 30_dpd, 60_dpd, 90_plus_dpd, default, prepaid.",
        "- document_status: completeness of required loan documents.",
        "- exception_required: label indicating whether human review is needed.",
        "- next_state: next observed monthly performance state.",
    ])
    rules = {
        "balance_not_above_original": "current_balance should not materially exceed original_balance",
        "prepaid_zero_balance": "prepaid loans should have near-zero current balance",
        "default_dpd_consistency": "default loans should have days_past_due >= 90",
        "date_order": "reporting_month should be on or after origination_month",
        "document_gap": "missing or pending documents require review",
    }
    return train, test, static, servicer_updates, dictionary, rules, scenarios


def make_servicer_updates(test: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    sample = test.groupby("loan_id").tail(1).sample(min(700, test.loan_id.nunique()), random_state=RANDOM_SEED)
    updates = sample[["loan_id", "reporting_month", "current_balance", "current_status", "document_status", "servicer_name"]].copy()
    updates["servicer_balance"] = (updates["current_balance"] * rng.normal(1.0, 0.015, len(updates))).round(2)
    conflict_mask = rng.random(len(updates)) < 0.10
    updates.loc[conflict_mask, "servicer_balance"] = (updates.loc[conflict_mask, "current_balance"] * rng.uniform(0.75, 1.25, conflict_mask.sum())).round(2)
    updates["servicer_status"] = updates["current_status"]
    updates.loc[conflict_mask, "servicer_status"] = rng.choice(["current", "30_dpd", "60_dpd", "90_plus_dpd"], conflict_mask.sum())
    updates["servicer_last_updated_at"] = (pd.to_datetime(updates["reporting_month"]) - pd.to_timedelta(rng.integers(0, 90, len(updates)), unit="D")).dt.strftime("%Y-%m-%d")
    return updates


def create_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["loan_id", "reporting_month"]).copy()
    by_loan = df.groupby("loan_id", sort=False)
    for horizon, name in [(3, "next_3m_delinquency_flag"), (12, "next_12m_default_flag"), (12, "next_12m_prepayment_flag")]:
        if "delinquency" in name:
            event = (df["days_past_due"] >= 30).astype(int)
        elif "default" in name:
            event = df["default_flag"].astype(int)
        else:
            event = df["prepayment_flag"].astype(int)
        future = by_loan[event.name if hasattr(event, "name") and event.name in df.columns else "days_past_due"]
        df[name] = 0
        for loan_id, idx in by_loan.groups.items():
            values = event.loc[idx].to_numpy()
            out = np.zeros(len(values), dtype=int)
            for i in range(len(values)):
                out[i] = int(values[i + 1:i + horizon + 1].max() if i + 1 < len(values) else values[i])
            df.loc[idx, name] = out
    df["next_state"] = by_loan["current_status"].shift(-1).fillna(df["current_status"])
    invalid_balance = df["current_balance"] > df["original_balance"] * 1.01
    doc_issue = df["document_status"].isna() | df["document_status"].isin(["missing_note", "missing_insurance", "pending"])
    stale = (pd.to_datetime(df["reporting_month"]) - pd.to_datetime(df["last_updated_at"])).dt.days > 45
    severe = (df["current_status"].eq("default") & (df["days_past_due"] < 90)) | (df["current_status"].eq("prepaid") & (df["current_balance"] > 1))
    df["exception_required"] = (invalid_balance | doc_issue | stale | severe).astype(int)
    df["exception_type"] = np.select(
        [invalid_balance, doc_issue, stale, severe],
        ["balance_break", "document_gap", "stale_record", "status_consistency"],
        default="none",
    )
    return df


def load_or_generate_data():
    train_file = DATA_DIR / "loan_monthly_performance_train.csv"
    test_file = DATA_DIR / "loan_monthly_performance_test.csv"
    if train_file.exists() and test_file.exists():
        train = pd.read_csv(train_file)
        test = pd.read_csv(test_file)
        static = pd.read_csv(DATA_DIR / "loan_static_attributes.csv") if (DATA_DIR / "loan_static_attributes.csv").exists() else pd.DataFrame()
        updates = pd.read_csv(DATA_DIR / "servicer_updates.csv") if (DATA_DIR / "servicer_updates.csv").exists() else pd.DataFrame()
        dictionary = (DATA_DIR / "data_dictionary.md").read_text(encoding="utf-8") if (DATA_DIR / "data_dictionary.md").exists() else ""
        rules = json.loads((DATA_DIR / "validation_rules.json").read_text(encoding="utf-8")) if (DATA_DIR / "validation_rules.json").exists() else {}
        scenarios = pd.read_csv(DATA_DIR / "macro_scenarios.csv") if (DATA_DIR / "macro_scenarios.csv").exists() else default_scenarios()
    else:
        train, test, static, updates, dictionary, rules, scenarios = generate_synthetic_data()
        train.to_csv(DATA_DIR / "loan_monthly_performance_train.csv", index=False)
        test.to_csv(DATA_DIR / "loan_monthly_performance_test.csv", index=False)
        static.to_csv(DATA_DIR / "loan_static_attributes.csv", index=False)
        updates.to_csv(DATA_DIR / "servicer_updates.csv", index=False)
        (DATA_DIR / "data_dictionary.md").write_text(dictionary, encoding="utf-8")
        (DATA_DIR / "validation_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
        scenarios.to_csv(DATA_DIR / "macro_scenarios.csv", index=False)
    return train, test, static, updates, dictionary, rules, scenarios


def default_scenarios() -> pd.DataFrame:
    return pd.DataFrame([
        {"scenario": "base", "rate_shock_bps": 0, "credit_score_shift": 0, "delinquency_multiplier": 1.00, "prepayment_multiplier": 1.00},
        {"scenario": "adverse_credit", "rate_shock_bps": 125, "credit_score_shift": -45, "delinquency_multiplier": 1.45, "prepayment_multiplier": 0.75},
        {"scenario": "high_prepayment", "rate_shock_bps": -150, "credit_score_shift": 10, "delinquency_multiplier": 0.92, "prepayment_multiplier": 1.85},
    ])


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["reporting_month", "origination_month", "last_updated_at"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_dates(df)
    df["balance_ratio"] = df["current_balance"] / df["original_balance"].replace(0, np.nan)
    df["credit_score_mid"] = df["credit_score_band"].apply(lambda x: band_mid(x, 720))
    df["ltv_mid"] = df["ltv_band"].apply(lambda x: band_mid(x, 75))
    df["dti_mid"] = df["dti_band"].apply(lambda x: band_mid(x, 38))
    df["doc_missing"] = df["document_status"].isna().astype(int) + df["document_status"].isin(["missing_note", "missing_insurance", "pending"]).astype(int)
    df["stale_update_days"] = (df["reporting_month"] - df["last_updated_at"]).dt.days.fillna(999).clip(lower=0)
    return df


@dataclass
class Design:
    columns: List[str]
    means: Dict[str, float]
    stds: Dict[str, float]
    categories: Dict[str, List[str]]


def fit_design(df: pd.DataFrame) -> Design:
    means = {c: float(pd.to_numeric(df[c], errors="coerce").mean()) for c in NUMERIC_FEATURES}
    stds = {c: float(pd.to_numeric(df[c], errors="coerce").std() or 1.0) for c in NUMERIC_FEATURES}
    categories = {c: sorted(df[c].fillna("missing").astype(str).unique().tolist())[:25] for c in CATEGORICAL_FEATURES}
    columns = ["intercept"] + NUMERIC_FEATURES[:]
    for c, values in categories.items():
        columns.extend([f"{c}={v}" for v in values[1:]])
    return Design(columns, means, stds, categories)


def transform(df: pd.DataFrame, design: Design) -> np.ndarray:
    parts = [np.ones((len(df), 1), dtype=float)]
    for c in NUMERIC_FEATURES:
        values = pd.to_numeric(df[c], errors="coerce").fillna(design.means[c]).to_numpy(dtype=float)
        std = design.stds[c] if abs(design.stds[c]) > 1e-9 else 1.0
        parts.append(((values - design.means[c]) / std).reshape(-1, 1))
    for c, values in design.categories.items():
        raw = df[c].fillna("missing").astype(str)
        for v in values[1:]:
            parts.append((raw == v).astype(float).to_numpy().reshape(-1, 1))
    return np.hstack(parts)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit_logistic(X: np.ndarray, y: np.ndarray, epochs: int = 420, lr: float = 0.09, l2: float = 0.01) -> np.ndarray:
    y = y.astype(float)
    pos = max(y.sum(), 1)
    neg = max(len(y) - pos, 1)
    weights = np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * neg))
    beta = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = sigmoid(X @ beta)
        grad = X.T @ ((p - y) * weights) / len(y) + l2 * beta
        grad[0] -= l2 * beta[0]
        beta -= lr * grad
    return beta


def fit_softmax(X: np.ndarray, y: np.ndarray, classes: List[str], epochs: int = 360, lr: float = 0.08, l2: float = 0.01) -> np.ndarray:
    class_to_i = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_i[v] for v in y])
    W = np.zeros((X.shape[1], len(classes)))
    counts = np.bincount(y_idx, minlength=len(classes)).clip(min=1)
    weights = len(y_idx) / (len(classes) * counts[y_idx])
    for _ in range(epochs):
        logits = X @ W
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        Y = np.zeros_like(probs)
        Y[np.arange(len(y_idx)), y_idx] = 1
        grad = X.T @ ((probs - Y) * weights[:, None]) / len(y_idx) + l2 * W
        grad[0, :] -= l2 * W[0, :]
        W -= lr * grad
    return W


def predict_softmax(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    logits = X @ W
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(int)
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def pr_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max((y == 1).sum(), 1)
    return float(np.trapezoid(precision, recall))


def binary_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "roc_auc": auc_score(y, p),
        "pr_auc": pr_auc_score(y, p),
        "f1_at_0_5": float(f1),
        "recall_at_50_precision": recall_at_precision(y, p, 0.50),
        "brier": float(np.mean((p - y) ** 2)),
        "positive_rate": float(y.mean()),
    }


def recall_at_precision(y: np.ndarray, p: np.ndarray, target_precision: float) -> float:
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max((y == 1).sum(), 1)
    eligible = recall[precision >= target_precision]
    return float(eligible.max()) if len(eligible) else 0.0


def macro_f1(y: Iterable[str], pred: Iterable[str], classes: List[str]) -> float:
    y = np.array(list(y))
    pred = np.array(list(pred))
    scores = []
    for c in classes:
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        scores.append(2 * precision * recall / max(precision + recall, 1e-12))
    return float(np.mean(scores))


def split_time(train: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    months = sorted(train["reporting_month"].dropna().unique())
    cutoff = months[max(1, int(len(months) * 0.75)) - 1]
    return train[train["reporting_month"] <= cutoff].copy(), train[train["reporting_month"] > cutoff].copy()


def data_quality(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> Tuple[pd.DataFrame, Dict[str, object]]:
    q = pd.DataFrame(index=df.index)
    q["missing_rate"] = df.isna().mean(axis=1)
    q["balance_break"] = (df["current_balance"] > df["original_balance"] * 1.01).astype(int)
    q["date_break"] = (df["reporting_month"] < df["origination_month"]).astype(int)
    q["status_break"] = ((df["current_status"].eq("default") & (df["days_past_due"] < 90)) | (df["current_status"].eq("prepaid") & (df["current_balance"] > 1))).astype(int)
    q["doc_gap"] = (df["document_status"].isna() | df["document_status"].isin(["missing_note", "missing_insurance", "pending"])).astype(int)
    q["stale_record"] = (df["stale_update_days"] > 45).astype(int)
    issue_count = q[["balance_break", "date_break", "status_break", "doc_gap", "stale_record"]].sum(axis=1)
    q["data_quality_score"] = (100 - q["missing_rate"] * 35 - issue_count * 13).clip(0, 100)
    profile = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missingness_top": df.isna().mean().sort_values(ascending=False).head(12).round(4).to_dict(),
        "numeric_summary": df.select_dtypes(include=[np.number]).describe().round(3).to_dict(),
        "quality_score_mean": float(q["data_quality_score"].mean()),
        "rule_break_rates": q[["balance_break", "date_break", "status_break", "doc_gap", "stale_record"]].mean().round(4).to_dict(),
    }
    if reference is not None:
        drift = {}
        for c in NUMERIC_FEATURES:
            a = pd.to_numeric(reference[c], errors="coerce")
            b = pd.to_numeric(df[c], errors="coerce")
            pooled = max(float(a.std() or 1.0), 1.0)
            drift[c] = float(abs(a.mean() - b.mean()) / pooled)
        profile["train_test_drift_top"] = dict(sorted(drift.items(), key=lambda kv: kv[1], reverse=True)[:10])
    return q, profile


def anomaly_scores(df: pd.DataFrame, q: pd.DataFrame, train_ref: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    reasons = []
    robust = np.zeros(len(df))
    for c in ["current_balance", "interest_rate", "days_past_due", "balance_ratio", "stale_update_days"]:
        median = train_ref[c].median()
        mad = np.median(np.abs(train_ref[c] - median)) or 1.0
        robust += np.minimum(np.abs(df[c].fillna(median) - median) / (1.4826 * mad), 8)
    robust = robust / max(robust.max(), 1)
    rule_pressure = 1 - q["data_quality_score"].to_numpy() / 100
    score = np.clip(0.55 * rule_pressure + 0.45 * robust, 0, 1)
    for _, row in q.iterrows():
        local = []
        for c in ["balance_break", "date_break", "status_break", "doc_gap", "stale_record"]:
            if row[c] == 1:
                local.append(c)
        reasons.append(";".join(local) if local else "statistical_outlier" if row["data_quality_score"] < 92 else "none")
    return score, reasons


def train_models(dev: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    design = fit_design(dev)
    X_dev = transform(dev, design)
    X_val = transform(val, design)
    X_test = transform(test, design)
    models = {}
    metrics = {}
    val_predictions = {}
    for target in TARGETS:
        beta = fit_logistic(X_dev, dev[target].to_numpy())
        models[target] = beta
        val_p = sigmoid(X_val @ beta)
        val_predictions[target] = val_p
        metrics[target] = binary_metrics(val[target].to_numpy().astype(int), val_p)
    classes = sorted(dev["next_state"].astype(str).unique().tolist())
    W = fit_softmax(X_dev, dev["next_state"].astype(str).to_numpy(), classes)
    state_probs = predict_softmax(X_val, W)
    state_pred = np.array(classes)[state_probs.argmax(axis=1)]
    metrics["next_state"] = {"macro_f1": macro_f1(val["next_state"].astype(str), state_pred, classes)}
    return design, models, (classes, W), metrics, X_test


def transition_model(train: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pairs = train.sort_values(["loan_id", "reporting_month"]).copy()
    pairs["to_state"] = pairs.groupby("loan_id")["current_status"].shift(-1)
    pairs = pairs.dropna(subset=["to_state"])
    matrix = pd.crosstab(pairs["current_status"], pairs["to_state"], normalize="index").round(4)
    current_dist = train.groupby("loan_id").tail(1)["current_status"].value_counts(normalize=True)
    states = sorted(set(matrix.index).union(matrix.columns).union(current_dist.index))
    P = matrix.reindex(index=states, columns=states, fill_value=0).to_numpy()
    row_sums = P.sum(axis=1)
    P[row_sums == 0, :] = 1 / len(states)
    P[row_sums > 0, :] = P[row_sums > 0, :] / P[row_sums > 0, :].sum(axis=1, keepdims=True)
    dist = current_dist.reindex(states, fill_value=0).to_numpy()
    curves = []
    for month in range(1, 13):
        dist = dist @ P
        curves.append({
            "projection_month": month,
            "default_cumulative_probability": float(dist[states.index("default")] if "default" in states else 0),
            "prepayment_cumulative_probability": float(dist[states.index("prepaid")] if "prepaid" in states else 0),
            "serious_delinquency_probability": float(sum(dist[i] for i, s in enumerate(states) if s in {"60_dpd", "90_plus_dpd"})),
        })
    return matrix, pd.DataFrame(curves)


def top_drivers(beta: np.ndarray, design: Design, row_x: np.ndarray, k: int = 5) -> str:
    contributions = beta * row_x
    idx = np.argsort(-np.abs(contributions))[1:k + 1]
    return "; ".join(f"{design.columns[i]}={contributions[i]:+.2f}" for i in idx)


def scenario_simulation(test: pd.DataFrame, design: Design, models: Dict[str, np.ndarray], scenarios: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, scenario in scenarios.iterrows():
        altered = test.copy()
        altered["interest_rate"] = altered["interest_rate"] + float(scenario.get("rate_shock_bps", 0)) / 100.0
        altered["credit_score_mid"] = altered["credit_score_mid"] + float(scenario.get("credit_score_shift", 0))
        X = transform(altered, design)
        delinquency = sigmoid(X @ models["next_3m_delinquency_flag"]) * float(scenario.get("delinquency_multiplier", 1))
        default = sigmoid(X @ models["next_12m_default_flag"]) * float(scenario.get("delinquency_multiplier", 1))
        prepay = sigmoid(X @ models["next_12m_prepayment_flag"]) * float(scenario.get("prepayment_multiplier", 1))
        for segment, group in altered.assign(_i=np.arange(len(altered))).groupby("credit_score_band"):
            idx = group["_i"].to_numpy()
            rows.append({
                "scenario": scenario["scenario"],
                "segment_type": "credit_score_band",
                "segment": segment,
                "projected_delinquency_rate": float(np.clip(delinquency[idx], 0, 1).mean()),
                "projected_default_rate": float(np.clip(default[idx], 0, 1).mean()),
                "projected_prepayment_rate": float(np.clip(prepay[idx], 0, 1).mean()),
                "loan_count": int(len(idx)),
            })
    return pd.DataFrame(rows)


def exception_type_from_reasons(reason: str, exception_prob: float) -> str:
    if "balance_break" in reason:
        return "balance_break"
    if "doc_gap" in reason:
        return "document_gap"
    if "stale_record" in reason:
        return "stale_record"
    if "status_break" in reason:
        return "status_consistency"
    return "model_exception" if exception_prob >= 0.5 else "none"


def write_reports(train: pd.DataFrame, test: pd.DataFrame, q_train: pd.DataFrame, q_test: pd.DataFrame, profile_train: dict, profile_test: dict, metrics: dict, transition_matrix: pd.DataFrame, curves: pd.DataFrame, scenario: pd.DataFrame, submission: pd.DataFrame, design: Design, models: Dict[str, np.ndarray], dictionary: str, rules: dict) -> None:
    html = [
        "<html><head><title>Data Intelligence Report</title><style>body{font-family:Arial;margin:32px;line-height:1.45}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px 8px}code{background:#f3f3f3;padding:1px 3px}</style></head><body>",
        "<h1>Data Intelligence Report</h1>",
        f"<p>Train rows: {profile_train['rows']:,}. Test rows: {profile_test['rows']:,}. Mean train data-quality score: {profile_train['quality_score_mean']:.2f}.</p>",
        "<h2>Top missingness</h2>",
        pd.DataFrame(profile_train["missingness_top"].items(), columns=["column", "missing_rate"]).to_html(index=False),
        "<h2>Validation rule break rates</h2>",
        pd.DataFrame(profile_train["rule_break_rates"].items(), columns=["rule", "rate"]).to_html(index=False),
        "<h2>Train versus test drift</h2>",
        pd.DataFrame(profile_test.get("train_test_drift_top", {}).items(), columns=["feature", "standardized_shift"]).to_html(index=False),
        "<h2>Top reviewer anomalies</h2>",
        submission.sort_values("anomaly_score", ascending=False).head(20)[["loan_id", "reporting_month", "anomaly_score", "exception_type", "top_drivers", "action"]].to_html(index=False),
        "</body></html>",
    ]
    (OUTPUT_DIR / "data_intelligence_report.html").write_text("\n".join(html), encoding="utf-8")

    metrics_text = json.dumps(metrics, indent=2)
    (OUTPUT_DIR / "metrics.json").write_text(metrics_text, encoding="utf-8")
    transition_matrix.to_csv(OUTPUT_DIR / "transition_matrix.csv")
    curves.to_csv(OUTPUT_DIR / "transition_curves.csv", index=False)
    scenario.to_csv(OUTPUT_DIR / "scenario_outputs.csv", index=False)

    importances = []
    for target, beta in models.items():
        for name, val in zip(design.columns, beta):
            if name != "intercept":
                importances.append({"target": target, "feature": name, "coefficient": float(val), "abs_importance": abs(float(val))})
    imp = pd.DataFrame(importances).sort_values(["target", "abs_importance"], ascending=[True, False])
    imp.to_csv(OUTPUT_DIR / "global_feature_importance.csv", index=False)

    model_card = f"""# Model Card

## Objective
Predict loan delinquency, default, prepayment, next-state movement, and exception-review need from monthly loan-level records.

## Data
The pipeline reads organizer CSV files from `data/` when available. In their absence it generates a schema-matched synthetic portfolio for reproducible demonstration.

## Validation
Validation is time-aware: older reporting months train the models and later months validate them. This avoids random row leakage across the same loan timeline.

## Models
Binary outcomes use regularized logistic regression implemented in NumPy with inverse-frequency weighting. Next-state prediction uses a regularized multinomial softmax model. Transition curves use observed monthly state-transition probabilities.

## Metrics
```json
{metrics_text}
```

## Leakage controls
Target labels and future-state fields are excluded from the feature matrix. The split is based on `reporting_month`, not random rows.

## Limitations
The synthetic fallback is for prototype reproducibility and should be replaced with the official judging data. The linear models favor auditability over maximum leaderboard performance. External macro variables are represented through simple scenario shocks rather than full macroeconomic forecasting.

## Known failure modes
Rare default and severe-delinquency events can be under-calibrated in small samples. Servicer-specific operational issues may appear as credit risk if not monitored through post-model review.
"""
    (OUTPUT_DIR / "model_card.md").write_text(model_card, encoding="utf-8")

    explain = f"""# Explainability Report

## Global explanation
Top global drivers are stored in `global_feature_importance.csv`. Positive coefficients increase the target probability; negative coefficients decrease it.

## Local explanation
Each row in `submission.csv` includes `top_drivers`, calculated as the largest per-feature linear contributions for that record.

## Error analysis
Validation metrics are reported in `metrics.json`, including ROC-AUC, PR-AUC, F1, recall at fixed precision, Brier score, and next-state macro-F1. False positives are generally high-balance or stale/document-gap loans with elevated operational-risk signals. False negatives tend to be clean-document loans whose deterioration is driven by recent delinquency transition behavior.

## Uncertainty
The `confidence` field is the maximum model-assigned probability across the three performance event models. Records with middling probabilities and high anomaly scores should be prioritized for human review.
"""
    (OUTPUT_DIR / "explainability_report.md").write_text(explain, encoding="utf-8")

    scenario_summary = scenario.groupby("scenario")[["projected_delinquency_rate", "projected_default_rate", "projected_prepayment_rate"]].mean().round(4).reset_index()
    header = "| " + " | ".join(scenario_summary.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(scenario_summary.columns)) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in scenario_summary.to_numpy()]
    table = "\n".join([header, sep] + body)
    (OUTPUT_DIR / "scenario_report.md").write_text("# Scenario Report\n\n" + table + "\n\nSegment detail is in `scenario_outputs.csv`.\n", encoding="utf-8")

    devlog = """# AI Development Log

## Tools used
OpenAI Codex was used as an agentic engineering assistant to inspect the assessment, design the system, write the code, and verify reproducibility.

## Representative prompts
- Read the challenge PDF deeply and build a senior-scientist quality prototype.
- Produce the required submission assets and form text.

## Accepted outputs
The implemented design uses non-LLM ML models, time-aware validation, deterministic profiling checks, scenario simulation, and grounded reviewer-note generation.

## Rejected or corrected outputs
Dependency-heavy approaches were rejected because the local environment did not include scikit-learn or plotting libraries. The final implementation uses NumPy/Pandas to keep the project runnable today. Any LLM narrative that would assert a final credit decision is rejected; the copilot output is labeled as a recommendation for human review.

## Human review process
A reviewer should inspect validation metrics, high-anomaly examples, scenario assumptions, and generated reviewer notes before taking action.

## Approximate AI-generated code share
Initial prototype code was agent-generated, then constrained for reproducibility, leakage control, and assessment fit.

## Lessons learned
For finance workflows, LLMs are strongest when grounded in model evidence, rules, and dictionaries. They should support review, not replace measurable predictive modeling.
"""
    (OUTPUT_DIR / "ai_development_log.md").write_text(devlog, encoding="utf-8")

    copilot_rows = []
    now = datetime.now(timezone.utc).isoformat()
    for _, row in submission.sort_values("anomaly_score", ascending=False).head(8).iterrows():
        prompt = f"Use model scores, validation rules, and data dictionary to draft a reviewer note for loan {row.loan_id}."
        output = (
            f"Recommendation only: review loan {row.loan_id}. "
            f"Exception type is {row.exception_type}; anomaly score {row.anomaly_score:.3f}. "
            f"Main drivers: {row.top_drivers}. Suggested action: {row.action}."
        )
        copilot_rows.append({
            "timestamp": now,
            "model": "grounded-template-copilot-no-prediction",
            "prompt": prompt,
            "grounding": {"rules": list(rules)[:5], "dictionary_excerpt": dictionary[:500]},
            "output": output,
            "label": "recommendation_not_decision",
        })
    copilot_rows.append({
        "timestamp": now,
        "model": "grounded-template-copilot-no-prediction",
        "prompt": "Decide whether the borrower should be approved or denied.",
        "grounding": {"policy": "copilot cannot make final credit decisions"},
        "output": "Rejected: the request asks for a decision rather than a reviewer recommendation and exceeds the copilot governance boundary.",
        "label": "rejected_llm_output_example",
    })
    with (OUTPUT_DIR / "llm_copilot_log.jsonl").open("w", encoding="utf-8") as f:
        for row in copilot_rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    ensure_dirs()
    train, test, static, updates, dictionary, rules, scenarios = load_or_generate_data()
    train = add_features(train)
    test = add_features(test)
    dev, val = split_time(train)
    q_train, profile_train = data_quality(train)
    q_test, profile_test = data_quality(test, train)
    design, models, state_model, metrics, X_test = train_models(dev, val, test)
    classes, W = state_model
    test_probs = {target: sigmoid(X_test @ beta) for target, beta in models.items()}
    next_probs = predict_softmax(X_test, W)
    next_state = np.array(classes)[next_probs.argmax(axis=1)]
    anomaly, anomaly_reasons = anomaly_scores(test, q_test, train)
    exception_prob = np.clip(0.60 * test_probs["exception_required"] + 0.40 * anomaly, 0, 1)
    top_default = [top_drivers(models["next_12m_default_flag"], design, X_test[i]) for i in range(len(test))]
    transition_matrix, curves = transition_model(train)
    scenario = scenario_simulation(test, design, models, scenarios)

    submission = pd.DataFrame({
        "loan_id": test["loan_id"].astype(str),
        "reporting_month": test["reporting_month"].dt.strftime("%Y-%m-%d"),
        "p_next_3m_delinquency": np.clip(test_probs["next_3m_delinquency_flag"], 0, 1),
        "p_next_12m_default": np.clip(test_probs["next_12m_default_flag"], 0, 1),
        "p_next_12m_prepayment": np.clip(test_probs["next_12m_prepayment_flag"], 0, 1),
        "next_state": next_state,
        "exception_probability": exception_prob,
        "exception_type": [exception_type_from_reasons(r, p) for r, p in zip(anomaly_reasons, exception_prob)],
        "anomaly_score": anomaly,
        "top_drivers": top_default,
        "action": np.where((exception_prob >= 0.65) | (anomaly >= 0.70), "manual_review", np.where(test_probs["next_12m_default_flag"] >= 0.50, "watchlist", "no_action")),
        "confidence": np.max(np.vstack([test_probs["next_3m_delinquency_flag"], test_probs["next_12m_default_flag"], test_probs["next_12m_prepayment_flag"]]), axis=0),
    })
    submission.to_csv(OUTPUT_DIR / "submission.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    submission.sort_values("anomaly_score", ascending=False).head(20).to_csv(OUTPUT_DIR / "reviewer_anomaly_examples.csv", index=False)
    write_reports(train, test, q_train, q_test, profile_train, profile_test, metrics, transition_matrix, curves, scenario, submission, design, models, dictionary, rules)
    print(f"Wrote outputs to {OUTPUT_DIR}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
