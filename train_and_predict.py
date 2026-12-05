#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bilingual Customer Support Ticket Triage & Automation Pipeline
Usage:
    python train_and_predict.py tickets_train.csv nuevos.csv predictions.csv
"""

import os
import re
import sys
import time
import unicodedata
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
    RandomizedSearchCV,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def normalize_text(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).lower().strip()
    if not s:
        return ""
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def get_norm_text_series(df_in):
    return df_in["text"].fillna("").astype(str).apply(normalize_text)


def is_empty_or_trivial(raw):
    norm = normalize_text(raw)
    if not norm:
        return True
    return len(norm.split()) <= 2


def extract_tabular_features(df_in):
    out = pd.DataFrame(index=df_in.index)
    raw_text = df_in["text"].fillna("").astype(str)
    norm_text = raw_text.apply(normalize_text)
    words = norm_text.apply(lambda s: s.split())

    out["char_len"] = norm_text.str.len().astype(float)
    out["word_count"] = words.apply(len).astype(float)
    out["is_empty_text"] = (out["word_count"] == 0).astype(float)
    out["is_very_short"] = (out["word_count"] <= 4).astype(float)
    out["upper_ratio"] = raw_text.apply(
        lambda s: sum(1 for c in s if c.isupper()) / max(1, sum(1 for c in s if c.isalpha()))
    ).astype(float)
    out["has_multi_clause"] = norm_text.apply(
        lambda s: float(bool(re.search(r"\b(ademas|tambien|also|by the way|por otro lado|otra cosa|on the other hand|but|pero)\b", s)))
    )
    out["has_urgent_word"] = norm_text.apply(
        lambda s: float(bool(re.search(r"\b(urgent|urgente|asap|immediately|inmediatamente)\b", s)))
    )
    out["has_repeat_contact"] = norm_text.apply(
        lambda s: float(bool(re.search(r"\b(segunda vez|second time|ya escribi|wrote before|again|otra vez)\b", s)))
    )

    out["channel_clean"] = df_in["channel"].fillna("unknown").astype(str).str.strip().str.lower()
    prio_map = {"low": 1.0, "medium": 2.0, "high": 3.0}
    out["priority_ord"] = (
        df_in["priority"].fillna("medium").astype(str).str.strip().str.lower().map(prio_map).fillna(2.0)
    )

    tenure = pd.to_numeric(df_in["customer_tenure_months"], errors="coerce")
    out["tenure_is_null"] = tenure.isnull().astype(float)
    out["tenure_filled"] = tenure.fillna(tenure.median() if not tenure.dropna().empty else 48.0)

    order_val = pd.to_numeric(df_in["order_value"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["order_val_log"] = np.log1p(order_val)
    return out


def make_preprocessor(scaler_cls=StandardScaler, max_word_features=12000, max_char_features=20000):
    num_cols = [
        "char_len", "word_count", "is_empty_text", "is_very_short",
        "upper_ratio", "has_multi_clause", "has_urgent_word",
        "has_repeat_contact", "priority_ord", "tenure_is_null",
        "tenure_filled", "order_val_log"
    ]
    return FeatureUnion([
        ("word_tfidf", Pipeline([
            ("sel", FunctionTransformer(get_norm_text_series, validate=False)),
            ("vec", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                max_features=max_word_features,
                sublinear_tf=True,
            )),
        ])),
        ("char_tfidf", Pipeline([
            ("sel", FunctionTransformer(get_norm_text_series, validate=False)),
            ("vec", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_df=0.95,
                max_features=max_char_features,
                sublinear_tf=True,
            )),
        ])),
        ("tab", Pipeline([
            ("ext", FunctionTransformer(extract_tabular_features, validate=False)),
            ("ct", ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["channel_clean"]),
                ("num", Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", scaler_cls()),
                ]), num_cols),
            ])),
        ])),
    ])


def print_library_versions():
    print("=" * 65)
    print("ENVIRONMENT & LIBRARY VERSIONS")
    print("=" * 65)
    print(f"Python      : {sys.version.split()[0]}")
    print(f"numpy       : {np.__version__}")
    print(f"pandas      : {pd.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"scipy       : {scipy.__version__}")
    print(f"matplotlib  : {matplotlib.__version__}")
    print(f"seaborn     : {sns.__version__}")
    print(f"Random Seed : {RANDOM_STATE}")
    print("=" * 65)


def compute_automation_curve(y_true, y_pred, confidences, empty_mask, thresholds=None):
    if thresholds is None:
        thresholds = np.round(np.arange(0.30, 0.96, 0.02), 2)
    rows = []
    n_total = len(y_true)
    for th in thresholds:
        auto_mask = (confidences >= th) & (~empty_mask)
        n_auto = int(auto_mask.sum())
        auto_rate = n_auto / n_total if n_total > 0 else 0.0
        auto_acc = float((y_true[auto_mask] == y_pred[auto_mask]).mean()) if n_auto > 0 else np.nan
        rows.append({
            "threshold": float(th),
            "automated_count": n_auto,
            "automation_rate": auto_rate,
            "automated_accuracy": auto_acc,
        })
    return pd.DataFrame(rows)


def select_optimal_threshold(curve_df, target_accuracy=0.92):
    valid = curve_df.dropna(subset=["automated_accuracy"])
    eligible = valid[valid["automated_accuracy"] >= target_accuracy]
    if not eligible.empty:
        best_row = eligible.sort_values(["threshold"], ascending=True).iloc[0]
        return float(best_row["threshold"]), best_row.to_dict()
    fallback = valid[valid["automation_rate"] >= 0.10]
    if not fallback.empty:
        best_row = fallback.sort_values(["automated_accuracy", "automation_rate"], ascending=[False, False]).iloc[0]
        return float(best_row["threshold"]), best_row.to_dict()
    return 0.65, {"threshold": 0.65, "automation_rate": 0.0, "automated_accuracy": np.nan}


def generate_plots(cv_df, cm, classes, class_f1_df, curve_df, chosen_th, output_dir="."):
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = cv_df.sort_values("cv_macro_f1", ascending=True)
    colors = ["#2b5c8f" if m != plot_df.iloc[-1]["model"] else "#d95f02" for m in plot_df["model"]]
    bars = ax.barh(plot_df["model"], plot_df["cv_macro_f1"], xerr=plot_df["cv_std"], color=colors, capsize=4, alpha=0.9)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("5-Fold Stratified CV Macro-F1 Score")
    ax.set_title("Model Comparison (5-Fold Stratified CV Macro-F1)")
    for bar, val in zip(bars, plot_df["cv_macro_f1"]):
        ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
        cbar_kws={"label": "Ticket Count"},
    )
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    ax.set_title("Confusion Matrix on Held-Out 20% Test Set")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    c_df = class_f1_df.sort_values("f1-score", ascending=True)
    bars = ax.barh(c_df["category"], c_df["f1-score"], color="#1b7837", alpha=0.88)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-Score (Held-Out 20% Test Set)")
    ax.set_title("Per-Class F1-Score on Held-Out 20% Test Set")
    for bar, val, sup in zip(bars, c_df["f1-score"], c_df["support"]):
        ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f} (n={int(sup)})", va="center", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "f1_by_class.png"), dpi=160)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(9, 5.2))
    valid_curve = curve_df.dropna(subset=["automated_accuracy"])
    l1 = ax1.plot(
        valid_curve["threshold"], valid_curve["automated_accuracy"] * 100.0,
        color="#1f78b4", marker="o", linewidth=2.2, label="Automated Accuracy (%)",
    )
    ax1.axhline(90.0, color="#e31a1c", linestyle="--", linewidth=1.4, label="90% Business Floor")
    ax1.axvline(chosen_th, color="#33a02c", linestyle=":", linewidth=1.8, label=f"Selected Threshold ({chosen_th:.2f})")
    ax1.set_xlabel("Confidence Threshold")
    ax1.set_ylabel("Automated Accuracy (%)", color="#1f78b4")
    ax1.set_ylim(60, 102)

    ax2 = ax1.twinx()
    l2 = ax2.plot(
        curve_df["threshold"], curve_df["automation_rate"] * 100.0,
        color="#ff7f00", marker="s", linewidth=2.0, linestyle="-.", label="Automation Rate (%)",
    )
    ax2.set_ylabel("Automation Rate (%)", color="#ff7f00")
    ax2.set_ylim(0, 105)

    labels = [
        "Automated Accuracy (%)",
        "Automation Rate (%)",
        "90% Business Floor",
        f"Selected Threshold ({chosen_th:.2f})",
    ]
    ax1.legend([l1[0], l2[0], ax1.lines[1], ax1.lines[2]], labels, loc="lower left", frameon=True)
    ax1.set_title("Automation Rate vs. Automated Accuracy by Confidence Threshold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "automation_vs_accuracy.png"), dpi=160)
    plt.close(fig)


def resolve_io_paths(argv):
    cli_args = [
        a for a in argv[1:]
        if not a.startswith("-") and not a.endswith(".json") and "kernel-" not in a and "runtime-" not in a
    ]
    if len(cli_args) >= 3:
        return cli_args[0], cli_args[1], cli_args[2]
    if len(cli_args) == 2:
        return cli_args[0], cli_args[1], "predictions.csv"
    if len(cli_args) == 1:
        return cli_args[0], "sample_new_tickets.csv", "predictions.csv"
    default_new = "sample_new_tickets.csv" if os.path.exists("sample_new_tickets.csv") else "nuevos.csv"
    return "tickets_train.csv", default_new, "predictions.csv"


def main():
    t_start = time.time()
    print_library_versions()

    train_path, new_path, pred_out_path = resolve_io_paths(sys.argv)
    print(f"Paths -> train: {train_path} | new: {new_path} | output: {pred_out_path}")

    df_train_raw = pd.read_csv(train_path, encoding="utf-8")
    df_new_raw = pd.read_csv(new_path, encoding="utf-8")

    feature_cols = ["text", "channel", "priority", "customer_tenure_months", "order_value"]
    target_col = "category"

    X = df_train_raw[feature_cols].copy()
    y = df_train_raw[target_col].astype(str).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Loaded {len(df_train_raw)} training tickets -> Train: {len(X_train)} | Held-out Test (20%): {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidate_models = {
        "LogisticRegression": Pipeline([
            ("prep", make_preprocessor(StandardScaler)),
            ("clf", LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "CalibratedLinearSVC": Pipeline([
            ("prep", make_preprocessor(StandardScaler)),
            ("clf", CalibratedClassifierCV(
                LinearSVC(C=0.4, class_weight="balanced", random_state=RANDOM_STATE),
                cv=3, method="sigmoid",
            )),
        ]),
        "CalibratedSGDLogLoss": Pipeline([
            ("prep", make_preprocessor(StandardScaler)),
            ("clf", CalibratedClassifierCV(
                SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
                cv=3, method="sigmoid",
            )),
        ]),
        "ComplementNB": Pipeline([
            ("prep", make_preprocessor(MinMaxScaler)),
            ("clf", ComplementNB(alpha=0.5)),
        ]),
        "RandomForest": Pipeline([
            ("prep", make_preprocessor(StandardScaler, max_word_features=4000, max_char_features=6000)),
            ("clf", RandomForestClassifier(
                n_estimators=120, max_depth=35, min_samples_leaf=2, class_weight="balanced_subsample",
                n_jobs=-1, random_state=RANDOM_STATE,
            )),
        ]),
    }

    print("\n--- 1. 5-FOLD STRATIFIED CV MODEL COMPARISON (MACRO-F1) ---")
    cv_records = []
    for name, pipe in candidate_models.items():
        t0 = time.time()
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        elapsed = time.time() - t0
        cv_records.append({
            "model": name,
            "cv_macro_f1": float(scores.mean()),
            "cv_std": float(scores.std()),
            "fit_seconds": round(elapsed, 2),
        })
        print(f"  {name:22s} | Macro-F1: {scores.mean():.4f} (+/- {scores.std():.4f}) | {elapsed:.1f}s")

    cv_df = pd.DataFrame(cv_records).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
    best_model_name = cv_df.loc[0, "model"]
    print(f"\nBest base model in CV: {best_model_name} (Macro-F1 = {cv_df.loc[0, 'cv_macro_f1']:.4f})")

    print("\n--- 2. HYPERPARAMETER TUNING WITHIN 5-FOLD CV ---")
    if best_model_name == "CalibratedLinearSVC":
        base_pipe = Pipeline([
            ("prep", make_preprocessor(StandardScaler)),
            ("clf", CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
                cv=3, method="sigmoid",
            )),
        ])
        param_dist = {
            "prep__word_tfidf__vec__ngram_range": [(1, 1), (1, 2)],
            "prep__word_tfidf__vec__max_features": [8000, 14000],
            "prep__char_tfidf__vec__max_features": [15000, 22000],
            "clf__estimator__C": [0.15, 0.25, 0.4, 0.65, 1.0],
        }
    elif best_model_name == "LogisticRegression":
        base_pipe = Pipeline([
            ("prep", make_preprocessor(StandardScaler)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        param_dist = {
            "prep__word_tfidf__vec__ngram_range": [(1, 1), (1, 2)],
            "prep__word_tfidf__vec__max_features": [8000, 14000],
            "prep__char_tfidf__vec__max_features": [15000, 22000],
            "clf__C": [0.5, 1.0, 1.5, 3.0],
        }
    else:
        base_pipe = candidate_models[best_model_name]
        param_dist = {}

    if param_dist:
        search = RandomizedSearchCV(
            base_pipe, param_distributions=param_dist, n_iter=6,
            scoring="f1_macro", cv=cv, n_jobs=-1, random_state=RANDOM_STATE,
        )
        search.fit(X_train, y_train)
        tuned_pipe = search.best_estimator_
        print(f"Best CV Macro-F1 after tuning: {search.best_score_:.4f}")
        print(f"Best Params: {search.best_params_}")
    else:
        tuned_pipe = base_pipe
        tuned_pipe.fit(X_train, y_train)

    print("\n--- 3. CONFIDENCE THRESHOLD CALIBRATION ON OUT-OF-FOLD VALIDATION ---")
    oof_probs = cross_val_predict(tuned_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)
    classes = tuned_pipe.classes_
    oof_pred_idx = np.argmax(oof_probs, axis=1)
    oof_preds = classes[oof_pred_idx]
    oof_conf = np.max(oof_probs, axis=1)
    oof_empty = X_train["text"].apply(is_empty_or_trivial).values

    oof_curve = compute_automation_curve(y_train.values, oof_preds, oof_conf, oof_empty)
    chosen_threshold, val_stats = select_optimal_threshold(oof_curve, target_accuracy=0.92)
    print(
        f"Selected Confidence Threshold (targeting >= 92% CV val accuracy): {chosen_threshold:.2f} | "
        f"Val Automation Rate: {val_stats['automation_rate']*100:.1f}% | "
        f"Val Automated Accuracy: {val_stats['automated_accuracy']*100:.2f}%"
    )

    print("\n--- 4. FINAL SINGLE EVALUATION ON HELD-OUT 20% TEST SET ---")
    tuned_pipe.fit(X_train, y_train)
    test_probs = tuned_pipe.predict_proba(X_test)
    test_pred_idx = np.argmax(test_probs, axis=1)
    test_preds = classes[test_pred_idx]
    test_conf = np.max(test_probs, axis=1)
    test_empty = X_test["text"].apply(is_empty_or_trivial).values

    test_macro_f1 = f1_score(y_test, test_preds, average="macro")
    test_overall_acc = accuracy_score(y_test, test_preds)
    test_auto_mask = (test_conf >= chosen_threshold) & (~test_empty)
    test_auto_count = int(test_auto_mask.sum())
    test_review_count = int((~test_auto_mask).sum())
    test_auto_rate = float(test_auto_mask.mean())
    test_auto_acc = float((y_test.values[test_auto_mask] == test_preds[test_auto_mask]).mean()) if test_auto_mask.any() else np.nan

    print(f"Held-Out Overall Macro-F1      : {test_macro_f1:.4f}")
    print(f"Held-Out Overall Accuracy      : {test_overall_acc*100:.2f}%")
    print(f"Held-Out Automation Rate       : {test_auto_rate*100:.2f}% ({test_auto_count}/{len(y_test)} automated, {test_review_count} for review)")
    print(f"Held-Out Automated Accuracy    : {test_auto_acc*100:.2f}%")
    print("\nPer-Class Classification Report (Held-Out 20%):")
    rep_dict = classification_report(y_test, test_preds, output_dict=True)
    print(classification_report(y_test, test_preds, digits=4))

    cm = confusion_matrix(y_test, test_preds, labels=classes)
    print("Confusion Matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=classes, columns=classes))

    err_df = X_test.copy()
    err_df["true_category"] = y_test.values
    err_df["pred_category"] = test_preds
    err_df["confidence"] = np.round(test_conf, 4)
    err_df["needs_review"] = (~test_auto_mask).astype(int)
    mistakes = err_df[err_df["true_category"] != err_df["pred_category"]].copy()
    auto_mistakes = mistakes[mistakes["needs_review"] == 0].copy()

    print("\n--- 5. ERROR ANALYSIS (HELD-OUT 20%) ---")
    pair_counts = (
        mistakes.groupby(["true_category", "pred_category"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    print("Top Confusion Pairs (all test errors):")
    print(pair_counts.head(8).to_string(index=False))

    print("\nSample Misclassified Tickets (Automated high-confidence errors):")
    for _, r in auto_mistakes.sort_values("confidence", ascending=False).head(6).iterrows():
        txt_preview = " ".join(str(r["text"]).split())[:110]
        print(f"  True={r['true_category']:15s} | Pred={r['pred_category']:15s} | Conf={r['confidence']:.3f} | Text='{txt_preview}'")

    class_f1_rows = []
    for cls_name in classes:
        class_f1_rows.append({
            "category": cls_name,
            "precision": rep_dict[cls_name]["precision"],
            "recall": rep_dict[cls_name]["recall"],
            "f1-score": rep_dict[cls_name]["f1-score"],
            "support": rep_dict[cls_name]["support"],
        })
    class_f1_df = pd.DataFrame(class_f1_rows)
    test_curve_df = compute_automation_curve(y_test.values, test_preds, test_conf, test_empty)
    generate_plots(cv_df, cm, classes, class_f1_df, test_curve_df, chosen_threshold, output_dir=".")
    print("\nSaved PNG charts: model_comparison.png, confusion_matrix.png, f1_by_class.png, automation_vs_accuracy.png")

    print("\n--- 6. FINAL TRAINING ON 100% DATA & INFERENCE ON NEW TICKETS ---")
    tuned_pipe.fit(X, y)
    X_new = df_new_raw[feature_cols].copy()
    new_probs = tuned_pipe.predict_proba(X_new)
    new_pred_idx = np.argmax(new_probs, axis=1)
    new_preds = tuned_pipe.classes_[new_pred_idx]
    new_conf = np.max(new_probs, axis=1)
    new_empty = X_new["text"].apply(is_empty_or_trivial).values

    final_conf = np.where(new_empty, np.minimum(new_conf, 0.30), new_conf)
    needs_review = ((final_conf < chosen_threshold) | new_empty).astype(int)

    out_df = pd.DataFrame({
        "ticket_id": df_new_raw["ticket_id"],
        "predicted_category": new_preds,
        "confidence": np.round(final_conf, 4),
        "needs_review": needs_review,
    })
    out_df.to_csv(pred_out_path, index=False, encoding="utf-8")
    print(f"Saved {len(out_df)} predictions to {pred_out_path} (Automated: {int((needs_review == 0).sum())}, Needs Review: {int((needs_review == 1).sum())})")
    print(f"Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()