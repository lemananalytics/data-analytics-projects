import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, accuracy_score, roc_curve, confusion_matrix
)
from sklearn.inspection import permutation_importance

ANOMALY_DATA_PATH = Path("data/bank_anomalies_detected.csv")
PRED_CSV_PATH = Path("data/credit_risk_predictions.csv")
OUTPUT_JSON_PATH = Path("outputs/forecast_results.json")
CHART_DIR = Path("outputs/charts")
CHART_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"


def select_banking_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], str]:
    feature_cols = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
        "Avg_Bill_6M", "Total_Pay_6M", "Utilization_Ratio", "Payment_to_Bill_Ratio",
        "Max_Delay_Months", "Delayed_Months_Count", "Bill_Trend_6M",
    ]
    target = "Default"
    return df, feature_cols, target


def evaluate_classifier(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def run_credit_forecasting(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    work, feature_cols, target = select_banking_features(df)
    X = work[feature_cols]
    y = work[target].values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, work.index, test_size=0.20, stratify=y, random_state=42,
    )

    models = {
        "Prior Baseline (Sadə)": DummyClassifier(strategy="prior"),
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42))]),
        "Random Forest": RandomForestClassifier(n_estimators=220, max_depth=12, min_samples_leaf=8, n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=240, learning_rate=0.05, max_depth=6, min_samples_leaf=25, random_state=42),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results_models = {}
    roc_curves = {}

    pred_df = pd.DataFrame({
        "ID": work.loc[idx_test, "ID"].values,
        "LIMIT_BAL": work.loc[idx_test, "LIMIT_BAL"].values,
        "Utilization_Ratio": work.loc[idx_test, "Utilization_Ratio"].values,
        "Max_Delay_Months": work.loc[idx_test, "Max_Delay_Months"].values,
        "Actual_Default": y_test,
    })

    best_model_name = None
    best_auc = -1.0
    best_fitted_model = None

    for name, model in models.items():
        cv_aucs = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=-1)
        model.fit(X_train, y_train)
        test_prob = model.predict_proba(X_test)[:, 1]

        metrics = evaluate_classifier(y_test, test_prob, threshold=0.5)
        results_models[name] = {
            **metrics,
            "CV_ROC_AUC_mean": round(float(np.mean(cv_aucs)), 4),
            "CV_ROC_AUC_std": round(float(np.std(cv_aucs)), 4),
        }

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        roc_curves[name] = {"fpr": fpr, "tpr": tpr, "auc": metrics["ROC_AUC"]}

        safe_col = name.split(" (")[0].replace(" ", "_") + "_Prob"
        pred_df[safe_col] = np.round(test_prob, 4)

        if metrics["ROC_AUC"] > best_auc:
            best_auc = metrics["ROC_AUC"]
            best_model_name = name
            best_fitted_model = model

    best_prob_col = best_model_name.split(" (")[0].replace(" ", "_") + "_Prob"
    pred_df["Risk_Category"] = pd.cut(
        pred_df[best_prob_col],
        bins=[-0.01, 0.20, 0.50, 1.01],
        labels=["Aşağı Risk (<20%)", "Orta Risk (20–50%)", "Yüksək Risk (>50%)"],
    )

    tier_stats = []
    for tier in ["Aşağı Risk (<20%)", "Orta Risk (20–50%)", "Yüksək Risk (>50%)"]:
        sub = pred_df[pred_df["Risk_Category"] == tier]
        tier_stats.append({
            "tier": tier,
            "client_count": int(len(sub)),
            "share_pct": round(float(len(sub) / len(pred_df) * 100), 1),
            "actual_default_rate_pct": round(float(sub["Actual_Default"].mean() * 100), 2) if len(sub) else 0.0,
        })

    cm = confusion_matrix(y_test, (pred_df[best_prob_col] >= 0.5).astype(int))
    perm = permutation_importance(best_fitted_model, X_test, y_test, n_repeats=8, scoring="roc_auc", random_state=42, n_jobs=-1)
    imp_df = pd.DataFrame({"feature": feature_cols, "importance": perm.importances_mean}).sort_values("importance", ascending=False)

    summary = {
        "target_variable": "Default (Növbəti Ay Kredit Defoltu)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_default_rate_pct": round(float(y_test.mean() * 100), 2),
        "best_model": best_model_name,
        "models": results_models,
        "risk_tiers": tier_stats,
        "confusion_matrix": {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])},
        "top_features": [
            {"feature": r["feature"], "importance": round(float(r["importance"]), 4)}
            for _, r in imp_df.head(10).iterrows()
        ],
    }

    return summary, pred_df, roc_curves


def plot_forecast_roc_models(summary: dict, roc_curves: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    palette = {
        "Prior Baseline (Sadə)": "#94A3B8",
        "Logistic Regression": "#3B82F6",
        "Random Forest": "#0D9488",
        "HistGradientBoosting": "#1E3A8A",
    }

    for name, rc in roc_curves.items():
        ls = "--" if "Baseline" in name else "-"
        axes[0].plot(rc["fpr"], rc["tpr"], color=palette[name], linewidth=2.1, linestyle=ls, label=f"{name} (AUC={rc['auc']:.3f})")
    axes[0].set_title("1. Kredit Defolt Modellərinin ROC Əyriləri", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_xlabel("Yalançı Müsbət Nisbəti (False Positive Rate)", fontsize=10, color="#334155")
    axes[0].set_ylabel("Həqiqi Müsbət Nisbəti (Recall / TPR)", fontsize=10, color="#334155")
    axes[0].grid(True, linestyle=":", alpha=0.5, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="lower right")

    m_names = ["Prior\nBaseline", "Logistic\nRegression", "Random\nForest", "HistGradient\nBoosting"]
    aucs = [summary["models"][k]["ROC_AUC"] for k in summary["models"].keys()]
    pr_aucs = [summary["models"][k]["PR_AUC"] for k in summary["models"].keys()]
    x_pos = np.arange(len(m_names))
    w = 0.34

    b1 = axes[1].bar(x_pos - w / 2, aucs, width=w, color="#2563EB", label="ROC-AUC")
    b2 = axes[1].bar(x_pos + w / 2, pr_aucs, width=w, color="#0D9488", label="PR-AUC")
    axes[1].set_title("2. Modellərin Test ROC-AUC və PR-AUC Müqayisəsi", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(m_names)
    axes[1].set_ylabel("Bal (0–1 arası, Yüksək daha yaxşı)", fontsize=10, color="#334155")
    axes[1].set_ylim(0, 0.96)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "07_forecast_roc_models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_forecast_diagnostics(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    feats = summary["top_features"][::-1]
    f_names = [f["feature"] for f in feats]
    f_vals = [f["importance"] for f in feats]
    axes[0].barh(f_names, f_vals, color="#0D9488", height=0.62)
    axes[0].set_title("1. Defolt Proqnozunda Ən Təsirli 10 Bank Faktoru", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_xlabel("ROC-AUC Əhəmiyyət Balı (Permutation Importance)", fontsize=9.5, color="#334155")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    tiers = summary["risk_tiers"]
    t_names = [f"{t['tier']}\n({t['client_count']:,} müştəri)" for t in tiers]
    t_rates = [t["actual_default_rate_pct"] for t in tiers]
    bars = axes[1].bar(t_names, t_rates, color=["#0D9488", "#F59E0B", "#DC2626"], width=0.52)
    axes[1].axhline(summary["test_default_rate_pct"], color="#334155", linestyle="--", linewidth=1.2, label=f"Portfel Ortalaması ({summary['test_default_rate_pct']}%)")
    axes[1].set_title("2. Model Risk Qrupları Üzrə Faktiki Defolt Nisbəti (%)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_ylabel("Faktiki Defolt Faizi (%)", fontsize=10, color="#334155")
    axes[1].set_ylim(0, max(t_rates) * 1.2)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper left")
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "08_forecast_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(ANOMALY_DATA_PATH)
    summary, pred_df, roc_curves = run_credit_forecasting(df)

    plot_forecast_roc_models(summary, roc_curves)
    plot_forecast_diagnostics(summary)

    pred_df.to_csv(PRED_CSV_PATH, index=False)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    best = summary["best_model"]
    m = summary["models"][best]
    print(f"[04] Bank defolt proqnozu tamamlandı: Ən yaxşı = {best} (ROC-AUC={m['ROC_AUC']}, F1={m['F1']}).")


if __name__ == "__main__":
    main()

