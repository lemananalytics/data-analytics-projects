import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA

CLEAN_DATA_PATH = Path("data/cleaned_bank_clients.csv")
ANOMALY_DATA_PATH = Path("data/bank_anomalies_detected.csv")
OUTPUT_JSON_PATH = Path("outputs/anomaly_summary.json")
CHART_DIR = Path("outputs/charts")
CHART_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"


def modified_z_score_flag(series: pd.Series, threshold: float = 3.5) -> pd.Series:
    med = series.median()
    mad = np.median(np.abs(series - med))
    if mad == 0:
        return pd.Series(0, index=series.index, dtype=int)
    mod_z = 0.6745 * (series - med) / mad
    return (np.abs(mod_z) > threshold).astype(int)


def iqr_outlier_flag(series: pd.Series, factor: float = 2.0) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    upper = q3 + factor * iqr
    lower = q1 - factor * iqr
    return ((series > upper) | (series < lower)).astype(int)


def detect_banking_anomalies(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    work = df.copy()

    work["Anom_ModZ_Bill"] = modified_z_score_flag(work["Avg_Bill_6M"], threshold=3.5)
    work["Anom_ModZ_Pay"] = modified_z_score_flag(work["Total_Pay_6M"], threshold=3.5)
    work["Anom_ModZ"] = ((work["Anom_ModZ_Bill"] == 1) | (work["Anom_ModZ_Pay"] == 1)).astype(int)

    work["Anom_IQR_Util"] = iqr_outlier_flag(work["Utilization_Ratio"], factor=1.8)
    work["Anom_IQR_Trend"] = iqr_outlier_flag(work["Bill_Trend_6M"], factor=2.5)
    work["Anom_IQR"] = ((work["Anom_IQR_Util"] == 1) | (work["Anom_IQR_Trend"] == 1)).astype(int)

    model_features = [
        "LIMIT_BAL", "AGE", "Avg_Bill_6M", "Total_Pay_6M",
        "Utilization_Ratio", "Payment_to_Bill_Ratio", "Max_Delay_Months",
        "Delayed_Months_Count", "Bill_Trend_6M", "BILL_AMT1", "PAY_AMT1", "PAY_1",
    ]
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(work[model_features])

    iso = IsolationForest(
        n_estimators=220,
        contamination=0.025,
        random_state=42,
    )
    work["Anom_IsoForest"] = (iso.fit_predict(X_scaled) == -1).astype(int)
    work["IsoForest_Score"] = (-iso.decision_function(X_scaled)).round(4)

    lof = LocalOutlierFactor(
        n_neighbors=35,
        contamination=0.025,
    )
    work["Anom_LOF"] = (lof.fit_predict(X_scaled) == -1).astype(int)

    work["Anom_Votes"] = (
        work["Anom_ModZ"]
        + work["Anom_IQR"]
        + work["Anom_IsoForest"]
        + work["Anom_LOF"]
    )
    work["Is_Consensus_Anomaly"] = (work["Anom_Votes"] >= 2).astype(int)

    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(X_scaled)
    work["PCA_1"] = pcs[:, 0].round(4)
    work["PCA_2"] = pcs[:, 1].round(4)

    cons_df = work[work["Is_Consensus_Anomaly"] == 1]
    norm_df = work[work["Is_Consensus_Anomaly"] == 0]
    top_anom = cons_df.sort_values("IsoForest_Score", ascending=False).head(10)

    summary = {
        "total_clients": int(len(work)),
        "counts": {
            "Modified_Z_Score": int(work["Anom_ModZ"].sum()),
            "IQR_Behavioral": int(work["Anom_IQR"].sum()),
            "Isolation_Forest": int(work["Anom_IsoForest"].sum()),
            "Local_Outlier_Factor": int(work["Anom_LOF"].sum()),
            "Consensus_2Plus": int(work["Is_Consensus_Anomaly"].sum()),
            "High_Confidence_3Plus": int((work["Anom_Votes"] >= 3).sum()),
        },
        "consensus_rate_pct": round(float(work["Is_Consensus_Anomaly"].mean() * 100), 2),
        "default_rate_in_anomalies_pct": round(float(cons_df["Default"].mean() * 100), 2),
        "default_rate_in_normal_pct": round(float(norm_df["Default"].mean() * 100), 2),
        "pca_explained_variance_pct": [round(float(v * 100), 2) for v in pca.explained_variance_ratio_],
        "top_accounts": [
            {
                "client_id": int(r["ID"]),
                "limit_bal": int(r["LIMIT_BAL"]),
                "avg_bill_6m": round(float(r["Avg_Bill_6M"]), 1),
                "total_pay_6m": round(float(r["Total_Pay_6M"]), 1),
                "utilization": round(float(r["Utilization_Ratio"]), 2),
                "max_delay": int(r["Max_Delay_Months"]),
                "default": int(r["Default"]),
                "votes": int(r["Anom_Votes"]),
                "score": round(float(r["IsoForest_Score"]), 3),
            }
            for _, r in top_anom.iterrows()
        ],
    }

    return work, summary


def plot_anomaly_profiles(df: pd.DataFrame, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    norm = df[df["Is_Consensus_Anomaly"] == 0].sample(n=min(4000, (df["Is_Consensus_Anomaly"] == 0).sum()), random_state=42)
    anom = df[df["Is_Consensus_Anomaly"] == 1]
    crit = df[df["Anom_Votes"] >= 3]

    axes[0].scatter(norm["LIMIT_BAL"] / 1000, norm["Avg_Bill_6M"] / 1000, color="#CBD5E1", s=10, alpha=0.45, label="Normal Müştərilər")
    axes[0].scatter(anom["LIMIT_BAL"] / 1000, anom["Avg_Bill_6M"] / 1000, color="#F59E0B", s=20, alpha=0.85, label="Konsensus Anomaliya (2+)")
    axes[0].scatter(crit["LIMIT_BAL"] / 1000, crit["Avg_Bill_6M"] / 1000, color="#DC2626", s=34, marker="^", label="Kritik Hesablar (3–4)")
    axes[0].set_title("1. Kredit Limiti vs 6 Aylıq Orta Borc (Anomaliya Profili)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_xlabel("Kredit Limiti (Min NT$)", fontsize=10, color="#334155")
    axes[0].set_ylabel("6 Aylıq Orta Borc (Min NT$)", fontsize=10, color="#334155")
    axes[0].grid(True, linestyle=":", alpha=0.5, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper left")

    methods = ["Modified\nZ-Score", "IQR\nStruktur", "Isolation\nForest", "LOF\n(Sıxlıq)", "Konsensus\n(2+ Metod)", "Kritik\n(3+ Metod)"]
    counts = [
        summary["counts"]["Modified_Z_Score"],
        summary["counts"]["IQR_Behavioral"],
        summary["counts"]["Isolation_Forest"],
        summary["counts"]["Local_Outlier_Factor"],
        summary["counts"]["Consensus_2Plus"],
        summary["counts"]["High_Confidence_3Plus"],
    ]
    bar_colors = ["#64748B", "#0284C7", "#2563EB", "#7C3AED", "#F59E0B", "#DC2626"]
    bars = axes[1].bar(methods, counts, color=bar_colors, width=0.56)
    axes[1].set_title("2. Metodlar Üzrə Aşkarlanan Anomal Hesab Sayı", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_ylabel("Müştəri sayı", fontsize=10, color="#334155")
    axes[1].set_ylim(0, max(counts) * 1.18)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 30, f"{int(h):,}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "03_anomaly_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_anomaly_pca(df: pd.DataFrame, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    norm = df[df["Is_Consensus_Anomaly"] == 0].sample(n=min(4500, (df["Is_Consensus_Anomaly"] == 0).sum()), random_state=42)
    anom = df[df["Is_Consensus_Anomaly"] == 1]
    var = summary["pca_explained_variance_pct"]

    axes[0].scatter(norm["PCA_1"], norm["PCA_2"], color="#CBD5E1", s=9, alpha=0.45, label="Normal Müştəri")
    axes[0].scatter(anom["PCA_1"], anom["PCA_2"], color="#DC2626", s=22, alpha=0.82, edgecolor="#FFFFFF", linewidth=0.3, label=f"Konsensus Anomaliyası ({len(anom)})")
    axes[0].set_title("1. 12-Ölçülü Bank Davranış Fəzasının PCA Proyeksiyası", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_xlabel(f"PCA Komponent 1 ({var[0]}% dispersiya)", fontsize=10, color="#334155")
    axes[0].set_ylabel(f"PCA Komponent 2 ({var[1]}% dispersiya)", fontsize=10, color="#334155")
    axes[0].grid(True, linestyle=":", alpha=0.5, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")

    labels = ["Normal Hesablar", "Anomal Hesablar\n(Konsensus 2+)"]
    def_rates = [summary["default_rate_in_normal_pct"], summary["default_rate_in_anomalies_pct"]]
    bars = axes[1].bar(labels, def_rates, color=["#0D9488", "#DC2626"], width=0.46)
    axes[1].set_title("2. Anomal Hesablarda Kredit Defolt Riski Müqayisəsi", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_ylabel("Defolt Faizi (%)", fontsize=10, color="#334155")
    axes[1].set_ylim(0, max(def_rates) * 1.28)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "04_anomaly_pca.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(CLEAN_DATA_PATH)
    anom_df, summary = detect_banking_anomalies(df)

    plot_anomaly_profiles(anom_df, summary)
    plot_anomaly_pca(anom_df, summary)

    anom_df.to_csv(ANOMALY_DATA_PATH, index=False)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[02] Bank anomaliyaları aşkarlandı: {summary['counts']['Consensus_2Plus']} hesab ({summary['consensus_rate_pct']}%).")


if __name__ == "__main__":
    main()

