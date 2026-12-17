import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RAW_DATA_PATH = Path("data/credit_card_clients_raw.csv")
CLEAN_DATA_PATH = Path("data/cleaned_bank_clients.csv")
REPORT_PATH = Path("outputs/cleaning_report.json")
CHART_DIR = Path("outputs/charts")
CHART_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8


def load_raw_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_and_engineer_banking_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    raw_rows, raw_cols = raw_df.shape
    df = raw_df.copy()

    df = df.rename(columns={
        "PAY_0": "PAY_1",
        "default payment next month": "Default",
    })

    missing_total = int(df.isna().sum().sum())
    feature_cols_no_id = [c for c in df.columns if c != "ID"]
    duplicate_profiles = int(df.duplicated(subset=feature_cols_no_id).sum())
    df = df.drop_duplicates(subset=feature_cols_no_id, keep="first").reset_index(drop=True)

    undoc_edu_count = int(df["EDUCATION"].isin([0, 5, 6]).sum())
    undoc_mar_count = int((df["MARRIAGE"] == 0).sum())
    negative_bill_rows = int((df[[f"BILL_AMT{i}" for i in range(1, 7)]] < 0).any(axis=1).sum())

    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    edu_labels = {1: "Magistratura/PhD", 2: "Bakalavr", 3: "Orta Məktəb", 4: "Digər"}
    mar_labels = {1: "Evli", 2: "Subay", 3: "Digər"}
    sex_labels = {1: "Kişi", 2: "Qadın"}
    df["Education_Label"] = df["EDUCATION"].map(edu_labels)
    df["Marriage_Label"] = df["MARRIAGE"].map(mar_labels)
    df["Sex_Label"] = df["SEX"].map(sex_labels)

    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    pay_stat_cols = [f"PAY_{i}" for i in range(1, 7)]

    df["Avg_Bill_6M"] = df[bill_cols].mean(axis=1).round(2)
    df["Total_Bill_6M"] = df[bill_cols].sum(axis=1).round(2)
    df["Total_Pay_6M"] = df[pay_amt_cols].sum(axis=1).round(2)
    df["Avg_Pay_6M"] = df[pay_amt_cols].mean(axis=1).round(2)

    df["Utilization_Ratio"] = (df["BILL_AMT1"] / df["LIMIT_BAL"]).round(4)
    df["Payment_to_Bill_Ratio"] = (df["Total_Pay_6M"] / (df["Total_Bill_6M"].clip(lower=0) + 100.0)).clip(0, 5.0).round(4)
    df["Max_Delay_Months"] = df[pay_stat_cols].clip(lower=0).max(axis=1)
    df["Delayed_Months_Count"] = (df[pay_stat_cols] > 0).sum(axis=1)
    df["Bill_Trend_6M"] = (df["BILL_AMT1"] - df["BILL_AMT6"]).round(2)

    df["Age_Group"] = pd.cut(
        df["AGE"],
        bins=[18, 29, 39, 49, 100],
        labels=["20–29", "30–39", "40–49", "50+"],
    )

    df["Limit_Tier"] = pd.qcut(
        df["LIMIT_BAL"],
        q=4,
        labels=["Aşağı Limit", "Orta-Aşağı", "Orta-Yüksək", "Yüksək (VIP)"],
    )

    report = {
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "final_rows": int(len(df)),
        "final_cols": int(df.shape[1]),
        "missing_values_total": missing_total,
        "duplicates_removed": duplicate_profiles,
        "undocumented_education_fixed": undoc_edu_count,
        "undocumented_marriage_fixed": undoc_mar_count,
        "negative_bill_clients": negative_bill_rows,
        "default_rate_pct": round(float(df["Default"].mean() * 100), 2),
        "median_limit_bal": float(df["LIMIT_BAL"].median()),
        "mean_limit_bal": round(float(df["LIMIT_BAL"].mean()), 2),
    }

    return df, report


def plot_cleaning_and_quality(raw_df: pd.DataFrame, clean_df: pd.DataFrame, report: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    categories = [
        "Sənədsiz Təhsil\nKodları (0, 5, 6)",
        "Sənədsiz Ailə\nKodu (0)",
        "Təkrarlanan\nMüştəri Profilləri",
        "Limitini (>100%)\nAşan Kartlar",
        "Artıq Ödənişli\n(Mənfi Borc) Kartlar",
    ]
    counts = [
        report["undocumented_education_fixed"],
        report["undocumented_marriage_fixed"],
        report["duplicates_removed"],
        int((clean_df["Utilization_Ratio"] > 1.0).sum()),
        report["negative_bill_clients"],
    ]
    colors = ["#2563EB", "#3B82F6", "#D97706", "#DC2626", "#0D9488"]

    bars = axes[0].barh(categories[::-1], counts[::-1], color=colors[::-1], height=0.58)
    axes[0].set_title("1. Xam Bank Datasında Aşkarlanan Keyfiyyət Halları", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_xlabel("Müştəri / Qeyd sayı", fontsize=10, color="#334155")
    axes[0].set_xlim(0, max(counts) * 1.22)
    axes[0].grid(axis="x", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for bar in bars:
        w = bar.get_width()
        axes[0].text(w + 40, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")

    util_clip = clean_df["Utilization_Ratio"].clip(-0.1, 1.3)
    no_def = util_clip[clean_df["Default"] == 0]
    yes_def = util_clip[clean_df["Default"] == 1]
    axes[1].hist(no_def, bins=35, density=True, alpha=0.55, color="#0D9488", label="Vaxtında Ödəyən (77.9%)")
    axes[1].hist(yes_def, bins=35, density=True, alpha=0.55, color="#DC2626", label="Kredit Defoltu (22.1%)")
    axes[1].axvline(1.0, color="#0F172A", linestyle="--", linewidth=1.2, label="100% Kredit Limiti Həddi")
    axes[1].set_title("2. Mühəndislik: Kredit Limiti İstifadə Nisbəti (Utilization)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_xlabel("Borc / Kredit Limiti Nisbəti", fontsize=10, color="#334155")
    axes[1].set_ylabel("Sıxlıq (Density)", fontsize=10, color="#334155")
    axes[1].grid(True, linestyle=":", alpha=0.5, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "01_cleaning_and_quality.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_banking_eda_overview(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    pay_groups = df.copy()
    pay_groups["PAY_1_Grouped"] = pay_groups["PAY_1"].apply(lambda x: "Tam Ödəniş (-1/-2)" if x < 0 else ("Dövri (0)" if x == 0 else ("1 Ay Gecikmə" if x == 1 else "2+ Ay Gecikmə")))
    order_p = ["Tam Ödəniş (-1/-2)", "Dövri (0)", "1 Ay Gecikmə", "2+ Ay Gecikmə"]
    rates_p = pay_groups.groupby("PAY_1_Grouped")["Default"].mean().reindex(order_p) * 100
    bar_cols = ["#0D9488", "#3B82F6", "#F59E0B", "#DC2626"]

    bars1 = axes[0].bar(order_p, rates_p.values, color=bar_cols, width=0.56)
    axes[0].set_title("1. Son Ayın Ödəniş İntizamına Görə Defolt Riski (%)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_ylabel("Defolt Ehtimalı (%)", fontsize=10, color="#334155")
    axes[0].set_ylim(0, 88)
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    tier_order = ["Aşağı Limit", "Orta-Aşağı", "Orta-Yüksək", "Yüksək (VIP)"]
    rates_t = df.groupby("Limit_Tier", observed=False)["Default"].mean().reindex(tier_order) * 100
    bars2 = axes[1].bar(tier_order, rates_t.values, color=["#1E3A8A", "#2563EB", "#0284C7", "#0D9488"], width=0.55)
    axes[1].set_title("2. Kredit Limiti Seqmentləri Üzrə Defolt Faizi (%)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_ylabel("Defolt Ehtimalı (%)", fontsize=10, color="#334155")
    axes[1].set_ylim(0, 42)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for bar in bars2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "02_banking_eda_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df, report = clean_and_engineer_banking_features(raw_df)

    plot_cleaning_and_quality(raw_df, clean_df, report)
    plot_banking_eda_overview(clean_df)

    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[01] Bank datası təmizləndi: {report['final_rows']} müştəri, {report['final_cols']} sütun (Defolt: {report['default_rate_pct']}%).")


if __name__ == "__main__":
    main()

