import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

ANOMALY_DATA_PATH = Path("data/bank_anomalies_detected.csv")
OUTPUT_JSON_PATH = Path("outputs/hypothesis_results.json")
CHART_DIR = Path("outputs/charts")
CHART_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"


def cohens_d(g1: np.ndarray, g2: np.ndarray) -> float:
    n1, n2 = len(g1), len(g2)
    v1, v2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return 0.0 if pooled == 0 else float((np.mean(g1) - np.mean(g2)) / pooled)


def rank_biserial_r(u_stat: float, n1: int, n2: int) -> float:
    return float(abs(1.0 - (2.0 * u_stat) / (n1 * n2)))


def cramers_v(ct: pd.DataFrame) -> float:
    chi2, _, _, _ = stats.chi2_contingency(ct)
    n = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    return 0.0 if (n == 0 or min_dim == 0) else float(np.sqrt(chi2 / (n * min_dim)))


def run_banking_hypotheses(df: pd.DataFrame) -> dict:
    normality = {}
    for col in ["LIMIT_BAL", "Avg_Bill_6M", "Total_Pay_6M", "Utilization_Ratio", "AGE"]:
        s = df[col].dropna()
        sample = s.sample(n=min(4500, len(s)), random_state=42)
        w_stat, w_p = stats.shapiro(sample)
        k2_stat, k2_p = stats.normaltest(s)
        normality[col] = {
            "shapiro_W": round(float(w_stat), 4),
            "shapiro_p": float(f"{w_p:.3e}"),
            "dagostino_K2": round(float(k2_stat), 2),
            "dagostino_p": float(f"{k2_p:.3e}"),
            "skewness": round(float(stats.skew(s)), 3),
            "is_normal": bool(k2_p > 0.05),
        }

    def_lim = df[df["Default"] == 1]["LIMIT_BAL"].values
    ok_lim = df[df["Default"] == 0]["LIMIT_BAL"].values
    _, lev_h1_p = stats.levene(def_lim, ok_lim)
    u_h1, p_h1 = stats.mannwhitneyu(def_lim, ok_lim, alternative="less")
    _, welch_h1_p = stats.ttest_ind(def_lim, ok_lim, equal_var=False)
    r_h1 = rank_biserial_r(u_h1, len(def_lim), len(ok_lim))
    d_h1 = abs(cohens_d(def_lim, ok_lim))

    def_util = df[df["Default"] == 1]["Utilization_Ratio"].values
    ok_util = df[df["Default"] == 0]["Utilization_Ratio"].values
    u_h2, p_h2 = stats.mannwhitneyu(def_util, ok_util, alternative="greater")
    _, welch_h2_p = stats.ttest_ind(def_util, ok_util, equal_var=False)
    r_h2 = rank_biserial_r(u_h2, len(def_util), len(ok_util))
    d_h2 = abs(cohens_d(def_util, ok_util))

    edu_order = ["Magistratura/PhD", "Bakalavr", "Orta Məktəb", "Digər"]
    edu_groups = [df[df["Education_Label"] == e]["LIMIT_BAL"].values for e in edu_order]
    kw_h3, p_h3 = stats.kruskal(*edu_groups)
    eps_h3 = float((kw_h3 - len(edu_order) + 1) / (len(df) - len(edu_order)))

    has_delay = (df["PAY_1"] > 0).astype(int)
    ct_h4 = pd.crosstab(has_delay, df["Default"])
    chi_h4, p_h4, dof_h4, _ = stats.chi2_contingency(ct_h4)
    v_h4 = cramers_v(ct_h4)

    rho_h5, p_h5 = stats.spearmanr(df["LIMIT_BAL"].values, df["Total_Pay_6M"].values)

    mar_sub = df[df["Marriage_Label"].isin(["Evli", "Subay"])]
    ct_h6 = pd.crosstab(mar_sub["Marriage_Label"], mar_sub["Default"])
    chi_h6, p_h6, dof_h6, _ = stats.chi2_contingency(ct_h6)
    v_h6 = cramers_v(ct_h6)

    raw_ps = [p_h1, p_h2, p_h3, p_h4, p_h5, p_h6]
    rejected, fdr_ps, _, _ = multipletests(raw_ps, alpha=0.05, method="fdr_bh")

    hypotheses = [
        {
            "id": "H1",
            "title": "Defolt Edənlərin Kredit Limiti Daha Aşağıdırmı?",
            "h0": "Defolt edən və vaxtında ödəyənlərin kredit limiti eynidir",
            "test_used": "Mann-Whitney U (bir tərəfli) + Welch t-test",
            "group1_label": "Defolt Edən",
            "group1_median": round(float(np.median(def_lim)), 0),
            "group2_label": "Vaxtında Ödəyən",
            "group2_median": round(float(np.median(ok_lim)), 0),
            "statistic": round(float(u_h1), 1),
            "p_value_raw": float(f"{p_h1:.3e}"),
            "p_value_fdr": float(f"{fdr_ps[0]:.3e}"),
            "effect_size": f"r={r_h1:.3f}, d={d_h1:.3f}",
            "levene_p": float(f"{lev_h1_p:.3e}"),
            "welch_p": float(f"{welch_h1_p:.3e}"),
            "reject_h0": bool(rejected[0]),
        },
        {
            "id": "H2",
            "title": "Defolt Edənlərdə Limit İstifadə Nisbəti Yüksəkdirmi?",
            "h0": "Defolt edən və etməyənlərdə Utilization_Ratio fərqlənmir",
            "test_used": "Mann-Whitney U (bir tərəfli) + Welch t-test",
            "group1_label": "Defolt Edən",
            "group1_median": round(float(np.median(def_util)), 3),
            "group2_label": "Vaxtında Ödəyən",
            "group2_median": round(float(np.median(ok_util)), 3),
            "statistic": round(float(u_h2), 1),
            "p_value_raw": float(f"{p_h2:.3e}"),
            "p_value_fdr": float(f"{fdr_ps[1]:.3e}"),
            "effect_size": f"r={r_h2:.3f}, d={d_h2:.3f}",
            "welch_p": float(f"{welch_h2_p:.3e}"),
            "reject_h0": bool(rejected[1]),
        },
        {
            "id": "H3",
            "title": "Təhsil Səviyyəsi Kredit Limitinə Təsir Edirmi?",
            "h0": "Bütün təhsil qruplarında kredit limiti medianı bərabərdir",
            "test_used": "Kruskal-Wallis H Testi",
            "group_medians": {e: int(df[df["Education_Label"] == e]["LIMIT_BAL"].median()) for e in edu_order},
            "statistic": round(float(kw_h3), 2),
            "p_value_raw": float(f"{p_h3:.3e}"),
            "p_value_fdr": float(f"{fdr_ps[2]:.3e}"),
            "effect_size": f"ε²={eps_h3:.4f}",
            "reject_h0": bool(rejected[2]),
        },
        {
            "id": "H4",
            "title": "Son Ay Gecikməsi ilə Defolt Arasında Asılılıq Varmı?",
            "h0": "Son ayın gecikməsi (PAY_1 > 0) ilə növbəti ay defoltu müstəqildir",
            "test_used": f"Pearson Ki-kvadrat (df={dof_h4})",
            "delay_default_rate_pct": round(float(df[has_delay == 1]["Default"].mean() * 100), 2),
            "ontime_default_rate_pct": round(float(df[has_delay == 0]["Default"].mean() * 100), 2),
            "statistic": round(float(chi_h4), 2),
            "p_value_raw": float(f"{p_h4:.3e}"),
            "p_value_fdr": float(f"{fdr_ps[3]:.3e}"),
            "effect_size": f"V={v_h4:.4f}",
            "reject_h0": bool(rejected[3]),
        },
        {
            "id": "H5",
            "title": "Kredit Limiti ilə 6 Aylıq Ödəniş Məbləği Əlaqəlidirmi?",
            "h0": "LIMIT_BAL və Total_Pay_6M arasında monoton əlaqə yoxdur (ρ=0)",
            "test_used": "Spearman Rank Korrelyasiyası",
            "statistic": round(float(rho_h5), 4),
            "p_value_raw": float(f"{p_h5:.3e}"),
            "p_value_fdr": float(f"{fdr_ps[4]:.3e}"),
            "effect_size": f"ρ={rho_h5:.4f}",
            "reject_h0": bool(rejected[4]),
        },
        {
            "id": "H6",
            "title": "Ailə Vəziyyəti (Evli vs Subay) Defolt Riskinə Təsir Edirmi?",
            "h0": "Evli və subay müştərilər arasında defolt nisbəti eynidir",
            "test_used": f"Pearson Ki-kvadrat (df={dof_h6})",
            "married_default_pct": round(float(mar_sub[mar_sub["Marriage_Label"] == "Evli"]["Default"].mean() * 100), 2),
            "single_default_pct": round(float(mar_sub[mar_sub["Marriage_Label"] == "Subay"]["Default"].mean() * 100), 2),
            "statistic": round(float(chi_h6), 2),
            "p_value_raw": float(f"{p_h6:.3e}"),
            "p_value_fdr": float(f"{fdr_ps[5]:.3e}"),
            "effect_size": f"V={v_h6:.4f}",
            "reject_h0": bool(rejected[5]),
        },
    ]

    corr_cols = [
        "LIMIT_BAL", "AGE", "PAY_1", "Max_Delay_Months", "Delayed_Months_Count",
        "Avg_Bill_6M", "Total_Pay_6M", "Utilization_Ratio", "Payment_to_Bill_Ratio", "Default",
    ]
    corr_matrix = df[corr_cols].corr(method="spearman").round(3)

    return {
        "normality_tests": normality,
        "hypotheses": hypotheses,
        "spearman_correlation": corr_matrix.to_dict(),
    }


def plot_hypothesis_tests(df: pd.DataFrame, results: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    h1 = results["hypotheses"][0]
    plot_df = df.copy()
    plot_df["Status"] = plot_df["Default"].map({0: "Vaxtında Ödəyən", 1: "Defolt Edən"})
    plot_df["Limit_k"] = plot_df["LIMIT_BAL"] / 1000.0
    sns.boxplot(
        data=plot_df, x="Status", y="Limit_k", hue="Status",
        palette={"Vaxtında Ödəyən": "#0D9488", "Defolt Edən": "#DC2626"}, legend=False, width=0.5, fliersize=1.5, ax=axes[0],
    )
    axes[0].set_title(f"H1: Kredit Limiti (Defolt vs Normal)\np={h1['p_value_fdr']:.2e} | {h1['effect_size']}", fontsize=10.5, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Kredit Limiti (Min NT$)", fontsize=9.5, color="#334155")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    h2 = results["hypotheses"][1]
    plot_df["Util_Clip"] = plot_df["Utilization_Ratio"].clip(-0.05, 1.25)
    sns.violinplot(
        data=plot_df, x="Status", y="Util_Clip", hue="Status",
        palette={"Vaxtında Ödəyən": "#0D9488", "Defolt Edən": "#DC2626"}, legend=False, inner="quartile", ax=axes[1],
    )
    axes[1].set_title(f"H2: Limit İstifadə Nisbəti (Utilization)\np={h2['p_value_fdr']:.2e} | {h2['effect_size']}", fontsize=10.5, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Borc / Kredit Limiti", fontsize=9.5, color="#334155")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    h4 = results["hypotheses"][3]
    ct_pct = pd.crosstab(df["PAY_1"] > 0, df["Default"], normalize="index") * 100
    ct_pct.index = ["Gecikmə Yoxdur\n(PAY_1 ≤ 0)", "Gecikmə Var\n(PAY_1 > 0)"]
    ct_pct.columns = ["Vaxtında Ödəyən", "Kredit Defoltu"]
    ct_pct.plot(kind="bar", stacked=True, color=["#0D9488", "#DC2626"], ax=axes[2], width=0.52)
    axes[2].set_title(f"H4: Gecikmə Statusu & Defolt Asılılığı\nχ²={h4['statistic']} | p={h4['p_value_fdr']:.2e} | {h4['effect_size']}", fontsize=10.5, fontweight="bold", color="#0F172A")
    axes[2].set_ylabel("Müştərilərin Payı (%)", fontsize=9.5, color="#334155")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    axes[2].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "05_hypothesis_tests.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_matrix(results: dict) -> None:
    corr_df = pd.DataFrame(results["spearman_correlation"])
    fig, ax = plt.subplots(figsize=(9.8, 7.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, linewidths=0.6, linecolor="#FFFFFF", cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Bank Kredit Riski və Ödəniş Davranışı Üzrə Spearman Korrelyasiya Matrisi", fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "06_correlation_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(ANOMALY_DATA_PATH)
    results = run_banking_hypotheses(df)

    plot_hypothesis_tests(df, results)
    plot_correlation_matrix(results)

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    rej = sum(1 for h in results["hypotheses"] if h["reject_h0"])
    print(f"[03] Bank hipotez testləri tamamlandı: {rej}/{len(results['hypotheses'])} H0 rədd edildi.")


if __name__ == "__main__":
    main()

