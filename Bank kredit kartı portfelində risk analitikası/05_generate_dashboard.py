import json
from pathlib import Path
import pandas as pd

ANOMALY_DATA_PATH = Path("data/bank_anomalies_detected.csv")
PRED_CSV_PATH = Path("data/credit_risk_predictions.csv")
CLEAN_JSON_PATH = Path("outputs/cleaning_report.json")
ANOM_JSON_PATH = Path("outputs/anomaly_summary.json")
HYP_JSON_PATH = Path("outputs/hypothesis_results.json")
FC_JSON_PATH = Path("outputs/forecast_results.json")
DASHBOARD_OUT_PATH = Path("dashboard.html")


def load_json_file(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_banking_payload() -> dict:
    df = pd.read_csv(ANOMALY_DATA_PATH)
    pred_df = pd.read_csv(PRED_CSV_PATH)

    compact_cols = [
        "ID", "LIMIT_BAL", "AGE", "PAY_1", "Avg_Bill_6M", "Total_Pay_6M",
        "Utilization_Ratio", "Max_Delay_Months", "Default",
        "Education_Label", "Limit_Tier", "Age_Group", "Sex_Label",
        "Anom_Votes", "Is_Consensus_Anomaly", "IsoForest_Score", "PCA_1", "PCA_2",
    ]
    sub_df = df[compact_cols].copy()
    for c in ["Avg_Bill_6M", "Total_Pay_6M", "Utilization_Ratio", "IsoForest_Score", "PCA_1", "PCA_2"]:
        sub_df[c] = sub_df[c].round(2)
    client_rows = sub_df.values.tolist()

    pred_sample = pred_df.sort_values("HistGradientBoosting_Prob", ascending=False).head(300).copy()
    pred_sample = pd.concat([pred_sample, pred_df.sample(n=300, random_state=42)]).drop_duplicates(subset=["ID"])
    pred_records = []
    for _, r in pred_sample.iterrows():
        pred_records.append({
            "id": int(r["ID"]),
            "limit": int(r["LIMIT_BAL"]),
            "util": round(float(r["Utilization_Ratio"]), 2),
            "delay": int(r["Max_Delay_Months"]),
            "actual": int(r["Actual_Default"]),
            "prior": round(float(r["Prior_Baseline_Prob"]), 3),
            "logreg": round(float(r["Logistic_Regression_Prob"]), 3),
            "rf": round(float(r["Random_Forest_Prob"]), 3),
            "hgb": round(float(r["HistGradientBoosting_Prob"]), 3),
            "tier": str(r["Risk_Category"]),
        })

    return {
        "cleaning": load_json_file(CLEAN_JSON_PATH),
        "anomaly": load_json_file(ANOM_JSON_PATH),
        "hypothesis": load_json_file(HYP_JSON_PATH),
        "forecast": load_json_file(FC_JSON_PATH),
        "client_cols": compact_cols,
        "clients": client_rows,
        "pred_sample": pred_records,
    }


def build_dashboard_html(payload: dict) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    html = """<!DOCTYPE html>
<html lang="az">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bank Kredit Riski və Defolt Analitikası — İnteraktiv Magistr Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Outfit:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-muted: #f1f5f9;
      --border: #e2e8f0;
      --text: #0f172a;
      --text-muted: #475569;
      --text-subtle: #64748b;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --teal: #0d9488;
      --amber: #d97706;
      --crimson: #dc2626;
      --grid: #e2e8f0;
    }
    html.dark {
      --bg: #0b1120;
      --surface: #111827;
      --surface-muted: #1e293b;
      --border: #1f2937;
      --text: #f8fafc;
      --text-muted: #cbd5e1;
      --text-subtle: #94a3b8;
      --accent: #3b82f6;
      --accent-soft: #172554;
      --teal: #14b8a6;
      --amber: #f59e0b;
      --crimson: #ef4444;
      --grid: #1e293b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      font-size: 14px;
      transition: background 0.2s ease, color 0.2s ease;
    }
    .mono, .num { font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }
    h1, h2, h3 { font-family: 'Outfit', sans-serif; letter-spacing: -0.02em; }
    .app-shell { display: grid; grid-template-columns: 256px 1fr; min-height: 100vh; }
    .sidebar {
      background: var(--surface);
      border-right: 1px solid var(--border);
      padding: 24px 16px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      position: sticky;
      top: 0;
      height: 100vh;
    }
    .brand { padding: 0 8px 20px; border-bottom: 1px solid var(--border); margin-bottom: 18px; }
    .brand-title { font-size: 17px; font-weight: 700; color: var(--text); white-space: nowrap; }
    .brand-sub { font-size: 12px; color: var(--text-subtle); margin-top: 4px; }
    .nav-list { display: flex; flex-direction: column; gap: 6px; }
    .nav-btn {
      display: flex; align-items: center; justify-content: space-between;
      width: 100%; text-align: left; padding: 10px 12px; border-radius: 8px;
      border: 1px solid transparent; background: transparent; color: var(--text-muted);
      font-size: 13.5px; font-weight: 600; cursor: pointer; white-space: nowrap;
      transition: all 0.15s ease;
    }
    .nav-btn:hover { background: var(--surface-muted); color: var(--text); }
    .nav-btn.active { background: var(--accent-soft); color: var(--accent); border-color: rgba(37, 99, 235, 0.25); }
    .sidebar-foot { border-top: 1px solid var(--border); padding-top: 16px; font-size: 12px; color: var(--text-subtle); }
    .sidebar-foot p + p { margin-top: 4px; }

    .main-area { display: flex; flex-direction: column; min-width: 0; }
    .topbar {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 28px;
      display: flex; align-items: center; justify-content: space-between; gap: 16px;
      position: sticky; top: 0; z-index: 20;
    }
    .breadcrumb { font-size: 13px; color: var(--text-subtle); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .breadcrumb strong { color: var(--text); font-weight: 600; }
    .topbar-actions { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
    .btn {
      padding: 8px 14px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--surface); color: var(--text); font-size: 12.5px; font-weight: 600;
      cursor: pointer; white-space: nowrap; transition: all 0.15s ease;
    }
    .btn:hover { background: var(--surface-muted); }
    .btn-primary { background: var(--accent); color: #ffffff; border-color: var(--accent); }
    .btn-primary:hover { opacity: 0.92; background: var(--accent); }

    .content { padding: 24px 28px 48px; max-width: 1360px; width: 100%; margin: 0 auto; }
    .filter-bar {
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      padding: 14px 18px; margin-bottom: 22px;
      display: flex; flex-wrap: wrap; align-items: center; gap: 16px;
    }
    .filter-group { display: flex; align-items: center; gap: 8px; }
    .filter-group label { font-size: 12px; font-weight: 600; color: var(--text-subtle); white-space: nowrap; }
    select, input[type="search"], input[type="range"] {
      background: var(--surface-muted); color: var(--text); border: 1px solid var(--border);
      border-radius: 7px; padding: 6px 10px; font-size: 12.5px; font-family: inherit;
    }
    .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 22px; }
    .kpi-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      padding: 18px 20px;
    }
    .kpi-label { font-size: 12.5px; color: var(--text-subtle); font-weight: 500; }
    .kpi-value { font-size: 26px; font-weight: 700; margin-top: 6px; color: var(--text); }
    .kpi-meta { font-size: 12px; color: var(--text-muted); margin-top: 6px; }

    .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-bottom: 20px; }
    .panel {
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      padding: 20px; margin-bottom: 20px; min-width: 0;
    }
    .panel-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
    .panel-title { font-size: 16px; font-weight: 700; color: var(--text); }
    .panel-sub { font-size: 12.5px; color: var(--text-subtle); margin-top: 2px; }

    .chart-box { position: relative; width: 100%; overflow: hidden; }
    .chart-box svg { width: 100%; height: auto; display: block; }
    .tooltip {
      position: fixed; pointer-events: none; z-index: 50;
      background: #0f172a; color: #f8fafc; padding: 8px 11px; border-radius: 7px;
      font-size: 12px; box-shadow: 0 8px 20px rgba(0,0,0,0.22); display: none;
      max-width: 260px; line-height: 1.45;
    }

    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
    th { font-weight: 600; color: var(--text-subtle); background: var(--surface-muted); white-space: nowrap; }
    td.num, th.num { text-align: right; }
    tr:hover td { background: var(--surface-muted); }

    .tab-view { display: none; }
    .tab-view.active { display: block; }

    .seg-bar { display: inline-flex; background: var(--surface-muted); padding: 3px; border-radius: 8px; gap: 3px; }
    .seg-btn {
      padding: 6px 12px; border-radius: 6px; border: none; background: transparent;
      color: var(--text-muted); font-size: 12px; font-weight: 600; cursor: pointer; white-space: nowrap;
    }
    .seg-btn.active { background: var(--surface); color: var(--text); box-shadow: 0 1px 2px rgba(0,0,0,0.08); }

    .state-tag { font-weight: 600; font-size: 12px; }
    .state-ok { color: var(--teal); }
    .state-warn { color: var(--amber); }
    .state-crit { color: var(--crimson); }

    @media (max-width: 1080px) {
      .app-shell { grid-template-columns: 1fr; }
      .sidebar { position: static; height: auto; border-right: none; border-bottom: 1px solid var(--border); }
      .kpi-grid, .grid-2 { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<div class="tooltip" id="tooltip"></div>
<div class="app-shell">
  <aside class="sidebar">
    <div>
      <div class="brand">
        <div class="brand-title">FinRisk Bank Analytics</div>
        <div class="brand-sub">Kredit Portfeli · 29,965 Müştəri</div>
      </div>
      <nav class="nav-list">
        <button class="nav-btn active" data-tab="overview">01. Portfel İcmalı &amp; EDA</button>
        <button class="nav-btn" data-tab="cleaning">02. Data Təmizləmə</button>
        <button class="nav-btn" data-tab="anomaly">03. Anomal Hesablar</button>
        <button class="nav-btn" data-tab="hypothesis">04. Hipotez Testləri</button>
        <button class="nav-btn" data-tab="forecast">05. Defolt Proqnozu</button>
      </nav>
    </div>
    <div class="sidebar-foot">
      <p><strong>Mənbə:</strong> UCI Bank Credit (#350)</p>
      <p><strong>Həcm:</strong> 29,965 unikal bank müştərisi</p>
      <p><strong>Hədəf:</strong> Növbəti Ay Kredit Defoltu</p>
    </div>
  </aside>

  <div class="main-area">
    <header class="topbar">
      <div class="breadcrumb">Bank Kredit Analitikası / <strong id="crumb-title">01. Portfel İcmalı &amp; EDA</strong></div>
      <div class="topbar-actions">
        <button class="btn" id="btn-export-csv">Filtrli Müştəriləri Endir (CSV)</button>
        <button class="btn btn-primary" id="btn-theme">Tünd Rejim</button>
      </div>
    </header>

    <main class="content">
      <div class="filter-bar">
        <div class="filter-group">
          <label for="f-tier">Kredit Limiti</label>
          <select id="f-tier">
            <option value="ALL">Bütün Seqmentlər</option>
            <option value="Aşağı Limit">Aşağı Limit</option>
            <option value="Orta-Aşağı">Orta-Aşağı</option>
            <option value="Orta-Yüksək">Orta-Yüksək</option>
            <option value="Yüksək (VIP)">Yüksək (VIP)</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="f-edu">Təhsil</label>
          <select id="f-edu">
            <option value="ALL">Bütün Təhsil Qrupları</option>
            <option value="Magistratura/PhD">Magistratura/PhD</option>
            <option value="Bakalavr">Bakalavr</option>
            <option value="Orta Məktəb">Orta Məktəb</option>
            <option value="Digər">Digər</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="f-age">Yaş Qrupu</label>
          <select id="f-age">
            <option value="ALL">Bütün Yaşlar</option>
            <option value="20–29">20–29 yaş</option>
            <option value="30–39">30–39 yaş</option>
            <option value="40–49">40–49 yaş</option>
            <option value="50+">50+ yaş</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="f-sex">Cins</label>
          <select id="f-sex">
            <option value="ALL">Hamısı</option>
            <option value="Qadın">Qadın</option>
            <option value="Kişi">Kişi</option>
          </select>
        </div>
        <button class="btn" id="btn-reset-filters">Filtrləri Sıfırla</button>
      </div>

      <section class="kpi-grid" id="kpi-grid"></section>

      <!-- TAB 1: OVERVIEW -->
      <section class="tab-view active" id="tab-overview">
        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Son Ayın Ödəniş İntizamına Görə Defolt Riski (%)</h2>
                <p class="panel-sub">2+ ay gecikməsi olan müştərilərdə defolt ehtimalı kəskin sıçrayır</p>
              </div>
            </div>
            <div class="chart-box" id="chart-delay-default"></div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Kredit Limiti Seqmentləri Üzrə Defolt Faizi (%)</h2>
                <p class="panel-sub">Seçilmiş filtrlərə görə canlı hesablanan kredit portfeli riski</p>
              </div>
            </div>
            <div class="chart-box" id="chart-tier-default"></div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Yaş və Təhsil Kəsişməsində Orta Kredit Limiti və Defolt Nisbəti</h2>
              <p class="panel-sub">Seçilmiş müştəri seqmentinin əsas bank göstəriciləri üzrə cədvəl icmalı</p>
            </div>
          </div>
          <table>
            <thead>
              <tr>
                <th>Yaş Qrupu</th>
                <th class="num">Müştəri Sayı</th>
                <th class="num">Orta Kredit Limiti</th>
                <th class="num">Orta Limit İstifadəsi</th>
                <th class="num">6 Aylıq Orta Borc</th>
                <th class="num">Defolt Faizi (%)</th>
              </tr>
            </thead>
            <tbody id="table-age-summary"></tbody>
          </table>
        </div>
      </section>

      <!-- TAB 2: CLEANING -->
      <section class="tab-view" id="tab-cleaning">
        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Xam Bank Datasında Təmizlənmiş Keyfiyyət Halları</h2>
                <p class="panel-sub">01_data_cleaning.py tərəfindən aşkarlanıb düzəldilən uyğunsuzluqlar</p>
              </div>
            </div>
            <div class="chart-box" id="chart-cleaning-bars"></div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Təmizləmə və Bank Xüsusiyyət Mühəndisliyi Auditi</h2>
                <p class="panel-sub">30,000 xam qeyddən 29,965 təmiz və 39 sütunlu bank portfelinə keçid</p>
              </div>
            </div>
            <table>
              <thead><tr><th>Mərhələ / Parametr</th><th class="num">Dəyər</th><th>Bank İsahı</th></tr></thead>
              <tbody id="table-cleaning-audit"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- TAB 3: ANOMALY -->
      <section class="tab-view" id="tab-anomaly">
        <div class="filter-bar">
          <div class="filter-group">
            <label>Minimum Metod Təsdiqi:</label>
            <div class="seg-bar" id="anom-vote-seg">
              <button class="seg-btn" data-votes="1">1+ Metod</button>
              <button class="seg-btn active" data-votes="2">2+ Konsensus</button>
              <button class="seg-btn" data-votes="3">3+ Kritik</button>
              <button class="seg-btn" data-votes="4">4 Tam Yekdil</button>
            </div>
          </div>
          <div class="filter-group">
            <label for="anom-search">Müştəri ID Axtarışı</label>
            <input type="search" id="anom-search" placeholder="Məs: 28625" />
          </div>
        </div>

        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">12-Ölçülü Bank Davranışının 2D PCA Proyeksiyası</h2>
                <p class="panel-sub">PC1 (55.2%) + PC2 (14.2%) — qırmızı nöqtələr kənar borc/ödənişli hesablardır</p>
              </div>
            </div>
            <div class="chart-box" id="chart-pca"></div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Anomaliya Metodlarının Müqayisəsi</h2>
                <p class="panel-sub">Modified Z-Score, IQR Struktur, Isolation Forest və LOF</p>
              </div>
            </div>
            <div class="chart-box" id="chart-anom-methods"></div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Aşkarlanmış Anomal Bank Hesabları</h2>
              <p class="panel-sub" id="anom-table-sub">Seçilmiş səs həddinə görə ən yüksək anomaliya ballı hesablar</p>
            </div>
          </div>
          <table>
            <thead>
              <tr>
                <th>Müştəri ID</th>
                <th class="num">Kredit Limiti</th>
                <th class="num">6 Ay Orta Borc</th>
                <th class="num">Limit İstifadəsi</th>
                <th class="num">Maks Gecikmə</th>
                <th class="num">Metod Səsi</th>
                <th class="num">IsoForest Balı</th>
                <th>Faktiki Status</th>
              </tr>
            </thead>
            <tbody id="table-anomalies"></tbody>
          </table>
        </div>
      </section>

      <!-- TAB 4: HYPOTHESIS -->
      <section class="tab-view" id="tab-hypothesis">
        <div class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Bank Hipotez Testləri (Benjamini-Hochberg FDR α=0.05)</h2>
              <p class="panel-sub">Bütün dəyişənlər sağa asimmetrik olduğundan (Shapiro-Wilk p &lt; 10⁻³⁶) robust qeyri-parametrik testlər tətbiq edilib</p>
            </div>
          </div>
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Hipotez və Test Metodu</th>
                <th>Müqayisə Nəticəsi</th>
                <th class="num">Statistika</th>
                <th class="num">p-dəyər (FDR)</th>
                <th>Effekt Ölçüsü</th>
                <th>Qərar</th>
              </tr>
            </thead>
            <tbody id="table-hypotheses"></tbody>
          </table>
        </div>

        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">İnteraktiv Spearman Korrelyasiya İstilik Xəritəsi</h2>
                <p class="panel-sub">Hüceyrələrin üzərinə gələrək bank göstəriciləri arasındakı əlaqəni oxuyun</p>
              </div>
            </div>
            <div class="chart-box" id="chart-heatmap"></div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Normal Paylanma Auditi (Normality Check)</h2>
                <p class="panel-sub">Niyə klassik t-test əvəzinə Mann-Whitney U və Kruskal-Wallis seçildi?</p>
              </div>
            </div>
            <table>
              <thead>
                <tr>
                  <th>Bank Dəyişəni</th>
                  <th class="num">Shapiro W</th>
                  <th class="num">D'Agostino K²</th>
                  <th class="num">Asimmetriya</th>
                  <th>Qərar</th>
                </tr>
              </thead>
              <tbody id="table-normality"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- TAB 5: FORECASTING -->
      <section class="tab-view" id="tab-forecast">
        <div class="filter-bar">
          <div class="filter-group">
            <label>Aktiv Proqnoz Modeli:</label>
            <div class="seg-bar" id="fc-model-seg">
              <button class="seg-btn" data-model="prior">Prior Baseline</button>
              <button class="seg-btn" data-model="logreg">Logistic Regression</button>
              <button class="seg-btn" data-model="rf">Random Forest</button>
              <button class="seg-btn active" data-model="hgb">HistGradientBoosting</button>
            </div>
          </div>
          <div class="filter-group">
            <label for="fc-thresh">Risk Qərar Həddi: <span class="mono" id="fc-thresh-val">0.50</span></label>
            <input type="range" id="fc-thresh" min="0.20" max="0.80" step="0.05" value="0.50" />
          </div>
        </div>

        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Model Risk Pillələri Üzrə Faktiki Defolt Nisbəti (%)</h2>
                <p class="panel-sub" id="fc-sub">HistGradientBoosting: Yüksək Risk qrupunda defolt nisbəti 67.1%-dir</p>
              </div>
            </div>
            <div class="chart-box" id="chart-risk-tiers"></div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Ən Təsirli 10 Bank Risk Faktoru</h2>
                <p class="panel-sub">ROC-AUC əhəmiyyət balına görə (Permutation Importance)</p>
              </div>
            </div>
            <div class="chart-box" id="chart-feat-imp"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">4 Modelin Müqayisəli Performans Cədvəli</h2>
                <p class="panel-sub">5-qatlı StratifiedKFold CV və 20% Test dəsti (5,993 müştəri)</p>
              </div>
            </div>
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th class="num">ROC-AUC</th>
                  <th class="num">PR-AUC</th>
                  <th class="num">F1</th>
                  <th class="num">Dəqiqlik</th>
                  <th class="num">CV ROC-AUC</th>
                </tr>
              </thead>
              <tbody id="table-models"></tbody>
            </table>
          </div>

          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">Test Müştəriləri Üzrə Fərdi Defolt Risk Skorları</h2>
                <p class="panel-sub">Seçilmiş qərar həddinə görə bank xəbərdarlıq siyahısı (ilk 15)</p>
              </div>
            </div>
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th class="num">Limit</th>
                  <th class="num">Gecikmə</th>
                  <th class="num">Risk Ehtimalı</th>
                  <th>Qərar</th>
                  <th>Faktiki</th>
                </tr>
              </thead>
              <tbody id="table-pred-clients"></tbody>
            </table>
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const IDX = {};
DATA.client_cols.forEach((c, i) => { IDX[c] = i; });

const state = {
  tab: 'overview',
  tier: 'ALL',
  edu: 'ALL',
  age: 'ALL',
  sex: 'ALL',
  anomVotes: 2,
  anomSearch: '',
  fcModel: 'hgb',
  fcThresh: 0.50
};

const tooltip = document.getElementById('tooltip');
function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = 'block';
  tooltip.style.left = Math.min(window.innerWidth - 275, evt.clientX + 14) + 'px';
  tooltip.style.top = Math.min(window.innerHeight - 110, evt.clientY + 14) + 'px';
}
function hideTip() { tooltip.style.display = 'none'; }

function getFilteredClients() {
  const iT = IDX['Limit_Tier'], iE = IDX['Education_Label'], iA = IDX['Age_Group'], iS = IDX['Sex_Label'];
  return DATA.clients.filter(r => {
    if (state.tier !== 'ALL' && r[iT] !== state.tier) return false;
    if (state.edu !== 'ALL' && r[iE] !== state.edu) return false;
    if (state.age !== 'ALL' && r[iA] !== state.age) return false;
    if (state.sex !== 'ALL' && r[iS] !== state.sex) return false;
    return true;
  });
}

function renderKPIs(rows) {
  const n = rows.length || 1;
  const iDef = IDX['Default'], iLim = IDX['LIMIT_BAL'], iUtil = IDX['Utilization_Ratio'], iAnom = IDX['Is_Consensus_Anomaly'];
  const defRate = (rows.reduce((a, r) => a + r[iDef], 0) / n * 100).toFixed(2);
  const avgLim = Math.round(rows.reduce((a, r) => a + r[iLim], 0) / n);
  const avgUtil = (rows.reduce((a, r) => a + r[iUtil], 0) / n * 100).toFixed(1);
  const anomCnt = rows.reduce((a, r) => a + r[iAnom], 0);
  const best = DATA.forecast.models[DATA.forecast.best_model];

  document.getElementById('kpi-grid').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Filtrli Bank Müştəriləri</div>
      <div class="kpi-value num">${rows.length.toLocaleString('az')}</div>
      <div class="kpi-meta">Portfel: 29,965 unikal müştəri · Defolt: ${defRate}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Orta Kredit Limiti</div>
      <div class="kpi-value num">${avgLim.toLocaleString('az')} <span style="font-size:13px;font-weight:500;color:var(--text-subtle)">NT$</span></div>
      <div class="kpi-meta">Orta limit istifadəsi: ${avgUtil}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Anomal Hesablar (2+ Metod)</div>
      <div class="kpi-value num">${anomCnt.toLocaleString('az')} <span style="font-size:13px;font-weight:500;color:var(--amber)">(${(anomCnt/n*100).toFixed(2)}%)</span></div>
      <div class="kpi-meta">Kritik (3–4 səs): ${DATA.anomaly.counts.High_Confidence_3Plus} hesab</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Ən Yaxşı Defolt Modeli (${DATA.forecast.best_model})</div>
      <div class="kpi-value num">AUC ${best.ROC_AUC.toFixed(3)}</div>
      <div class="kpi-meta">Dəqiqlik: ${(best.Accuracy * 100).toFixed(1)}% · Yüksək Risk: 67.1%</div>
    </div>
  `;
}

function renderOverview(rows) {
  const iPay = IDX['PAY_1'], iDef = IDX['Default'], iTier = IDX['Limit_Tier'], iLim = IDX['LIMIT_BAL'], iUtil = IDX['Utilization_Ratio'], iBill = IDX['Avg_Bill_6M'], iAge = IDX['Age_Group'];

  const delayGroups = [
    { label: 'Tam Ödəniş (-1/-2)', fn: p => p < 0, col: 'var(--teal)' },
    { label: 'Dövri Kredit (0)', fn: p => p === 0, col: 'var(--accent)' },
    { label: '1 Ay Gecikmə', fn: p => p === 1, col: 'var(--amber)' },
    { label: '2+ Ay Gecikmə', fn: p => p >= 2, col: 'var(--crimson)' }
  ].map(g => {
    const sub = rows.filter(r => g.fn(r[iPay]));
    const rate = sub.length ? sub.reduce((a, r) => a + r[iDef], 0) / sub.length * 100 : 0;
    return { ...g, count: sub.length, rate };
  });

  const drawBarSVG = (items, maxVal) => {
    const W = 540, H = 255, pad = { l: 44, r: 16, t: 24, b: 36 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const slot = pw / items.length;
    let out = '';
    for (let i = 0; i <= 4; i++) {
      const v = (maxVal / 4) * i, yy = pad.t + ph - (v / maxVal) * ph;
      out += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="var(--grid)" stroke-dasharray="3,3" />`;
      out += `<text x="${pad.l - 6}" y="${yy + 4}" text-anchor="end" font-size="10.5" fill="var(--text-subtle)" class="mono">${v.toFixed(0)}%</text>`;
    }
    items.forEach((it, i) => {
      const bh = (it.rate / maxVal) * ph, bw = Math.min(slot * 0.56, 68);
      const bx = pad.l + slot * i + (slot - bw) / 2, by = pad.t + ph - bh;
      out += `<rect x="${bx}" y="${by}" width="${bw}" height="${Math.max(bh, 2)}" rx="4" fill="${it.col}"
        onmousemove="showTip(event, '<strong>${it.label}</strong><br/>Müştəri: ${it.count.toLocaleString()}<br/>Defolt faizi: <span class=mono>${it.rate.toFixed(1)}%</span>')"
        onmouseleave="hideTip()" />`;
      out += `<text x="${bx + bw / 2}" y="${by - 6}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)" class="mono">${it.rate.toFixed(1)}%</text>`;
      out += `<text x="${bx + bw / 2}" y="${H - 12}" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">${it.label}</text>`;
    });
    return `<svg viewBox="0 0 ${W} ${H}">${out}</svg>`;
  };

  document.getElementById('chart-delay-default').innerHTML = drawBarSVG(delayGroups, Math.max(...delayGroups.map(d => d.rate), 20) * 1.18);

  const tierGroups = [
    { label: 'Aşağı Limit', col: '#1e3a8a' },
    { label: 'Orta-Aşağı', col: '#2563eb' },
    { label: 'Orta-Yüksək', col: '#0284c7' },
    { label: 'Yüksək (VIP)', col: '#0d9488' }
  ].map(g => {
    const sub = rows.filter(r => r[iTier] === g.label);
    const rate = sub.length ? sub.reduce((a, r) => a + r[iDef], 0) / sub.length * 100 : 0;
    return { ...g, count: sub.length, rate };
  });
  document.getElementById('chart-tier-default').innerHTML = drawBarSVG(tierGroups, Math.max(...tierGroups.map(d => d.rate), 20) * 1.2);

  const ages = ['20–29', '30–39', '40–49', '50+'];
  document.getElementById('table-age-summary').innerHTML = ages.map(ag => {
    const sub = rows.filter(r => r[iAge] === ag);
    if (!sub.length) return `<tr><td><strong>${ag}</strong></td><td class="num mono">0</td><td class="num mono">—</td><td class="num mono">—</td><td class="num mono">—</td><td class="num mono">—</td></tr>`;
    const avgL = Math.round(sub.reduce((a, r) => a + r[iLim], 0) / sub.length);
    const avgU = (sub.reduce((a, r) => a + r[iUtil], 0) / sub.length * 100).toFixed(1);
    const avgB = Math.round(sub.reduce((a, r) => a + r[iBill], 0) / sub.length);
    const defR = (sub.reduce((a, r) => a + r[iDef], 0) / sub.length * 100).toFixed(2);
    return `<tr>
      <td><strong>${ag} yaş</strong></td>
      <td class="num mono">${sub.length.toLocaleString('az')}</td>
      <td class="num mono">${avgL.toLocaleString('az')} NT$</td>
      <td class="num mono">${avgU}%</td>
      <td class="num mono">${avgB.toLocaleString('az')} NT$</td>
      <td class="num mono"><strong>${defR}%</strong></td>
    </tr>`;
  }).join('');
}

function renderCleaning() {
  const c = DATA.cleaning;
  const items = [
    ['Artıq Ödənişli (Mənfi Borc)', c.negative_bill_clients, 'var(--teal)'],
    ['Sənədsiz Təhsil (0, 5, 6)', c.undocumented_education_fixed, 'var(--accent)'],
    ['Sənədsiz Ailə Kodu (0)', c.undocumented_marriage_fixed, '#3b82f6'],
    ['Silinmiş Dublikat Profillər', c.duplicates_removed, 'var(--amber)']
  ];
  const maxV = Math.max(...items.map(i => i[1])) * 1.2;
  const W = 540, H = 260, pad = { l: 175, r: 52, t: 16, b: 20 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b, rh = ph / items.length;
  let svg = '';
  items.forEach(([lbl, val, col], i) => {
    const yy = pad.t + i * rh + 10, bh = rh - 20, bw = (val / maxV) * pw;
    svg += `<text x="${pad.l - 8}" y="${yy + bh / 2 + 4}" text-anchor="end" font-size="11.5" fill="var(--text-muted)">${lbl}</text>`;
    svg += `<rect x="${pad.l}" y="${yy}" width="${Math.max(bw, 4)}" height="${bh}" rx="4" fill="${col}" />`;
    svg += `<text x="${pad.l + bw + 8}" y="${yy + bh / 2 + 4}" font-size="11.5" font-weight="700" fill="var(--text)" class="mono">${val.toLocaleString('az')}</text>`;
  });
  document.getElementById('chart-cleaning-bars').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;

  const rows = [
    ['İlkin xam məlumat', `${c.raw_rows.toLocaleString()} × ${c.raw_cols}`, '30,000 kredit kartı müştərisi, 25 ilkin sütun'],
    ['Sütun standartlaşdırılması', 'PAY_0 → PAY_1', '6 aylıq ödəniş ardıcıllığı və Default adı düzəldildi'],
    ['Təkrar profillərin silinməsi', `${c.duplicates_removed} sətir`, 'ID xaric eyni maliyyə profili olan sətirlər təmizləndi'],
    ['Sənədsiz kateqoriyalar', `${c.undocumented_education_fixed + c.undocumented_marriage_fixed} qeyd`, 'Təhsil (0,5,6) və Ailə (0) rəsmi "Digər" qrupuna salındı'],
    ['Bank xüsusiyyət mühəndisliyi', `${c.final_cols} yekun sütun`, 'Utilization_Ratio, Payment_to_Bill_Ratio, Max_Delay, Risk seqmentləri'],
    ['Portfel orta limiti / defolt', `${c.median_limit_bal.toLocaleString()} NT$ / ${c.default_rate_pct}%`, 'Sağa asimmetrik paylanma, 0% itki']
  ];
  document.getElementById('table-cleaning-audit').innerHTML = rows.map(r =>
    `<tr><td><strong>${r[0]}</strong></td><td class="num mono">${r[1]}</td><td style="color:var(--text-subtle)">${r[2]}</td></tr>`
  ).join('');
}

function renderAnomaly() {
  const iV = IDX['Anom_Votes'], iP1 = IDX['PCA_1'], iP2 = IDX['PCA_2'], iID = IDX['ID'];
  const iLim = IDX['LIMIT_BAL'], iBill = IDX['Avg_Bill_6M'], iUtil = IDX['Utilization_Ratio'];
  const iDel = IDX['Max_Delay_Months'], iSc = IDX['IsoForest_Score'], iDef = IDX['Default'];

  const W = 540, H = 310, pad = { l: 44, r: 16, t: 16, b: 32 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const p1s = DATA.clients.map(r => r[iP1]), p2s = DATA.clients.map(r => r[iP2]);
  const minX = Math.min(...p1s), maxX = Math.max(...p1s), minY = Math.min(...p2s), maxY = Math.max(...p2s);
  const x = v => pad.l + ((v - minX) / (maxX - minX)) * pw;
  const y = v => pad.t + ph - ((v - minY) / (maxY - minY)) * ph;

  let normPts = '', anomPts = '';
  DATA.clients.forEach((r, idx) => {
    const isA = r[iV] >= state.anomVotes;
    if (!isA && idx % 12 !== 0) return;
    if (!isA) {
      normPts += `<circle cx="${x(r[iP1]).toFixed(1)}" cy="${y(r[iP2]).toFixed(1)}" r="1.8" fill="var(--text-subtle)" opacity="0.22" />`;
    } else {
      const col = r[iV] >= 3 ? 'var(--crimson)' : 'var(--amber)';
      anomPts += `<circle cx="${x(r[iP1]).toFixed(1)}" cy="${y(r[iP2]).toFixed(1)}" r="3.2" fill="${col}" opacity="0.82"
        onmousemove="showTip(event, '<strong>ID #${r[iID]}</strong><br/>Limit: ${r[iLim].toLocaleString()} · Borc: ${r[iBill].toLocaleString()}<br/>Səs: ${r[iV]}/4 · Bal: ${r[iSc]}')"
        onmouseleave="hideTip()" />`;
    }
  });
  document.getElementById('chart-pca').innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    <line x1="${pad.l}" y1="${y(0)}" x2="${W - pad.r}" y2="${y(0)}" stroke="var(--grid)" />
    <line x1="${x(0)}" y1="${pad.t}" x2="${x(0)}" y2="${H - pad.b}" stroke="var(--grid)" />
    ${normPts}${anomPts}
    <text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="var(--text-subtle)">PCA Komponent 1 (55.2%)</text>
    <text x="14" y="${H / 2}" text-anchor="middle" font-size="11" fill="var(--text-subtle)" transform="rotate(-90 14 ${H / 2})">PCA 2 (14.2%)</text>
  </svg>`;

  const c = DATA.anomaly.counts;
  const methods = [
    ['Modified Z', c.Modified_Z_Score, '#64748b'],
    ['IQR Struktur', c.IQR_Behavioral, '#0284c7'],
    ['Iso Forest', c.Isolation_Forest, '#2563eb'],
    ['LOF', c.Local_Outlier_Factor, '#7c3aed'],
    ['Konsensus 2+', c.Consensus_2Plus, '#d97706'],
    ['Kritik 3+', c.High_Confidence_3Plus, '#dc2626']
  ];
  const mMax = Math.max(...methods.map(m => m[1])) * 1.18, mw = pw / methods.length;
  let bars = '';
  methods.forEach(([name, val, col], i) => {
    const bh = (val / mMax) * ph, bx = pad.l + i * mw + 10, by = pad.t + ph - bh;
    bars += `<rect x="${bx}" y="${by}" width="${mw - 20}" height="${bh}" rx="4" fill="${col}" />`;
    bars += `<text x="${bx + (mw - 20) / 2}" y="${by - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--text)" class="mono">${val.toLocaleString()}</text>`;
    bars += `<text x="${bx + (mw - 20) / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="var(--text-muted)">${name}</text>`;
  });
  document.getElementById('chart-anom-methods').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${bars}</svg>`;

  const matched = DATA.clients
    .filter(r => r[iV] >= state.anomVotes && (!state.anomSearch || String(r[iID]).includes(state.anomSearch)))
    .sort((a, b) => b[iSc] - a[iSc]);
  document.getElementById('anom-table-sub').textContent = `Cəmi ${matched.length.toLocaleString()} anomal müştəri tapıldı (ilk 25 ən kəskin hesab göstərilir)`;
  document.getElementById('table-anomalies').innerHTML = matched.slice(0, 25).map(r => `
    <tr>
      <td class="mono"><strong>#${r[iID]}</strong></td>
      <td class="num mono">${r[iLim].toLocaleString('az')}</td>
      <td class="num mono">${r[iBill].toLocaleString('az')}</td>
      <td class="num mono">${(r[iUtil] * 100).toFixed(0)}%</td>
      <td class="num mono">${r[iDel]} ay</td>
      <td class="num mono"><span class="state-tag ${r[iV] >= 3 ? 'state-crit' : 'state-warn'}">${r[iV]}/4</span></td>
      <td class="num mono">${r[iSc]}</td>
      <td><span class="state-tag ${r[iDef] === 1 ? 'state-crit' : 'state-ok'}">${r[iDef] === 1 ? 'Defolt' : 'Vaxtında'}</span></td>
    </tr>
  `).join('');
}

function renderHypothesis() {
  document.getElementById('table-hypotheses').innerHTML = DATA.hypothesis.hypotheses.map(h => {
    let comp = '—';
    if (h.group1_label) comp = `${h.group1_label}: ${h.group1_median.toLocaleString()} vs ${h.group2_label}: ${h.group2_median.toLocaleString()}`;
    else if (h.group_medians) comp = Object.entries(h.group_medians).map(([k, v]) => `${k}: ${(v/1000).toFixed(0)}k`).join(' · ');
    else if (h.delay_default_rate_pct !== undefined) comp = `Gecikməli: ${h.delay_default_rate_pct}% vs Vaxtında: ${h.ontime_default_rate_pct}%`;
    else if (h.married_default_pct !== undefined) comp = `Evli: ${h.married_default_pct}% vs Subay: ${h.single_default_pct}%`;
    else comp = `Spearman ${h.effect_size}`;
    return `<tr>
      <td class="mono"><strong>${h.id}</strong></td>
      <td><strong>${h.title}</strong><br/><span style="font-size:11.5px;color:var(--text-subtle)">${h.test_used}</span></td>
      <td style="font-size:12px">${comp}</td>
      <td class="num mono">${h.statistic.toLocaleString()}</td>
      <td class="num mono">${h.p_value_fdr === 0 ? '&lt; 1e-300' : h.p_value_fdr.toExponential(2)}</td>
      <td class="mono">${h.effect_size}</td>
      <td><span class="state-tag state-ok">${h.reject_h0 ? 'H₀ Rədd Edildi' : 'Saxlanıldı'}</span></td>
    </tr>`;
  }).join('');

  document.getElementById('table-normality').innerHTML = Object.entries(DATA.hypothesis.normality_tests).map(([k, v]) => `
    <tr>
      <td class="mono"><strong>${k}</strong></td>
      <td class="num mono">${v.shapiro_W}</td>
      <td class="num mono">${v.dagostino_K2.toLocaleString()}</td>
      <td class="num mono">${v.skewness}</td>
      <td><span class="state-tag state-warn">Qeyri-normal</span></td>
    </tr>
  `).join('');

  const corr = DATA.hypothesis.spearman_correlation;
  const cols = Object.keys(corr);
  const W = 540, H = 445, padL = 128, padT = 16, cell = 37;
  let cells = '';
  cols.forEach((rName, r) => {
    cells += `<text x="${padL - 8}" y="${padT + r * cell + 23}" text-anchor="end" font-size="10" fill="var(--text-muted)" class="mono">${rName}</text>`;
    cols.forEach((cName, c) => {
      const val = corr[rName][cName];
      const bg = val >= 0
        ? `rgba(37, 99, 235, ${(Math.abs(val) * 0.85).toFixed(2)})`
        : `rgba(220, 38, 38, ${(Math.abs(val) * 0.85).toFixed(2)})`;
      const txtCol = Math.abs(val) > 0.45 ? '#ffffff' : 'var(--text)';
      cells += `<rect x="${padL + c * cell}" y="${padT + r * cell}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="${bg}"
        onmousemove="showTip(event, '<strong>${rName} × ${cName}</strong><br/>Spearman ρ = <span class=mono>${val.toFixed(3)}</span>')"
        onmouseleave="hideTip()" />`;
      cells += `<text x="${padL + c * cell + (cell - 2) / 2}" y="${padT + r * cell + 23}" text-anchor="middle" font-size="9.5" fill="${txtCol}" class="mono">${val.toFixed(2)}</text>`;
    });
  });
  cols.forEach((cName, c) => {
    cells += `<text x="${padL + c * cell + 18}" y="${padT + cols.length * cell + 14}" text-anchor="end" font-size="9.5" fill="var(--text-muted)" class="mono" transform="rotate(-35 ${padL + c * cell + 18} ${padT + cols.length * cell + 14})">${cName}</text>`;
  });
  document.getElementById('chart-heatmap').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${cells}</svg>`;
}

function renderForecast() {
  const mMap = { prior: 'Prior Baseline (Sadə)', logreg: 'Logistic Regression', rf: 'Random Forest', hgb: 'HistGradientBoosting' };
  const activeName = mMap[state.fcModel];
  const mStats = DATA.forecast.models[activeName];
  document.getElementById('fc-sub').textContent = `${activeName} — ROC-AUC: ${mStats.ROC_AUC}, PR-AUC: ${mStats.PR_AUC}, Dəqiqlik: ${(mStats.Accuracy * 100).toFixed(1)}%`;

  const tiers = DATA.forecast.risk_tiers;
  const W = 540, H = 260, pad = { l: 46, r: 16, t: 22, b: 38 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b, slot = pw / tiers.length;
  const maxV = Math.max(...tiers.map(t => t.actual_default_rate_pct)) * 1.2;
  const cols = ['var(--teal)', 'var(--amber)', 'var(--crimson)'];
  let tSvg = `<line x1="${pad.l}" y1="${pad.t + ph - (DATA.forecast.test_default_rate_pct / maxV) * ph}" x2="${W - pad.r}" y2="${pad.t + ph - (DATA.forecast.test_default_rate_pct / maxV) * ph}" stroke="var(--text-subtle)" stroke-dasharray="4,3" />`;
  tiers.forEach((t, i) => {
    const bh = (t.actual_default_rate_pct / maxV) * ph, bw = 72;
    const bx = pad.l + slot * i + (slot - bw) / 2, by = pad.t + ph - bh;
    tSvg += `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="4" fill="${cols[i]}" />`;
    tSvg += `<text x="${bx + bw / 2}" y="${by - 6}" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text)" class="mono">${t.actual_default_rate_pct}%</text>`;
    tSvg += `<text x="${bx + bw / 2}" y="${H - 12}" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">${t.tier} (${t.client_count})</text>`;
  });
  document.getElementById('chart-risk-tiers').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${tSvg}</svg>`;

  const feats = DATA.forecast.top_features;
  const fMax = Math.max(...feats.map(f => f.importance));
  const fPad = { l: 148, r: 46, t: 10, b: 14 }, fpw = W - fPad.l - fPad.r, fph = H - fPad.t - fPad.b, rh = fph / feats.length;
  let fBars = '';
  feats.forEach((f, i) => {
    const yy = fPad.t + i * rh + 3, bh = Math.max(rh - 7, 10), bw = (f.importance / fMax) * fpw;
    fBars += `<text x="${fPad.l - 8}" y="${yy + bh / 2 + 4}" text-anchor="end" font-size="10.5" fill="var(--text-muted)" class="mono">${f.feature}</text>`;
    fBars += `<rect x="${fPad.l}" y="${yy}" width="${Math.max(bw, 2)}" height="${bh}" rx="3" fill="var(--teal)" />`;
    fBars += `<text x="${fPad.l + bw + 6}" y="${yy + bh / 2 + 4}" font-size="10" fill="var(--text)" class="mono">${f.importance.toFixed(4)}</text>`;
  });
  document.getElementById('chart-feat-imp').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${fBars}</svg>`;

  document.getElementById('table-models').innerHTML = Object.entries(DATA.forecast.models).map(([name, m]) => `
    <tr style="${name === activeName ? 'background:var(--accent-soft)' : ''}">
      <td><strong>${name}</strong></td>
      <td class="num mono"><strong>${m.ROC_AUC}</strong></td>
      <td class="num mono">${m.PR_AUC}</td>
      <td class="num mono">${m.F1}</td>
      <td class="num mono">${(m.Accuracy * 100).toFixed(1)}%</td>
      <td class="num mono">${m.CV_ROC_AUC_mean} ± ${m.CV_ROC_AUC_std}</td>
    </tr>
  `).join('');

  const sortedPreds = [...DATA.pred_sample].sort((a, b) => b[state.fcModel] - a[state.fcModel]);
  document.getElementById('table-pred-clients').innerHTML = sortedPreds.slice(0, 15).map(p => {
    const prob = p[state.fcModel];
    const flagged = prob >= state.fcThresh;
    return `<tr>
      <td class="mono">#${p.id}</td>
      <td class="num mono">${p.limit.toLocaleString('az')}</td>
      <td class="num mono">${p.delay} ay</td>
      <td class="num mono"><strong>${(prob * 100).toFixed(1)}%</strong></td>
      <td><span class="state-tag ${flagged ? 'state-crit' : 'state-ok'}">${flagged ? 'Riskli' : 'Normal'}</span></td>
      <td><span class="state-tag ${p.actual === 1 ? 'state-crit' : 'state-ok'}">${p.actual === 1 ? 'Defolt' : 'Vaxtında'}</span></td>
    </tr>`;
  }).join('');
}

function updateAll() {
  const rows = getFilteredClients();
  renderKPIs(rows);
  if (state.tab === 'overview') renderOverview(rows);
  if (state.tab === 'cleaning') renderCleaning();
  if (state.tab === 'anomaly') renderAnomaly();
  if (state.tab === 'hypothesis') renderHypothesis();
  if (state.tab === 'forecast') renderForecast();
}

document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-view').forEach(v => v.classList.remove('active'));
    btn.classList.add('active');
    state.tab = btn.dataset.tab;
    document.getElementById('tab-' + state.tab).classList.add('active');
    document.getElementById('crumb-title').textContent = btn.textContent;
    updateAll();
  });
});

['f-tier', 'f-edu', 'f-age', 'f-sex'].forEach(id => {
  document.getElementById(id).addEventListener('change', e => {
    if (id === 'f-tier') state.tier = e.target.value;
    if (id === 'f-edu') state.edu = e.target.value;
    if (id === 'f-age') state.age = e.target.value;
    if (id === 'f-sex') state.sex = e.target.value;
    updateAll();
  });
});

document.getElementById('btn-reset-filters').addEventListener('click', () => {
  state.tier = 'ALL'; state.edu = 'ALL'; state.age = 'ALL'; state.sex = 'ALL';
  ['f-tier', 'f-edu', 'f-age', 'f-sex'].forEach(id => { document.getElementById(id).value = 'ALL'; });
  updateAll();
});

document.querySelectorAll('#anom-vote-seg .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#anom-vote-seg .seg-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.anomVotes = Number(btn.dataset.votes);
    renderAnomaly();
  });
});

document.getElementById('anom-search').addEventListener('input', e => {
  state.anomSearch = e.target.value.trim();
  renderAnomaly();
});

document.querySelectorAll('#fc-model-seg .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#fc-model-seg .seg-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.fcModel = btn.dataset.model;
    renderForecast();
  });
});

document.getElementById('fc-thresh').addEventListener('input', e => {
  state.fcThresh = Number(e.target.value);
  document.getElementById('fc-thresh-val').textContent = state.fcThresh.toFixed(2);
  renderForecast();
});

document.getElementById('btn-theme').addEventListener('click', () => {
  const isDark = document.documentElement.classList.toggle('dark');
  document.getElementById('btn-theme').textContent = isDark ? 'İşıqlı Rejim' : 'Tünd Rejim';
});

document.getElementById('btn-export-csv').addEventListener('click', () => {
  const rows = getFilteredClients();
  const csv = [DATA.client_cols.join(','), ...rows.map(r => r.join(','))].join('\\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'bank_clients_filtered.csv';
  a.click();
  URL.revokeObjectURL(url);
});

updateAll();
</script>
</body>
</html>"""
    return html.replace("__PAYLOAD_JSON__", payload_json)


def main() -> None:
    payload = prepare_banking_payload()
    html_content = build_dashboard_html(payload)
    DASHBOARD_OUT_PATH.write_text(html_content, encoding="utf-8")
    size_kb = round(DASHBOARD_OUT_PATH.stat().st_size / 1024.0, 1)
    print(f"[05] Müstəqil bank dashboardu yaradıldı: {DASHBOARD_OUT_PATH} ({size_kb} KB).")


if __name__ == "__main__":
    main()

