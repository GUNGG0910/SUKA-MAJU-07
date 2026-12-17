"""
E-Com Analytics PHKM 2027 — Web Dashboard Interaktif (Streamlit + Plotly)
Pameran Hasil Karya Mahasiswa (PHKM) 2027
Fakultas Ilmu Komputer — Universitas Mercu Buana
Tema: Transformasi Digital Berbasis Kolaborasi Akademik dan Industri

Cara menjalankan di terminal VS Code:
    .venv/bin/python -m streamlit run app.py
"""

import json
import math
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "dashboard_data.json")
RF_JOBLIB = os.path.join(BASE_DIR, "models", "rf_model.joblib")
KM_JOBLIB = os.path.join(BASE_DIR, "models", "kmeans_model.joblib")
FC_JOBLIB = os.path.join(BASE_DIR, "models", "forecast_model.joblib")

EVENT_NAME = "PAMERAN HASIL KARYA MAHASISWA (PHKM) 2027"
INSTITUTION = "Fakultas Ilmu Komputer — Universitas Mercu Buana"
EVENT_THEME = "Transformasi Digital Berbasis Kolaborasi Akademik dan Industri"

# Design Tokens — Academic & Enterprise Digital Transformation Palette
NAVY = "#0B1F3A"
SLATE_BLUE = "#1E3A5F"
DIGITAL_BLUE = "#0056B3"
TEAL = "#0D9488"
CRIMSON = "#DC2626"
AMBER = "#D97706"
MUTED = "#64748B"
INK = "#0F172A"
BORDER = "#E2E8F0"

st.set_page_config(
    page_title="E-Com Analytics | PHKM 2027 Fasilkom UMB",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean Light-Theme Editorial & Enterprise CSS (immune to browser/localStorage dark mode)
st.markdown(
    f"""
    <style>
    :root {{
        color-scheme: light;
    }}
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {{
        background-color: #F4F6FA !important;
        color: {INK} !important;
    }}
    /* Force crisp dark ink across all main-canvas text & native Streamlit widgets */
    [data-testid="stMain"] {{
        --text-color: {INK};
        --background-color: #F4F6FA;
        --secondary-background-color: #FFFFFF;
        color: {INK} !important;
    }}
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] p,
    [data-testid="stMain"] li,
    [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stRadio"] p,
    [data-testid="stMain"] [data-testid="stRadio"] label,
    [data-testid="stMain"] [data-testid="stCheckbox"] p,
    [data-testid="stMain"] [data-testid="stSlider"] p,
    [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {{
        color: {INK} !important;
    }}
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
        color: #475569 !important;
    }}
    /* Light input controls even if Streamlit dark theme is cached in browser */
    [data-testid="stMain"] input,
    [data-testid="stMain"] [data-baseweb="input"] > div,
    [data-testid="stMain"] [data-baseweb="base-input"],
    [data-testid="stMain"] [data-baseweb="select"] > div {{
        background-color: #FFFFFF !important;
        color: {INK} !important;
        border-color: #CBD5E1 !important;
    }}
    [data-testid="stMain"] [data-baseweb="select"] span,
    [data-testid="stMain"] [data-baseweb="select"] div,
    [data-testid="stMain"] [data-baseweb="select"] svg {{
        color: {INK} !important;
        fill: {INK} !important;
    }}
    [data-testid="stMain"] [data-testid="stNumberInput"] button {{
        background-color: #F1F5F9 !important;
        color: {INK} !important;
        border-color: #CBD5E1 !important;
    }}
    [data-testid="stMain"] [data-testid="stNumberInput"] button svg {{
        fill: {INK} !important;
    }}
    /* Dropdown popovers */
    [data-baseweb="popover"] ul,
    [data-baseweb="menu"] {{
        background-color: #FFFFFF !important;
        color: {INK} !important;
    }}
    [data-baseweb="menu"] li,
    [role="option"] {{
        color: {INK} !important;
        background-color: #FFFFFF !important;
    }}
    [role="option"]:hover,
    [role="option"][aria-selected="true"] {{
        background-color: #EFF6FF !important;
        color: {NAVY} !important;
    }}
    /* Alert boxes readable in any theme */
    [data-testid="stMain"] [data-testid="stAlert"] {{
        border-radius: 8px;
    }}
    [data-testid="stMain"] [data-testid="stAlert"] p {{
        color: {INK} !important;
    }}
    /* Sidebar dark executive navy */
    [data-testid="stSidebar"] {{
        background-color: {NAVY} !important;
        color: #F8FAFC !important;
        border-right: 1px solid #1E293B;
    }}
    [data-testid="stSidebar"] * {{
        color: #E2E8F0;
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong {{
        color: #FFFFFF !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(148, 163, 184, 0.25);
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] {{
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 8px;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] p,
    [data-testid="stSidebar"] [data-testid="stExpander"] li {{
        color: #E2E8F0 !important;
    }}
    .sidebar-brand {{
        background: linear-gradient(135deg, rgba(0, 86, 179, 0.35), rgba(13, 148, 136, 0.22));
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.85rem;
    }}
    .sidebar-brand-tag {{
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #7DD3FC !important;
        text-transform: uppercase;
    }}
    .sidebar-brand-title {{
        font-size: 1.05rem;
        font-weight: 800;
        color: #FFFFFF !important;
        margin: 0.2rem 0 0.25rem;
    }}
    .sidebar-brand-sub {{
        font-size: 0.78rem;
        color: #CBD5E1 !important;
        line-height: 1.35;
    }}
    .sidebar-status {{
        background: rgba(13, 148, 136, 0.16);
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 8px;
        padding: 0.7rem 0.85rem;
        font-size: 0.8rem;
        line-height: 1.55;
        color: #CCFBF1 !important;
    }}
    .sidebar-status code {{
        background: rgba(15, 23, 42, 0.55);
        color: #99F6E4 !important;
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.75rem;
    }}
    .hero-box {{
        background: linear-gradient(135deg, {NAVY} 0%, {SLATE_BLUE} 62%, #0F4C81 100%);
        color: #FFFFFF !important;
        padding: 1.5rem 1.85rem;
        border-left: 6px solid #38BDF8;
        border-radius: 12px;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 24px rgba(11, 31, 58, 0.12);
    }}
    .hero-tag {{
        color: #7DD3FC !important;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
    }}
    .hero-title {{
        font-size: clamp(1.38rem, 2.1vw, 1.82rem);
        font-weight: 800;
        margin: 0.3rem 0 0.45rem;
        color: #FFFFFF !important;
        line-height: 1.2;
    }}
    .hero-theme-pill {{
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(125, 211, 252, 0.45);
        color: #E0F2FE !important;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }}
    .hero-sub {{
        color: #E2E8F0 !important;
        font-size: 0.9rem;
        margin: 0;
        line-height: 1.45;
    }}
    .card {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card {{
        min-height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .card-accent-red {{ border-left: 4px solid {CRIMSON}; }}
    .card-accent-teal {{ border-left: 4px solid {TEAL}; }}
    .card-accent-blue {{ border-left: 4px solid {DIGITAL_BLUE}; }}
    .card-accent-dark {{ border-left: 4px solid {NAVY}; }}
    .kpi-label {{
        font-size: 0.72rem;
        font-weight: 700;
        color: {MUTED} !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        line-height: 1.3;
        word-break: normal;
        overflow-wrap: break-word;
    }}
    .kpi-val {{
        font-size: clamp(1.22rem, 1.75vw, 1.72rem);
        font-weight: 800;
        color: {INK} !important;
        margin: 0.22rem 0;
        white-space: nowrap;
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: #475569 !important;
        line-height: 1.35;
    }}
    .collab-strip {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.9rem;
        margin: 0.35rem 0 1.05rem;
    }}
    .collab-box {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }}
    .collab-title {{
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }}
    .collab-text {{
        font-size: 0.84rem;
        color: #334155 !important;
        line-height: 1.45;
    }}
    .badge-high {{
        display: inline-block;
        background: #FEE2E2;
        color: #991B1B !important;
        padding: 5px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.83rem;
        margin-bottom: 0.45rem;
    }}
    .badge-med {{
        display: inline-block;
        background: #FEF3C7;
        color: #92400E !important;
        padding: 5px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.83rem;
        margin-bottom: 0.45rem;
    }}
    .badge-low {{
        display: inline-block;
        background: #DCFCE7;
        color: #166534 !important;
        padding: 5px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.83rem;
        margin-bottom: 0.45rem;
    }}
    /* Crisp Streamlit tabs on light background (fits 5 tabs cleanly without overflow) */
    [data-testid="stMain"] .stTabs [data-baseweb="tab-list"] {{
        gap: 4px;
        background: #FFFFFF;
        padding: 5px 7px;
        border-radius: 10px;
        border: 1px solid {BORDER};
        margin-bottom: 0.9rem;
    }}
    [data-testid="stMain"] .stTabs [data-baseweb="tab"] {{
        color: #334155 !important;
        background-color: transparent !important;
        font-weight: 700;
        font-size: 0.86rem;
        border-radius: 7px;
        padding: 7px 11px;
    }}
    [data-testid="stMain"] .stTabs [data-baseweb="tab"] p,
    [data-testid="stMain"] .stTabs [data-baseweb="tab"] span {{
        color: #334155 !important;
        font-size: 0.86rem;
    }}
    [data-testid="stMain"] .stTabs [data-baseweb="tab"]:hover {{
        background-color: #F1F5F9 !important;
    }}
    [data-testid="stMain"] .stTabs [aria-selected="true"] {{
        background-color: {NAVY} !important;
        color: #FFFFFF !important;
    }}
    [data-testid="stMain"] .stTabs [aria-selected="true"] p,
    [data-testid="stMain"] .stTabs [aria-selected="true"] span {{
        color: #FFFFFF !important;
    }}
    /* Make unchecked toggle switch clearly visible on light background */
    [data-testid="stMain"] [data-testid="stCheckbox"] label > div:first-child {{
        border: 1px solid #94A3B8;
    }}
    /* Crisp buttons without mid-word wrapping or border clipping */
    [data-testid="stMain"] .stButton > button {{
        background-color: #FFFFFF !important;
        color: {INK} !important;
        border: 1px solid #CBD5E1 !important;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 0.38rem 0.35rem;
        border-radius: 8px;
        white-space: nowrap;
    }}
    [data-testid="stMain"] .stButton > button p {{
        color: {INK} !important;
        font-size: 0.78rem;
        white-space: nowrap;
    }}
    [data-testid="stMain"] .stButton > button:hover {{
        background-color: {NAVY} !important;
        color: #FFFFFF !important;
        border-color: {NAVY} !important;
    }}
    [data-testid="stMain"] .stButton > button:hover p {{
        color: #FFFFFF !important;
    }}
    @media (max-width: 900px) {{
        .collab-strip {{ grid-template-columns: 1fr; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(label: str, value: str, sub: str, accent: str = "dark"):
    """Render a consistent, non-truncating KPI/metric card immune to dark-mode overrides."""
    st.markdown(
        f'<div class="card kpi-card card-accent-{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_plotly(fig, title=None, height=370, margin=None, show_legend=True):
    """Apply consistent high-contrast light styling to every Plotly figure without title/legend overlap."""
    default_margin = dict(l=24, r=24, t=82 if show_legend else 54, b=28)
    fig.update_layout(
        title=dict(
            text=title,
            x=0.01,
            y=0.97,
            xanchor="left",
            yanchor="top",
            font=dict(color=INK, size=14.5),
        ) if title else None,
        height=height,
        margin=margin or default_margin,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
            color=INK,
            size=12,
        ),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            y=1.02,
            yanchor="bottom",
            x=0,
            xanchor="left",
            font=dict(color=INK, size=11.5),
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    fig.update_xaxes(
        tickfont=dict(color="#334155"),
        title_font=dict(color=INK),
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
    )
    fig.update_yaxes(
        tickfont=dict(color="#334155"),
        title_font=dict(color=INK),
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
    )
    return fig


@st.cache_data
def load_dashboard_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_local_models():
    models = {}
    if HAS_JOBLIB:
        if os.path.exists(RF_JOBLIB):
            try:
                models["rf"] = joblib.load(RF_JOBLIB)
            except Exception:
                pass
        if os.path.exists(KM_JOBLIB):
            try:
                models["km"] = joblib.load(KM_JOBLIB)
            except Exception:
                pass
    return models


def predict_rf_portable(trees, x_vec):
    tree_probs = []
    for t in trees:
        node = 0
        while t["l"][node] != -1:
            feat_idx = t["f"][node]
            if x_vec[feat_idx] <= t["t"][node]:
                node = t["l"][node]
            else:
                node = t["r"][node]
        tree_probs.append(t["p"][node])
    return float(np.mean(tree_probs)), tree_probs


def predict_kmeans_portable(km_cfg, vals_5):
    logs = [math.log1p(max(0.0, float(v))) for v in vals_5]
    scaled = [(logs[i] - km_cfg["scaler_mean"][i]) / km_cfg["scaler_std"][i] for i in range(5)]
    dists = []
    for centroid in km_cfg["centroids"]:
        d = math.sqrt(sum((scaled[i] - centroid[i]) ** 2 for i in range(5)))
        dists.append(d)
    best_c = int(np.argmin(dists))
    return best_c, dists


def fmt_rp(n):
    return f"Rp {int(round(n)):,}".replace(",", ".")


data = load_dashboard_data()
local_models = load_local_models()
meta = data["meta"]
ov = data["overview"]
rf = data["rf"]
km = data["kmeans"]
fc = data["forecast"]

# Initialize session state defaults for interactive simulators
rf_defaults = {
    "rf_qty": 2,
    "rf_wt": 1500,
    "rf_cats": 1,
    "rf_disc": 0,
    "rf_ongkir": 18000,
    "rf_pay": "COD",
    "rf_ship": "Hemat",
    "rf_reg": "Jabodetabek & Jabar",
}
for k, v in rf_defaults.items():
    st.session_state.setdefault(k, v)

km_defaults = {
    "km_qty": 2,
    "km_pay": 45000,
    "km_wt": 1200,
    "km_cats": 1,
    "km_ongkir": 14000,
}
for k, v in km_defaults.items():
    st.session_state.setdefault(k, v)

# ---- SIDEBAR ----
with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-tag">PHKM 2027 • FASILKOM UMB</div>
            <div class="sidebar-brand-title">E-Com Analytics Platform</div>
            <div class="sidebar-brand-sub">{EVENT_THEME}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    engine_rf = "Local <code>.joblib</code> (200 Trees)" if "rf" in local_models else "Portable JSON (10 Trees)"
    engine_km = "Local <code>.joblib</code> (Exact)" if "km" in local_models else "Portable Centroids"
    engine_fc = "Local <code>.joblib</code> (XGBoost)" if os.path.exists(FC_JOBLIB) else "Precomputed Panel"

    st.markdown("**Status Mesin Analitik**")
    st.markdown(
        f"""
        <div class="sidebar-status">
            <strong>Modul 1 (RF):</strong> {engine_rf}<br>
            <strong>Modul 2 (K-Means):</strong> {engine_km}<br>
            <strong>Modul 3 (Forecast):</strong> {engine_fc}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    with st.expander("🎤 Panduan Demo Booth (60 Detik)", expanded=False):
        st.markdown(
            """
            1. **Ringkasan (15 dtk):** Tunjukkan 24 bulan data riil & lonjakan **2,21×** saat promo tanggal kembar.
            2. **Modul 1 — Risiko Batal (15 dtk):** Klik *Preset: Risiko Tinggi* untuk demo sistem peringatan dini pra-checkout.
            3. **Modul 2 — Segmentasi (15 dtk):** Pilih preset segmen atau ubah nilai belanja dan lihat bintang merah berpindah klaster.
            4. **Modul 3 — Prediksi Stok (15 dtk):** Pilih *Nampan / Tray*, aktifkan toggle Promo Tanggal Kembar untuk simulasi restok otomatis.
            """
        )

    st.divider()
    st.markdown("**Pilar Modul Sistem**")
    st.markdown(
        """
        - **Modul 1 — Mitigasi Risiko**  
          _Klasifikasi Pembatalan Pra-Checkout (Random Forest)_
        - **Modul 2 — Strategi Pasar**  
          _Segmentasi Profil Transaksi (K-Means K=3)_
        - **Modul 3 — Rantai Pasok**  
          _Peramalan Permintaan Mingguan (XGBoost)_
        """
    )
    st.divider()
    st.caption(f"{INSTITUTION}\n\nProgram Studi Teknik Informatika")

# ---- HERO HEADER ----
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-tag">{EVENT_NAME} &nbsp;•&nbsp; {INSTITUTION.upper()}</div>
        <div class="hero-title">{meta['title']} — Decision Support Dashboard</div>
        <div class="hero-theme-pill">Tema: {EVENT_THEME}</div>
        <div class="hero-sub">
            Integrasi model Data Science terapan untuk analisis perilaku transaksi, mitigasi risiko pembatalan,
            dan perencanaan stok ritel digital berbasis 24 bulan data riil ({meta['period']}).
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "📈 Ringkasan",
    "🛡️ Risiko Batal",
    "🎯 Segmentasi",
    "📦 Prediksi Stok",
    "🏗️ Audit & Arsitektur",
])

# =========================================================================
# TAB 1: RINGKASAN EKSEKUTIF
# =========================================================================
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="card kpi-card card-accent-dark">'
            f'<div class="kpi-label">Total Baris Item</div>'
            f'<div class="kpi-val">{ov["total_raw_items"]:,}</div>'
            f'<div class="kpi-sub">Dari {ov["total_orders"]:,} pesanan unik (24 bulan)</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="card kpi-card card-accent-teal">'
            f'<div class="kpi-label">Unit Terjual Aktif</div>'
            f'<div class="kpi-val">{ov["total_units_sold"]:,}</div>'
            f'<div class="kpi-sub">{ov["active_items"]:,} item non-batal ({ov["total_categories"]} kategori)</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="card kpi-card card-accent-red">'
            f'<div class="kpi-label">Rasio Pembatalan</div>'
            f'<div class="kpi-val">{ov["cancel_rate_pct"]}%</div>'
            f'<div class="kpi-sub">{ov["cancelled_orders"]:,} batal vs {ov["completed_orders"]:,} selesai</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="card kpi-card card-accent-blue">'
            f'<div class="kpi-label">Lonjakan Tgl Kembar</div>'
            f'<div class="kpi-val">{ov["promo"]["multiplier"]}×</div>'
            f'<div class="kpi-sub">{ov["promo"]["double_orders"]} vs {ov["promo"]["regular_orders"]} pesanan/hari</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="collab-strip">
            <div class="collab-box" style="border-left:4px solid {DIGITAL_BLUE};">
                <div class="collab-title" style="color:{DIGITAL_BLUE};">🎓 Kontribusi Riset Akademik</div>
                <div class="collab-text">
                    Audit anti-data leakage, pemulihan 1.980 catatan tanggal hilang, sanitasi 32 kolom PII, serta validasi
                    kuantitatif Random Forest (AUC {rf['metrics_benchmark']['roc_auc']}), K-Means (Silhouette {km['silhouette_k3']}),
                    dan XGBoost (R² {fc['metrics']['r2']}).
                </div>
            </div>
            <div class="collab-box" style="border-left:4px solid {TEAL};">
                <div class="collab-title" style="color:{TEAL};">🏭 Nilai Transformasi Industri</div>
                <div class="collab-text">
                    Membantu pelaku e-commerce & UMKM memangkas pembatalan pra-kirim, menyusun promo bundling sesuai segmen keranjang,
                    dan mengotomasi jadwal restok mingguan berbasis data (nilai transaksi selesai {fmt_rp(ov['total_revenue_completed_idr'])}).
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_mode = st.radio(
        "Pilih tampilan grafik tren 24 bulan:",
        ["Unit Terjual & Jumlah Pesanan", "Estimasi Nilai Transaksi Selesai (Rp Juta)"],
        horizontal=True,
    )

    m = ov["monthly"]
    if metric_mode == "Unit Terjual & Jumlah Pesanan":
        fig_m = make_subplots(specs=[[{"secondary_y": True}]])
        fig_m.add_trace(
            go.Bar(x=m["months"], y=m["qty"], name="Unit Terjual (Qty)", marker_color=SLATE_BLUE, opacity=0.9),
            secondary_y=False,
        )
        fig_m.add_trace(
            go.Scatter(
                x=m["months"], y=m["orders"], name="Jumlah Pesanan Aktif",
                mode="lines+markers", line=dict(color=CRIMSON, width=2.8), marker=dict(size=6),
            ),
            secondary_y=True,
        )
        fig_m.update_yaxes(title_text="Total Unit Terjual", secondary_y=False)
        fig_m.update_yaxes(title_text="Jumlah Pesanan", secondary_y=True)
    else:
        fig_m = go.Figure()
        fig_m.add_trace(
            go.Bar(
                x=m["months"], y=m["rev_jt"], name="Nilai Transaksi Selesai (Rp Juta)",
                marker_color=TEAL, text=[f"{v:.1f} jt" for v in m["rev_jt"]], textposition="outside",
                textfont=dict(color=INK),
            )
        )
        fig_m.update_yaxes(title_text="Rp Juta")

    style_plotly(fig_m, title="Tren Penjualan Bulanan Non-Batal (Des 2023 – Nov 2025)", height=390)
    st.plotly_chart(fig_m, use_container_width=True)

    col_l, col_r = st.columns([1.45, 1])
    with col_l:
        fig_top = go.Figure(
            go.Bar(
                x=ov["top8"]["values"][::-1],
                y=ov["top8"]["labels"][::-1],
                orientation="h",
                marker_color=["#94A3B8"] * 5 + [DIGITAL_BLUE] * 3,
                text=[f"{v:,}" for v in ov["top8"]["values"][::-1]],
                textposition="outside",
                textfont=dict(color=INK),
            )
        )
        style_plotly(
            fig_top,
            title="8 Kategori Produk Terlaris (Total Unit Terjual)",
            height=355,
            margin=dict(l=20, r=55, t=50, b=24),
            show_legend=False,
        )
        fig_top.update_xaxes(range=[0, max(ov["top8"]["values"]) * 1.18])
        st.plotly_chart(fig_top, use_container_width=True)

    with col_r:
        p = ov["promo"]
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Bar(
            name="Hari Biasa", x=["Pesanan / Hari", "Unit / Hari"],
            y=[p["regular_orders"], p["regular_qty"]], marker_color="#94A3B8",
            text=[p["regular_orders"], p["regular_qty"]], textposition="outside",
            textfont=dict(color=INK),
        ))
        fig_pr.add_trace(go.Bar(
            name="Tanggal Kembar (1.1–12.12)", x=["Pesanan / Hari", "Unit / Hari"],
            y=[p["double_orders"], p["double_qty"]], marker_color=CRIMSON,
            text=[p["double_orders"], p["double_qty"]], textposition="outside",
            textfont=dict(color=INK),
        ))
        fig_pr.update_layout(barmode="group")
        style_plotly(fig_pr, title="Efek Promosi Tanggal Kembar (Bukti Empiris)", height=355)
        fig_pr.update_yaxes(range=[0, max(p["double_qty"], p["double_orders"]) * 1.25])
        st.plotly_chart(fig_pr, use_container_width=True)

# =========================================================================
# TAB 2: MODUL 1 — KLASIFIKASI RISIKO PEMBATALAN
# =========================================================================
def apply_rf_preset(preset_dict):
    st.session_state.update(preset_dict)


with tabs[1]:
    st.subheader("🛡️ Modul 1 — Sistem Peringatan Dini Risiko Pembatalan (Random Forest)")
    bm = rf["metrics_benchmark"]
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Akurasi (Balanced)", f"{bm['accuracy']}%", f"n_test = {bm['n_test']:,} pesanan", "dark")
    with m2:
        render_kpi_card("Recall Kelas Batal", f"{bm['recall']}%", "Anti-Leakage Balanced", "red")
    with m3:
        render_kpi_card("ROC-AUC Score", f"{bm['roc_auc']}", "Fitur Pra-Checkout", "blue")
    with m4:
        render_kpi_card("F1-Score Batal", f"{bm['f1']}%", f"Precision {bm['precision']}%", "teal")

    st.info(
        "**Audit Anti-Data Leakage:** Kolom pasca-checkout (`Total Pembayaran`, `Ongkir Dibayar`, `Subsidi Ongkir`, dan nama kurir) "
        "terbukti bernilai 0 pada 100% pesanan batal sehingga **sengaja dihapus** agar model tetap objektif dan layak diimplementasikan di industri."
    )

    sim_col, res_col = st.columns([1.08, 1])
    with sim_col:
        st.markdown("#### Simulator Prediksi Pra-Checkout (Live)")
        pcol1, pcol2, pcol3 = st.columns([0.85, 1.05, 1.15], gap="small")
        pcol1.button(
            "Aman",
            use_container_width=True,
            on_click=apply_rf_preset,
            args=({
                "rf_qty": 1, "rf_wt": 500, "rf_cats": 1, "rf_disc": 0, "rf_ongkir": 10000,
                "rf_pay": "ShopeePay", "rf_ship": "Reguler", "rf_reg": "Jabodetabek & Jabar",
            },),
        )
        pcol2.button(
            "Sedang (COD)",
            use_container_width=True,
            on_click=apply_rf_preset,
            args=({
                "rf_qty": 3, "rf_wt": 2400, "rf_cats": 2, "rf_disc": 0, "rf_ongkir": 24000,
                "rf_pay": "COD", "rf_ship": "Hemat", "rf_reg": "Sumatera",
            },),
        )
        pcol3.button(
            "Risiko Tinggi",
            use_container_width=True,
            on_click=apply_rf_preset,
            args=({
                "rf_qty": 1, "rf_wt": 1000, "rf_cats": 1, "rf_disc": 0, "rf_ongkir": 35000,
                "rf_pay": "Gerai Retail", "rf_ship": "Hemat", "rf_reg": "Sumatera",
            },),
        )

        rf_qty = st.number_input("Total Kuantitas (unit)", 1, 256, key="rf_qty")
        rf_wt = st.number_input("Total Berat Paket (gram)", 50, 100000, step=100, key="rf_wt")
        rf_cats = st.slider("Jumlah Kategori dalam Keranjang", 1, 10, key="rf_cats")
        rf_disc = st.number_input("Total Diskon (IDR)", 0, 500000, step=5000, key="rf_disc")
        rf_ongkir = st.slider("Perkiraan Ongkos Kirim (IDR)", 5000, 150000, step=1000, key="rf_ongkir")

        schema = rf["feature_schema"]
        rf_pay = st.selectbox("Metode Pembayaran", schema["pay"], key="rf_pay")
        rf_ship = st.selectbox("Tipe Pengiriman Awal", schema["ship"], key="rf_ship")
        rf_reg = st.selectbox("Wilayah Tujuan", schema["reg"], key="rf_reg")

    x_vec = [rf_qty, rf_wt, rf_cats, rf_disc, rf_ongkir]
    x_vec += [1 if rf_pay == c else 0 for c in schema["pay"]]
    x_vec += [1 if rf_ship == c else 0 for c in schema["ship"]]
    x_vec += [1 if rf_reg == c else 0 for c in schema["reg"]]

    if "rf" in local_models:
        prob_batal = float(local_models["rf"]["model"].predict_proba([x_vec])[0][1])
        vote_info = "Dihitung langsung oleh model lokal 200 pohon (`models/rf_model.joblib`)."
    else:
        prob_batal, tree_votes = predict_rf_portable(rf["trees"], x_vec)
        n_high = sum(1 for p in tree_votes if p >= 0.5)
        vote_info = f"Voting 10 pohon portabel: **{n_high}/10 pohon** memprediksi risiko batal (rata-rata {prob_batal*100:.1f}%)."

    with res_col:
        st.markdown("#### Hasil Evaluasi Risiko")
        gauge_color = CRIMSON if prob_batal >= 0.55 else (AMBER if prob_batal >= 0.42 else TEAL)
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(prob_batal * 100, 1),
            number={"suffix": "%", "font": {"color": INK, "size": 42}},
            title={"text": "Probabilitas Risiko Pembatalan", "font": {"color": INK, "size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569", "tickfont": {"color": "#334155"}},
                "bar": {"color": gauge_color},
                "bgcolor": "#FFFFFF",
                "steps": [
                    {"range": [0, 42], "color": "#ECFDF5"},
                    {"range": [42, 55], "color": "#FEF3C7"},
                    {"range": [55, 100], "color": "#FEE2E2"},
                ],
            },
        ))
        fig_g.update_layout(
            height=285,
            margin=dict(l=24, r=24, t=48, b=12),
            paper_bgcolor="#FFFFFF",
            font=dict(color=INK),
        )
        st.plotly_chart(fig_g, use_container_width=True)

        if prob_batal >= 0.55:
            st.markdown('<span class="badge-high">RISIKO TINGGI — PERLU KONFIRMASI ADMIN</span>', unsafe_allow_html=True)
            st.warning("Rekomendasi: Kirim pesan konfirmasi alamat/ongkir via chat sebelum cetak resi, atau tawarkan opsi kargo lebih hemat.")
        elif prob_batal >= 0.42:
            st.markdown('<span class="badge-med">RISIKO SEDANG — PANTAU STATUS BAYAR</span>', unsafe_allow_html=True)
            st.info("Rekomendasi: Pantau tenggat pembayaran / kesiapan COD; pastikan estimasi ongkir sesuai ekspektasi pembeli.")
        else:
            st.markdown('<span class="badge-low">RISIKO RENDAH — AMAN DIPROSES</span>', unsafe_allow_html=True)
            st.success("Rekomendasi: Pesanan dapat langsung diproses otomatis ke tahap pengemasan.")
        st.caption(vote_info)

    st.divider()
    g1, g2 = st.columns(2)
    with g1:
        imps = rf["feature_importance"][::-1]
        fig_imp = go.Figure(go.Bar(
            x=[i["val"] for i in imps], y=[i["name"] for i in imps], orientation="h",
            marker_color=SLATE_BLUE, text=[f"{i['val']}%" for i in imps], textposition="outside",
            textfont=dict(color=INK),
        ))
        style_plotly(
            fig_imp,
            title="Feature Importance Random Forest (Bebas Leakage)",
            height=340,
            margin=dict(l=20, r=48, t=48, b=24),
            show_legend=False,
        )
        fig_imp.update_xaxes(range=[0, max(i["val"] for i in imps) * 1.22])
        st.plotly_chart(fig_imp, use_container_width=True)

    with g2:
        pr = rf["pay_rates"]
        fig_pay = go.Figure(go.Bar(
            x=[p["pay_group"] for p in pr], y=[p["rate"] for p in pr],
            marker_color=[CRIMSON if p["rate"] > 18 else TEAL for p in pr],
            text=[f"{p['rate']}%" for p in pr], textposition="outside",
            textfont=dict(color=INK),
        ))
        style_plotly(
            fig_pay,
            title="Tingkat Pembatalan Riil per Metode Pembayaran (%)",
            height=340,
            margin=dict(l=20, r=20, t=48, b=24),
            show_legend=False,
        )
        fig_pay.update_yaxes(range=[0, max(p["rate"] for p in pr) * 1.2])
        st.plotly_chart(fig_pay, use_container_width=True)

# =========================================================================
# TAB 3: MODUL 2 — SEGMENTASI PROFIL TRANSAKSI (K-MEANS)
# =========================================================================
def apply_km_preset(preset_dict):
    st.session_state.update(preset_dict)


with tabs[2]:
    st.subheader("🎯 Modul 2 — Segmentasi Profil Transaksi & Keranjang Belanja (K-Means)")
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Pesanan Selesai", f"{km['n_samples']:,}", "Unit analisis: profil pesanan", "dark")
    with k2:
        render_kpi_card("Cluster Optimal", f"K = {km['k_optimal']}", "Validasi Metode Elbow", "blue")
    with k3:
        render_kpi_card("Silhouette Score", f"{km['silhouette_k3']}", "log1p + StandardScaler", "teal")

    ksim, kplot = st.columns([1.08, 1.25])
    with ksim:
        st.markdown("#### Simulator Klasifikasi Segmen Transaksi (Live)")
        kp1, kp2, kp3 = st.columns(3, gap="small")
        kp1.button(
            "Eceran",
            use_container_width=True,
            on_click=apply_km_preset,
            args=({"km_qty": 1, "km_pay": 22000, "km_wt": 500, "km_cats": 1, "km_ongkir": 10000},),
        )
        kp2.button(
            "Campuran",
            use_container_width=True,
            on_click=apply_km_preset,
            args=({"km_qty": 5, "km_pay": 70000, "km_wt": 6800, "km_cats": 3, "km_ongkir": 21000},),
        )
        kp3.button(
            "Grosir",
            use_container_width=True,
            on_click=apply_km_preset,
            args=({"km_qty": 12, "km_pay": 185000, "km_wt": 5500, "km_cats": 1, "km_ongkir": 38000},),
        )

        km_qty = st.number_input("Jumlah Unit (Qty)", 1, 256, key="km_qty")
        km_pay = st.number_input("Total Pembayaran (IDR)", 5000, 3500000, step=5000, key="km_pay")
        km_wt = st.number_input("Total Berat Paket (gram)", 50, 200000, step=100, key="km_wt")
        km_cats = st.slider("Jumlah Kategori Produk", 1, 11, key="km_cats")
        km_ongkir = st.number_input("Perkiraan Ongkos Kirim (IDR)", 5000, 500000, step=1000, key="km_ongkir")

        vals_5 = [km_qty, km_pay, km_wt, km_cats, km_ongkir]
        if "km" in local_models:
            pack = local_models["km"]
            sc_v = pack["scaler"].transform(np.log1p([vals_5]))
            raw_c = int(pack["kmeans"].predict(sc_v)[0])
            best_c = int(pack["remap"][raw_c])
        else:
            best_c, _ = predict_kmeans_portable(km, vals_5)

        prof = km["profiles"][best_c]
        st.markdown(
            f"""
            <div class="card card-accent-teal">
                <div class="kpi-label">HASIL SEGMENTASI K-MEANS</div>
                <div class="kpi-val" style="font-size:1.35rem; white-space:normal;">Cluster {best_c}: {prof['name']}</div>
                <div class="kpi-sub"><b>Porsi Historis:</b> {prof['pct']}% ({prof['count']:,} pesanan)<br>
                <b>Profil Rata-rata:</b> {prof['mean_qty']} unit • {fmt_rp(prof['mean_pay'])} • {prof['mean_cats']} kategori<br><br>
                <b>Rekomendasi Strategi:</b> {prof['strategy']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kplot:
        sc_df = pd.DataFrame(km["scatter"])
        colors_c = {0: TEAL, 1: AMBER, 2: NAVY}
        names_c = {p["id"]: p["name"] for p in km["profiles"]}
        fig_sc = go.Figure()
        for cid in [0, 1, 2]:
            sub = sc_df[sc_df["cluster"] == cid]
            fig_sc.add_trace(go.Scatter(
                x=sub["pay_k"], y=sub["wt_kg"], mode="markers",
                name=f"C{cid}: {names_c[cid]}",
                marker=dict(size=9, color=colors_c[cid], opacity=0.82, line=dict(width=1, color="white")),
                customdata=np.stack([sub["qty"], sub["cats"]], axis=-1),
                hovertemplate="Bayar: Rp%{x}rb<br>Berat: %{y} kg<br>Qty: %{customdata[0]} | Kat: %{customdata[1]}<extra></extra>",
            ))
        fig_sc.add_trace(go.Scatter(
            x=[km_pay / 1000.0], y=[km_wt / 1000.0], mode="markers+text",
            name="Pesanan Uji Anda", text=["ANDA"], textposition="top center",
            textfont=dict(color=CRIMSON, size=12),
            marker=dict(size=18, symbol="star", color=CRIMSON, line=dict(width=1.5, color=INK)),
        ))
        style_plotly(
            fig_sc,
            title="Sebaran Transaksi Riil vs Pesanan Uji",
            height=450,
            margin=dict(l=24, r=24, t=54, b=86),
        )
        fig_sc.update_layout(
            legend=dict(
                orientation="h",
                y=-0.22,
                yanchor="top",
                x=0,
                xanchor="left",
                font=dict(color=INK, size=11),
            )
        )
        fig_sc.update_xaxes(title_text="Total Pembayaran (Rp Ribu)")
        fig_sc.update_yaxes(title_text="Berat Paket (kg)")
        st.plotly_chart(fig_sc, use_container_width=True)

    e1, e2 = st.columns(2)
    with e1:
        fig_el = go.Figure()
        fig_el.add_trace(go.Scatter(
            x=km["elbow_k"], y=km["elbow_inertia"], mode="lines+markers",
            line=dict(color=DIGITAL_BLUE, width=2.6),
            marker=dict(size=[11 if k == 3 else 7 for k in km["elbow_k"]], color=[CRIMSON if k == 3 else DIGITAL_BLUE for k in km["elbow_k"]]),
            name="Inertia (WCSS)",
        ))
        fig_el.add_vline(x=3, line_dash="dash", line_color=CRIMSON, annotation_text="K = 3 Optimal", annotation_font_color=CRIMSON)
        style_plotly(fig_el, title="Kurva Elbow Method (K = 1 s.d. 10)", height=335, show_legend=False)
        fig_el.update_xaxes(title_text="Jumlah Cluster (K)")
        fig_el.update_yaxes(title_text="Inertia (WCSS)")
        st.plotly_chart(fig_el, use_container_width=True)

    with e2:
        fig_pie = go.Figure(go.Pie(
            labels=[p["name"] for p in km["profiles"]],
            values=[p["count"] for p in km["profiles"]],
            hole=0.52,
            marker_colors=[TEAL, AMBER, NAVY],
            textinfo="percent+label",
            textfont=dict(color=INK),
        ))
        style_plotly(fig_pie, title="Distribusi 3 Segmen Profil Transaksi", height=335, show_legend=False)
        st.plotly_chart(fig_pie, use_container_width=True)

# =========================================================================
# TAB 4: MODUL 3 — PREDIKSI PENJUALAN MINGGUAN (XGBOOST)
# =========================================================================
with tabs[3]:
    st.subheader("📦 Modul 3 — Peramalan Permintaan Mingguan & Rekomendasi Restok (XGBoost)")
    fm = fc["metrics"]
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        render_kpi_card("Koefisien R²", f"{fm['r2']}", "Split kronologis 80:20", "blue")
    with f2:
        render_kpi_card("MAE Panel", f"{fm['mae']} unit", "Per minggu / kategori", "teal")
    with f3:
        render_kpi_card("RMSE", f"{fm['rmse']} unit", "Transformasi log1p", "dark")
    with f4:
        render_kpi_card("Observasi Uji", f"{fm['n_test']}", f"Data latih: {fm['n_train']} obs.", "red")
    st.caption(fc["model_note"])

    cat_options = ["Semua Top-10 (Agregat)"] + list(fc["categories"].keys())
    sel_cat = st.selectbox("Pilih Kategori Produk untuk Dianalisis & Diramalkan:", cat_options)

    test_dates = fc["test_dates"]
    fut_dates = fc["future_dates"]

    if sel_cat == "Semua Top-10 (Agregat)":
        act_arr = np.sum([v["actual"] for v in fc["categories"].values()], axis=0).tolist()
        prd_arr = np.round(np.sum([v["pred"] for v in fc["categories"].values()], axis=0), 1).tolist()
        fut_arr = np.round(np.sum([v["future_4w"] for v in fc["categories"].values()], axis=0), 1).tolist()
    else:
        cinfo = fc["categories"][sel_cat]
        act_arr, prd_arr, fut_arr = cinfo["actual"], cinfo["pred"], cinfo["future_4w"]

    rc1, rc2, rc3 = st.columns([1, 1, 1.2])
    with rc1:
        safety_pct = st.slider("Buffer Safety Stock (%)", 5, 40, 15, step=5)
    with rc2:
        promo_on = st.toggle("Aktifkan Penyesuaian Promo Tanggal Kembar (+13% Mingguan)", value=False)
    adj_mult = 1.13 if promo_on else 1.0
    fut_adj = [round(v * adj_mult, 1) for v in fut_arr]
    total_4w = sum(fut_adj)
    rec_restock = int(math.ceil(total_4w * (1 + safety_pct / 100.0)))
    with rc3:
        st.markdown(
            f'<div class="card card-accent-red"><div class="kpi-label">REKOMENDASI RESTOK 4 MINGGU (DES 2025)</div>'
            f'<div class="kpi-val">{rec_restock:,} unit</div>'
            f'<div class="kpi-sub">Prediksi dasar: {total_4w:.1f} unit + Safety Stock {safety_pct}%</div></div>',
            unsafe_allow_html=True,
        )

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=test_dates, y=act_arr, mode="lines+markers", name="Penjualan Aktual (Data Uji)",
        line=dict(color=NAVY, width=2.6), marker=dict(size=6),
    ))
    fig_fc.add_trace(go.Scatter(
        x=test_dates, y=prd_arr, mode="lines+markers", name="Prediksi Model (Data Uji)",
        line=dict(color=TEAL, width=2.2, dash="dash"), marker=dict(size=5),
    ))
    fig_fc.add_trace(go.Scatter(
        x=[test_dates[-1]] + fut_dates, y=[prd_arr[-1]] + fut_adj, mode="lines+markers",
        name="Proyeksi Rekursif 4 Minggu (Des 2025)",
        line=dict(color=CRIMSON, width=2.8), marker=dict(size=8, symbol="diamond"),
    ))
    style_plotly(fig_fc, title=f"Aktual vs Prediksi & Proyeksi 4 Minggu — {sel_cat}", height=395)
    fig_fc.update_xaxes(title_text="Minggu")
    fig_fc.update_yaxes(title_text="Unit Terjual / Minggu")
    st.plotly_chart(fig_fc, use_container_width=True)

    fc_l, fc_r = st.columns([1.15, 1])
    with fc_l:
        tbl_fut = pd.DataFrame({
            "Minggu Proyeksi": fut_dates,
            "Prediksi Dasar (Unit)": fut_arr,
            "Setelah Promo (Unit)": fut_adj,
            f"Target Restok (+{safety_pct}%)": [int(math.ceil(v * (1 + safety_pct / 100.0))) for v in fut_adj],
        })
        st.markdown("#### Rincian Jadwal Restok Mingguan")
        st.dataframe(tbl_fut, use_container_width=True, hide_index=True)

    with fc_r:
        fimps = fc["feature_importance"][::-1]
        fig_fimp = go.Figure(go.Bar(
            x=[i["val"] for i in fimps], y=[i["name"] for i in fimps], orientation="h",
            marker_color=DIGITAL_BLUE, text=[f"{i['val']}%" for i in fimps], textposition="outside",
            textfont=dict(color=INK),
        ))
        style_plotly(
            fig_fimp,
            title="Top 6 Fitur Pendorong Prediksi Penjualan",
            height=315,
            margin=dict(l=20, r=48, t=48, b=24),
            show_legend=False,
        )
        fig_fimp.update_xaxes(range=[0, max(i["val"] for i in fimps) * 1.25])
        st.plotly_chart(fig_fimp, use_container_width=True)

# =========================================================================
# TAB 5: AUDIT DATA & ARSITEKTUR KOLABORASI AKADEMIK–INDUSTRI
# =========================================================================
with tabs[4]:
    st.subheader("🏗️ Audit Kualitas Data & Arsitektur Kolaborasi Akademik–Industri")
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            <div class="card card-accent-blue">
                <h4>4 Pilar Pra-Pemrosesan Data Riil (Standar Akademik)</h4>
                <ul>
                    <li><b>Seleksi Ketat Dataset:</b> Menggunakan 24 file transaksi riil <i>Indonesia E-Commerce Sales & Shipping 2023–2025</i> (26.258 baris item, 20.848 pesanan).</li>
                    <li><b>Pemulihan Tanggal:</b> Menyelamatkan 1.980 tanggal kosong (Des 2024 & Jul 2025) melalui atribut <code>Waktu Pengiriman Diatur</code>.</li>
                    <li><b>Keamanan Privasi (PII):</b> Membuang total 32 kolom mentah tambahan yang bocor pada <code>SeptemberSales2024_public.xlsx</code>.</li>
                    <li><b>Anti-Data Leakage & Outlier:</b> Menghapus atribut nol-pasca-batal pada Random Forest serta menerapkan transformasi <code>log1p</code> untuk meredam pembelian grosir hingga 256 unit.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="card card-accent-teal">
                <h4>Arsitektur Integrasi 3 Model (Implementasi Industri)</h4>
                <ol>
                    <li><b>Data & Training Pipeline (<code>src/train_models.py</code>):</b> Memuat 24 file Excel + CSV bersih dari <code>Dataset_PHKM</code>, melatih Random Forest, K-Means, dan XGBoost secara terpadu.</li>
                    <li><b>Penyimpanan Artefak (<code>models/</code> & <code>data/</code>):</b> Menyimpan model produksi (<code>.joblib</code>) dan ringkasan analitik JSON/JS.</li>
                    <li><b>Decision Support Dashboard (<code>app.py</code> & <code>web_static/</code>):</b> Menyajikan simulasi risiko batal, pemetaan segmen keranjang, dan rekomendasi restok mingguan siap pakai.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Spesifikasi 3 Modul Analitik & Nilai Tambah Industri")
    modules_df = pd.DataFrame([
        {
            "Modul Sistem": "Modul 1 — Klasifikasi Risiko Pembatalan",
            "Algoritma Utama": "Random Forest (200 Trees, Balanced, Anti-Leakage)",
            "Metrik Validasi": f"ROC-AUC {rf['metrics_benchmark']['roc_auc']} • Recall {rf['metrics_benchmark']['recall']}% • Acc {rf['metrics_benchmark']['accuracy']}%",
            "Dampak Industri": "Peringatan dini pra-kemas & prioritas konfirmasi pesanan berisiko batal",
        },
        {
            "Modul Sistem": "Modul 2 — Segmentasi Profil Transaksi",
            "Algoritma Utama": "K-Means Clustering (K=3, log1p + StandardScaler)",
            "Metrik Validasi": f"Silhouette Score {km['silhouette_k3']} (n = {km['n_samples']:,} pesanan selesai)",
            "Dampak Industri": "Personalisasi voucher upselling, paket bundling lintas kategori, & harga grosir",
        },
        {
            "Modul Sistem": "Modul 3 — Peramalan Penjualan Mingguan",
            "Algoritma Utama": fc["model_note"].replace("Model Aktif: ", ""),
            "Metrik Validasi": f"R² {fc['metrics']['r2']} • MAE {fc['metrics']['mae']} unit • RMSE {fc['metrics']['rmse']} unit",
            "Dampak Industri": "Perencanaan restok 4 minggu + buffer safety stock & antisipasi tanggal kembar",
        },
    ])
    st.dataframe(modules_df, use_container_width=True, hide_index=True)

    st.caption(f"{EVENT_NAME} • {INSTITUTION} • Tema: {EVENT_THEME}")
