"""
DataSense — Online Business Data Analysis Tool
Free to use. Powered by Google Gemini (bring your own free key).
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="DataSense",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from modules.ingestor import ingest
from modules.cleaner import clean
from modules.reshaper import detect_and_reshape
from modules.profiler import profile_dataframe, build_data_context
from modules.intelligence import run_business_intelligence
from modules.reporter import generate_pdf
from modules.chat_engine import answer_question

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', Arial, sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.stApp { background-color: #F8FAFC; }

.brand-bar {
    background: linear-gradient(135deg, #1E293B 0%, #2563EB 100%);
    padding: 16px 28px; border-radius: 12px; margin-bottom: 20px;
    display: flex; align-items: center; justify-content: space-between;
}
.brand-title { color: white; font-size: 24px; font-weight: 700; margin: 0; }
.brand-sub   { color: #94A3B8; font-size: 11px; margin: 2px 0 0 0; }
.brand-badge { background: rgba(255,255,255,0.1); color: #94A3B8; font-size: 10px;
               padding: 4px 10px; border-radius: 20px; border: 1px solid rgba(255,255,255,0.15); }

.metric-tile {
    background: white; border-radius: 10px; padding: 14px 18px;
    border-left: 4px solid #2563EB;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06); margin-bottom: 10px;
}
.metric-label { font-size: 10px; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; }
.metric-value { font-size: 20px; font-weight: 700; color: #1E293B; }

.headline-box {
    background: #EFF6FF; border-left: 5px solid #2563EB;
    border-radius: 8px; padding: 16px 20px; margin-bottom: 16px;
    font-size: 15px; font-weight: 600; color: #1E293B; line-height: 1.6;
}
.finding-card {
    background: white; border-radius: 8px; padding: 13px 16px;
    margin-bottom: 9px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    font-size: 14px; color: #1E293B; line-height: 1.6;
    border-left: 3px solid #2563EB;
}
.finding-num {
    display: inline-block; background: #2563EB; color: white;
    font-size: 10px; font-weight: 700; padding: 1px 7px;
    border-radius: 10px; margin-right: 8px;
}
.rec-card {
    background: white; border-radius: 8px; padding: 13px 16px;
    margin-bottom: 9px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    font-size: 14px; color: #1E293B; line-height: 1.6;
}
.badge-h { display:inline-block; background:#FEE2E2; color:#DC2626; font-size:9px; font-weight:700; padding:2px 8px; border-radius:20px; margin-right:8px; }
.badge-m { display:inline-block; background:#FEF3C7; color:#D97706; font-size:9px; font-weight:700; padding:2px 8px; border-radius:20px; margin-right:8px; }
.badge-l { display:inline-block; background:#DCFCE7; color:#16A34A; font-size:9px; font-weight:700; padding:2px 8px; border-radius:20px; margin-right:8px; }
.section-title {
    font-size: 16px; font-weight: 700; color: #1E293B;
    border-bottom: 2px solid #2563EB; padding-bottom: 5px; margin: 20px 0 12px 0;
}
.detected-pill {
    display: inline-block; background: #EFF6FF; color: #1D4ED8;
    font-size: 10px; padding: 2px 9px; border-radius: 20px;
    margin: 2px 3px; border: 1px solid #BFDBFE;
}
.api-box {
    background: #FFFBEB; border: 1px solid #FDE68A; border-radius: 10px;
    padding: 14px 18px; margin-bottom: 16px;
}
.api-box-ai {
    background: #F0FDF4; border: 1px solid #BBF7D0; border-radius: 10px;
    padding: 14px 18px; margin-bottom: 16px;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="brand-bar">
  <div>
    <p class="brand-title">📊 DataSense</p>
    <p class="brand-sub">Free · Online · Upload any data file and get instant business insights</p>
  </div>
  <span class="brand-badge">Powered by Google Gemini</span>
</div>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_file" not in st.session_state:
    st.session_state.last_file = ""
if "pending_q" not in st.session_state:
    st.session_state.pending_q = ""
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

# ── Helpers ───────────────────────────────────────────────────────────────────
def _fmt(val) -> str:
    try:
        v = float(val)
    except Exception:
        return str(val)
    if abs(v) >= 1e7:  return f"{v/1e7:.2f} Cr"
    if abs(v) >= 1e5:  return f"{v/1e5:.2f} L"
    if abs(v) >= 1e3:  return f"{v:,.0f}"
    return f"{v:.2f}"


def _build_charts(df, profile):
    charts = []
    main_metric = profile.get("main_metric")
    dims = [d for d in profile.get("dimensions", []) if d in df.columns]
    date_col = profile.get("date_col")
    COLOURS = ["#2563EB","#16A34A","#DC2626","#D97706","#7C3AED","#0891B2","#DB2777","#EA580C"]
    LAYOUT = dict(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                  font=dict(family="Inter, Arial, sans-serif", color="#334155"),
                  height=400, margin=dict(l=50,r=30,t=50,b=50))
    if not main_metric or main_metric not in df.columns:
        return charts
    metric_label = str(main_metric).replace("_"," ").title()

    # Bar charts by dimension
    for dim in dims[:4]:
        try:
            if not (2 <= df[dim].nunique() <= 30): continue
            g = df.groupby(dim)[main_metric].sum().sort_values(ascending=False).head(15)
            fig = go.Figure(go.Bar(x=g.index.astype(str).tolist(), y=g.values.tolist(),
                                   marker_color=COLOURS[0], opacity=0.85))
            fig.update_layout(**LAYOUT, title=f"{metric_label} by {str(dim).replace('_',' ').title()}")
            charts.append({"title": f"{metric_label} by {dim}", "figure": fig,
                           "insight": f"Top: {g.index[0]} ({g.iloc[0]:,.0f})", "category": "Bar Chart"})
        except Exception: continue

    # Time series
    if date_col and date_col in df.columns:
        try:
            df_t = df[[date_col, main_metric]].copy()
            df_t[date_col] = pd.to_datetime(df_t[date_col], errors="coerce")
            df_t = df_t.dropna().sort_values(date_col)
            df_t["_p"] = df_t[date_col].dt.to_period("M").astype(str)
            monthly = df_t.groupby("_p")[main_metric].sum()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=monthly.index.tolist(), y=monthly.values.tolist(),
                                     mode="lines+markers", line=dict(color=COLOURS[0],width=2.5),
                                     marker=dict(size=5), name=metric_label))
            if len(monthly) >= 3:
                x_num = list(range(len(monthly)))
                coeffs = np.polyfit(x_num, monthly.values, 1)
                trend = np.polyval(coeffs, x_num)
                fig.add_trace(go.Scatter(x=monthly.index.tolist(), y=trend.tolist(), mode="lines",
                                         line=dict(color=COLOURS[2],width=1.5,dash="dash"), name="Trend"))
            fig.update_layout(**LAYOUT, title=f"Monthly {metric_label} Trend")
            charts.append({"title": f"Monthly Trend", "figure": fig,
                           "insight": f"Best: {monthly.idxmax()} ({monthly.max():,.0f})", "category": "Trend"})
        except Exception: pass

    # Pie charts
    for dim in dims[:3]:
        try:
            if not (2 <= df[dim].nunique() <= 8): continue
            g = df.groupby(dim)[main_metric].sum().sort_values(ascending=False)
            fig = go.Figure(go.Pie(labels=g.index.astype(str).tolist(), values=g.values.tolist(),
                                   textinfo="label+percent", marker=dict(colors=COLOURS[:len(g)]), hole=0.3))
            fig.update_layout(**LAYOUT, title=f"{metric_label} Share by {str(dim).replace('_',' ').title()}")
            charts.append({"title": f"{dim} share", "figure": fig, "insight": "", "category": "Composition"})
        except Exception: continue

    # Distribution
    try:
        fig = px.histogram(df, x=main_metric, nbins=40, color_discrete_sequence=[COLOURS[0]],
                           title=f"Distribution of {metric_label}", opacity=0.8)
        fig.update_layout(**LAYOUT)
        charts.append({"title": "Distribution", "figure": fig,
                       "insight": f"Average: {df[main_metric].mean():,.2f}", "category": "Distribution"})
    except Exception: pass

    return charts


# ── Pipeline ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_pipeline(file_bytes: bytes, filename: str):
    ingestion = ingest(file_bytes, filename)
    df_raw = ingestion["df"]
    clean_result = clean(df_raw)
    df_wide = clean_result["df"]
    df_clean, was_reshaped, _, _ = detect_and_reshape(df_wide)
    if not was_reshaped:
        df_clean = df_wide
    profile = profile_dataframe(df_clean)
    intelligence = run_business_intelligence(df_clean, profile)
    intelligence["profile"] = profile
    return ingestion, clean_result, df_clean, profile, intelligence


# ── Layout ────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 2], gap="large")

with left_col:
    # ── API Key ───────────────────────────────────────────────────────────────
    if not st.session_state.api_key:
        st.markdown('<p class="section-title">🔑 Gemini API Key</p>', unsafe_allow_html=True)
        st.markdown("""
<div class="api-box">
    <strong>Get your free key in 2 minutes:</strong><br>
    1. Go to <a href="https://aistudio.google.com/apikey" target="_blank">aistudio.google.com/apikey</a><br>
    2. Click <strong>Create API key</strong><br>
    3. Copy and paste it below
</div>
""", unsafe_allow_html=True)
        with st.form("api_form"):
            key_input = st.text_input("Paste your Gemini API key",
                                      type="password",
                                      placeholder="AIza...",
                                      label_visibility="collapsed")
            if st.form_submit_button("Save Key →", type="primary", use_container_width=True):
                if key_input.strip():
                    st.session_state.api_key = key_input.strip()
                    st.rerun()
        st.caption("Your key is stored only in this browser session. It is never saved or shared.")
        st.markdown("---")
        st.info("The app works without a key too — AI-powered answers require one.")
    else:
        st.markdown("""
<div class="api-box-ai">
    🤖 <strong>AI-Powered Mode Active</strong><br>
    <span style="font-size:12px;color:#166534">Gemini API connected — ask anything about your data</span>
</div>
""", unsafe_allow_html=True)
        if st.button("🔄 Change API Key", use_container_width=True):
            st.session_state.api_key = ""
            st.rerun()

    # ── Upload ────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">📂 Upload Data File</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        label="Upload",
        type=["csv","tsv","txt","xlsx","xls","xlsm","json","pdf","png","jpg","jpeg","bmp","tiff","webp"],
        label_visibility="collapsed",
    )

    # ── Chat ──────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">💬 Ask About Your Data</p>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown('<div style="text-align:center;padding:20px;color:#94A3B8;font-size:13px">Upload a file to start asking questions</div>', unsafe_allow_html=True)
    else:
        if st.session_state.last_file != uploaded_file.name:
            st.session_state.chat_history = []
            st.session_state.last_file = uploaded_file.name

        if not st.session_state.chat_history:
            st.caption("Quick questions:")
            sc = st.columns(2)
            suggestions = ["Who are the top 5 performers?", "Show monthly trend",
                           "Compare all categories", "What is the total?"]
            for i, s in enumerate(suggestions):
                with sc[i % 2]:
                    if st.button(s, key=f"sq_{i}", use_container_width=True):
                        st.session_state.pending_q = s
                        st.rerun()

        with st.form("chat_form", clear_on_submit=True):
            q_input = st.text_input("Question",
                                    placeholder="e.g. Who are my top 3 outlets by sales?",
                                    label_visibility="collapsed")
            ask_btn = st.form_submit_button("Ask →", type="primary", use_container_width=True)

        if st.session_state.pending_q:
            q_input = st.session_state.pending_q
            ask_btn = True
            st.session_state.pending_q = ""

        if ask_btn and q_input.strip():
            st.session_state._queued_q = q_input.strip()

        # Conversation display
        for turn in st.session_state.chat_history:
            st.markdown(f"""
<div style="background:#2563EB;color:white;border-radius:10px 10px 2px 10px;
            padding:10px 14px;margin:8px 0 4px 60px;font-size:13px">{turn['user']}</div>
""", unsafe_allow_html=True)
            st.markdown(turn["assistant"])

        if st.session_state.chat_history:
            if st.button("🗑️ Clear chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()


# ── Load data ─────────────────────────────────────────────────────────────────
if uploaded_file is None:
    with right_col:
        st.markdown('<p class="section-title">📊 Analysis</p>', unsafe_allow_html=True)
        st.info("Upload a data file on the left to see your business analysis here.")
    st.stop()

file_bytes = uploaded_file.read()
filename = uploaded_file.name

with right_col:
    with st.spinner("Analysing your data..."):
        try:
            ingestion, clean_result, df, profile, intel = run_pipeline(file_bytes, filename)
        except Exception as e:
            st.error(f"Could not read file: {e}")
            st.stop()

# ── Answer queued question ────────────────────────────────────────────────────
queued = st.session_state.pop("_queued_q", None)
if queued:
    with st.spinner("Thinking..."):
        ans = answer_question(queued, df, profile, st.session_state.chat_history,
                              st.session_state.api_key)
    st.session_state.chat_history.append({"user": queued, "assistant": ans})
    st.rerun()

# ── Right column ──────────────────────────────────────────────────────────────
with right_col:
    num_cols_count = len([c for c in df.columns if not str(c).startswith('_') and pd.api.types.is_numeric_dtype(df[c])])
    cat_cols_count = len([c for c in df.columns if not str(c).startswith('_') and not pd.api.types.is_numeric_dtype(df[c])])
    total_cols_count = len([c for c in df.columns if not str(c).startswith('_')])

    st.markdown(f'<p class="section-title">📋 {filename}</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col_ui, label, value, colour in [
        (c1, "Records",    f"{len(df):,}",          "#2563EB"),
        (c2, "Fields",     str(total_cols_count),   "#16A34A"),
        (c3, "Numeric",    str(num_cols_count),     "#7C3AED"),
        (c4, "Categories", str(cat_cols_count),     "#D97706"),
    ]:
        with col_ui:
            st.markdown(f"""<div class="metric-tile" style="border-left-color:{colour}">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>""", unsafe_allow_html=True)

    detected = intel.get("detected_columns", [])
    if detected:
        pills = " ".join(f'<span class="detected-pill">📌 {d}</span>' for d in detected)
        st.markdown(pills, unsafe_allow_html=True)
        st.markdown("")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_insights, tab_actions, tab_charts, tab_detail, tab_data, tab_export = st.tabs([
        "💡 Insights", "✅ Actions", "📈 Charts", "📊 Detail", "🗃️ Data", "📄 Export"
    ])

    with tab_insights:
        headline = intel.get("headline", "")
        if headline:
            st.markdown(f'<div class="headline-box">📌 {headline}</div>', unsafe_allow_html=True)
        st.markdown('<p class="section-title">What the Data Shows</p>', unsafe_allow_html=True)
        for i, finding in enumerate(intel.get("findings", []), 1):
            st.markdown(f'<div class="finding-card"><span class="finding-num">{i}</span>{finding}</div>',
                        unsafe_allow_html=True)

    with tab_actions:
        st.markdown('<p class="section-title">What You Should Do</p>', unsafe_allow_html=True)
        st.caption("Ranked by priority based on what the data reveals.")
        for rec in intel.get("recommendations", []):
            text = str(rec)
            if "[HIGH]" in text.upper():
                badge, border = '<span class="badge-h">HIGH</span>', "#DC2626"
            elif "[MEDIUM]" in text.upper():
                badge, border = '<span class="badge-m">MEDIUM</span>', "#D97706"
            else:
                badge, border = '<span class="badge-l">LOW</span>', "#16A34A"
            clean_text = re.sub(r'\[(HIGH|MEDIUM|LOW)\]', '', text, flags=re.IGNORECASE).strip().lstrip("0123456789. ")
            st.markdown(f'<div class="rec-card" style="border-left:3px solid {border}">{badge}{clean_text}</div>',
                        unsafe_allow_html=True)

    with tab_charts:
        with st.spinner("Building charts..."):
            try:
                charts = _build_charts(df, profile)[:20]
            except Exception:
                charts = []
        if not charts:
            st.info("Not enough data to generate charts.")
        else:
            categories = list(dict.fromkeys(c["category"] for c in charts))
            selected_cat = st.selectbox("Filter:", ["All"] + categories)
            filtered = charts if selected_cat == "All" else [c for c in charts if c["category"] == selected_cat]
            for i in range(0, len(filtered), 2):
                cols = st.columns(2)
                for j, chart in enumerate(filtered[i:i+2]):
                    with cols[j]:
                        if chart.get("insight"):
                            st.caption(chart["insight"])
                        st.plotly_chart(chart["figure"], use_container_width=True, key=f"ch_{i}_{j}")

    with tab_detail:
        num_metric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                           if not str(c).startswith('_') and profile.get("col_roles",{}).get(c) != 'id']
        dim_cols = profile.get("dimensions", [])
        if num_metric_cols:
            st.markdown("#### Numeric Columns Summary")
            rows = []
            for col in num_metric_cols:
                s = df[col].dropna()
                rows.append({"Column": str(col), "Total": f"{s.sum():,.0f}",
                             "Average": f"{s.mean():,.2f}", "Median": f"{s.median():,.2f}",
                             "Min": f"{s.min():,.2f}", "Max": f"{s.max():,.2f}", "Records": f"{len(s):,}"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if dim_cols:
            st.markdown("#### Category Breakdowns")
            main_metric = profile.get("main_metric")
            for col in dim_cols[:8]:
                if col not in df.columns: continue
                with st.expander(f"{col} — {df[col].nunique()} unique values"):
                    if main_metric and main_metric in df.columns:
                        g = df.groupby(col)[main_metric].sum().sort_values(ascending=False)
                        total = g.sum()
                        for val, count in g.head(10).items():
                            pct = count/total*100 if total > 0 else 0
                            st.markdown(f"**{val}** — {_fmt(count)} ({pct:.1f}%)")
                    else:
                        vc = df[col].value_counts().head(10)
                        total = vc.sum()
                        for val, count in vc.items():
                            st.markdown(f"**{val}** — {count:,} records ({count/total*100:.1f}%)")

    with tab_data:
        display_cols = [c for c in df.columns if not str(c).startswith("_")]
        st.markdown(f"**{len(df):,} rows × {len(display_cols)} columns**")
        st.dataframe(df[display_cols], use_container_width=True, height=450)
        csv_bytes = df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download as CSV", data=csv_bytes,
                           file_name=f"datasense_{filename.rsplit('.',1)[0]}.csv", mime="text/csv")

    with tab_export:
        st.markdown("#### Export PDF Report")
        include_charts = st.checkbox("Include charts in PDF", value=True)
        if st.button("🖨️ Generate PDF", type="primary", use_container_width=True):
            with st.spinner("Building PDF..."):
                try:
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        out_path = tmp.name
                    summary_for_pdf = {
                        "executive_summary": intel.get("headline", ""),
                        "key_observations": intel.get("findings", []),
                        "data_quality": "Data was automatically cleaned before analysis.",
                        "suggestions": intel.get("recommendations", []),
                        "further_investigation": [
                            "Compare findings against targets or benchmarks not in this dataset.",
                            "Drill into bottom-performing segments to find root causes.",
                        ],
                        "ai_powered": bool(st.session_state.api_key),
                    }
                    analysis_for_pdf = {
                        "overview": {"rows": len(df), "columns": total_cols_count,
                                     "numeric_columns": num_cols_count, "categorical_columns": cat_cols_count,
                                     "missing_pct": "N/A"},
                        "numeric_analysis": {
                            c: {"mean": float(df[c].mean()), "median": float(df[c].median()),
                                "std": float(df[c].std()), "min": float(df[c].min()),
                                "max": float(df[c].max()), "count": int(df[c].count()),
                                "distribution": "", "variability": ""}
                            for c in df.select_dtypes(include=[np.number]).columns
                            if not str(c).startswith('_')
                        }
                    }
                    chart_list = charts if include_charts else []
                    generate_pdf(df=df, analysis_results=analysis_for_pdf, summary=summary_for_pdf,
                                 charts=chart_list, clean_report=[], filename=filename, output_path=out_path)
                    with open(out_path, "rb") as f:
                        pdf_bytes = f.read()
                    os.unlink(out_path)
                    st.success(f"✅ Report ready ({len(pdf_bytes)//1024} KB)")
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in filename.rsplit(".",1)[0])
                    st.download_button("⬇️ Download PDF", data=pdf_bytes,
                                       file_name=f"DataSense_{safe}_{ts}.pdf",
                                       mime="application/pdf", type="primary", use_container_width=True)
                except Exception as e:
                    st.error(f"PDF failed: {e}")
                    st.info("Uncheck 'Include charts' and try again.")
