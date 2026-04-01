import streamlit as st
import pandas as pd
import base64
import os
import sys
import time
from pathlib import Path
from io import StringIO

sys.path.insert(0, os.path.dirname(__file__))

from agents.data_understanding import understand_data
from agents.analysis_agent import generate_analysis_code, interpret_results, answer_followup
from tools.python_executor import execute_python

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataMind AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    background-color: #f8f9fb !important;
    color: #1a1a2e;
    font-family: 'Inter', sans-serif;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ── HEADER ── */
.dm-header {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 1.8rem;
    border-bottom: 2px solid #e8eaf0;
    padding-bottom: 1rem;
}
.dm-logo {
    font-size: 1.6rem;
    font-weight: 700;
    color: #2563eb;
    letter-spacing: -0.5px;
}
.dm-sub {
    font-size: 0.75rem;
    color: #94a3b8;
    letter-spacing: 0.5px;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e8eaf0;
}
.sidebar-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 4px;
}

/* ── CARDS ── */
.dm-card {
    background: #ffffff;
    border: 1px solid #e8eaf0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.dm-card-accent  { border-left: 4px solid #2563eb; }
.dm-card-orange  { border-left: 4px solid #f97316; }
.dm-card-teal    { border-left: 4px solid #0d9488; }

/* ── METRICS ── */
.dm-metric {
    background: #ffffff;
    border: 1px solid #e8eaf0;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.dm-metric-val {
    font-size: 1.7rem;
    font-weight: 700;
    color: #2563eb;
    line-height: 1;
}
.dm-metric-lbl {
    font-size: 0.65rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 5px;
}

/* ── BUTTONS ── */
.stButton > button {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    color: #374151 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    transition: all 0.15s !important;
    padding: 0.5rem 0.9rem !important;
}
.stButton > button:hover {
    border-color: #2563eb !important;
    color: #2563eb !important;
    background: #eff6ff !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.1) !important;
}

/* ── CHAT BUBBLES ── */
.chat-user {
    background: #eff6ff;
    border: 1px solid #dbeafe;
    border-radius: 12px 12px 2px 12px;
    padding: 0.8rem 1rem;
    margin: 0.6rem 0;
    font-size: 0.85rem;
    color: #1e3a5f;
    max-width: 80%;
    margin-left: auto;
}
.chat-ai {
    background: #ffffff;
    border: 1px solid #e8eaf0;
    border-radius: 12px 12px 12px 2px;
    padding: 0.8rem 1rem;
    margin: 0.6rem 0;
    font-size: 0.85rem;
    color: #374151;
    max-width: 90%;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.chat-label {
    font-size: 0.6rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #94a3b8;
    margin-bottom: 4px;
}

/* ── INSIGHT CHIPS ── */
.insight-chip {
    display: inline-block;
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.65rem;
    color: #64748b;
    margin: 2px;
}

/* ── SECTION TITLES ── */
.dm-section-title {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #94a3b8;
    margin: 1.5rem 0 0.8rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.dm-section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #e8eaf0;
}

/* ── STATUS BADGE ── */
.status-ok {
    display: inline-block;
    background: #ecfdf5;
    color: #059669;
    border: 1px solid #a7f3d0;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.status-err {
    background: #fff7ed;
    color: #ea580c;
    border-color: #fed7aa;
}

/* Tabs */
.stTabs [data-baseweb="tab"] { font-size: 0.78rem; color: #94a3b8; }
.stTabs [aria-selected="true"] { color: #2563eb !important; font-weight: 600; }
.stTabs [data-baseweb="tab-border"] { background-color: #2563eb !important; }
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dm-header">
  <span class="dm-logo">◈ DataMind</span>
  <span class="dm-sub">AI Data Analyst · Powered by DeepSeek</span>
</div>

""", unsafe_allow_html=True)

# ─── Session State ────────────────────────────────────────────────────────────
for key, default in {
    "df": None,
    "understanding": None,
    "filename": None,
    "conversation": [],
    "analysis_history": [],
    "api_key_set": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-label">DeepSeek API Key</div>', unsafe_allow_html=True)
    api_key = st.text_input("", type="password", placeholder="sk-...", label_visibility="collapsed")
    if api_key:
        os.environ["DEEPSEEK_API_KEY"] = api_key
        st.session_state.api_key_set = True
        st.markdown('<span class="status-ok">● connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-err status-ok">● no key</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="sidebar-label">Upload CSV</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("", type=["csv"], label_visibility="collapsed")

    if uploaded and st.session_state.api_key_set:
        df = pd.read_csv(uploaded)
        if st.session_state.filename != uploaded.name:
            st.session_state.df = df
            st.session_state.filename = uploaded.name
            st.session_state.conversation = []
            st.session_state.analysis_history = []
            st.session_state.understanding = None
            st.rerun()

    st.markdown("---")

    # Dataset info
    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown('<div class="sidebar-label">Dataset</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="font-size:0.7rem; color:#555; line-height:1.8;">
        <span style="color:#00ff88">▸</span> {st.session_state.filename}<br>
        <span style="color:#00ff88">▸</span> {df.shape[0]:,} rows<br>
        <span style="color:#00ff88">▸</span> {df.shape[1]} columns<br>
        <span style="color:#00ff88">▸</span> {df.memory_usage(deep=True).sum() / 1024:.1f} KB
        </div>
        """, unsafe_allow_html=True)

        if st.button("↺  Reset session", use_container_width=True):
            for k in ["df", "understanding", "filename", "conversation", "analysis_history"]:
                st.session_state[k] = None if k in ["df", "understanding", "filename"] else []
            st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.6rem; color:#333; line-height:1.8;">
    DATAMIND v1.0<br>
    DeepSeek · Matplotlib<br>
    github.com/yourname/datamind
    </div>
    """, unsafe_allow_html=True)


# ─── Main Content ─────────────────────────────────────────────────────────────

if not st.session_state.api_key_set:
    st.markdown("""
    <div class="dm-card" style="text-align:center; padding:3rem;">
        <div style="font-family:'Syne',sans-serif;font-size:1.2rem;color:#333;margin-bottom:0.5rem;">
            Enter your DeepSeek API key in the sidebar
        </div>
        <div style="font-size:0.7rem;color:#2a2a2a;">
            Get one at platform.deepseek.com
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if st.session_state.df is None:
    st.markdown("""
    <div class="dm-card" style="text-align:center; padding:3rem;">
        <div style="font-size:3rem;margin-bottom:1rem;">⬆</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.1rem;color:#555;margin-bottom:0.5rem;">
            Upload a CSV to begin
        </div>
        <div style="font-size:0.7rem;color:#2a2a2a;">
            Any dataset — sales, finance, HR, marketing, etc.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


df = st.session_state.df

# ─── Step 1: Data Understanding ───────────────────────────────────────────────
if st.session_state.understanding is None:
    with st.spinner("◈ Analyzing dataset structure..."):
        understanding = understand_data(df, st.session_state.filename)
        st.session_state.understanding = understanding
    st.rerun()

understanding = st.session_state.understanding

# ─── Dataset Overview ─────────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown(f"""
    <div class="dm-card dm-card-accent">
        <div style="font-size:0.6rem;color:#00ff88;text-transform:uppercase;letter-spacing:2px;margin-bottom:6px;">
            Domain Detected
        </div>
        <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;margin-bottom:8px;">
            {understanding.get('domain', 'Unknown')}
        </div>
        <div style="font-size:0.78rem;color:#888;line-height:1.6;">
            {understanding.get('description', '')}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"""
        <div class="dm-metric">
            <div class="dm-metric-val">{df.shape[0]:,}</div>
            <div class="dm-metric-lbl">Rows</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="dm-metric">
            <div class="dm-metric-val">{df.shape[1]}</div>
            <div class="dm-metric-lbl">Columns</div>
        </div>
        """, unsafe_allow_html=True)

    null_pct = df.isnull().mean().mean() * 100
    num_cols = len(df.select_dtypes(include="number").columns)
    m3, m4 = st.columns(2)
    with m3:
        st.markdown(f"""
        <div class="dm-metric">
            <div class="dm-metric-val">{num_cols}</div>
            <div class="dm-metric-lbl">Numeric</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="dm-metric">
            <div class="dm-metric-val" style="color:{'#ff6b35' if null_pct > 10 else '#00ff88'}">
                {null_pct:.0f}%
            </div>
            <div class="dm-metric-lbl">Null</div>
        </div>
        """, unsafe_allow_html=True)

# ─── Data Preview ─────────────────────────────────────────────────────────────
with st.expander("▸ Preview data", expanded=False):
    st.dataframe(
        df.head(10),
        use_container_width=True,
        height=260,
    )

# ─── Suggested Analyses ───────────────────────────────────────────────────────
st.markdown('<div class="dm-section-title">Suggested Analyses</div>', unsafe_allow_html=True)

analyses = understanding.get("potential_analyses", [])
cols = st.columns(min(len(analyses), 5))
selected_analysis = None
for i, (col, analysis) in enumerate(zip(cols, analyses)):
    with col:
        emoji = ["📊", "📈", "🔍", "💡", "🎯"][i % 5]
        if st.button(f"{emoji} {analysis}", key=f"analysis_{i}", use_container_width=True):
            selected_analysis = analysis

# Custom analysis input
st.markdown('<div class="dm-section-title">Custom Analysis</div>', unsafe_allow_html=True)
custom_cols = st.columns([4, 1])
with custom_cols[0]:
    custom_input = st.text_input(
        "",
        placeholder="e.g. Show monthly sales trend with moving average...",
        label_visibility="collapsed",
        key="custom_input",
    )
with custom_cols[1]:
    run_custom = st.button("▶ Run", use_container_width=True)

if run_custom and custom_input:
    selected_analysis = custom_input


# ─── Run Analysis ─────────────────────────────────────────────────────────────
def run_analysis(topic: str):
    st.session_state.conversation.append({
        "role": "user",
        "content": topic,
        "type": "analysis_request",
    })

    # Generate code
    with st.spinner(f"◈ Generating analysis: {topic[:60]}..."):
        code = generate_analysis_code(
            df, understanding, topic,
            conversation_history=st.session_state.analysis_history,
        )

    # Execute code with retry
    result = execute_python(code, df)
    attempts = 0
    while result["error"] and attempts < 2:
        attempts += 1
        fix_prompt = f"""This code failed with error:
{result['error']}

Original code:
{code}

Fix the error. Return ONLY corrected Python code."""
        with st.spinner(f"◈ Fixing error (attempt {attempts})..."):
            code = __import__('agents.analysis_agent', fromlist=['generate_analysis_code'])
            from llm.deepseek_client import call_llm
            fixed = call_llm([{"role": "user", "content": fix_prompt}], temperature=0.1)
            fixed = fixed.strip()
            if fixed.startswith("```"):
                lines = fixed.split("\n")
                fixed = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
            result = execute_python(fixed, df)

    # Interpret
    with st.spinner("◈ Generating insights..."):
        interpretation = interpret_results(
            topic,
            result["output"],
            result["error"],
            understanding,
            df.shape,
        )

    # Store in history
    st.session_state.analysis_history.append({
        "topic": topic,
        "findings": interpretation.get("findings", ""),
        "summary": interpretation.get("findings", "")[:150],
    })

    st.session_state.conversation.append({
        "role": "assistant",
        "type": "analysis_result",
        "topic": topic,
        "code": code,
        "output": result["output"],
        "error": result["error"],
        "figures": result["figures"],
        "interpretation": interpretation,
    })


if selected_analysis:
    run_analysis(selected_analysis)
    st.rerun()

# ─── Conversation / Results ───────────────────────────────────────────────────
if st.session_state.conversation:
    st.markdown('<div class="dm-section-title">Analysis Results</div>', unsafe_allow_html=True)

for i, msg in enumerate(st.session_state.conversation):
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="chat-user">
            <div class="chat-label">You</div>
            {msg['content']}
        </div>
        """, unsafe_allow_html=True)

    elif msg["role"] == "assistant" and msg.get("type") == "analysis_result":
        interp = msg.get("interpretation", {})
        figs = msg.get("figures", [])

        # Charts
        if figs:
            fig_cols = st.columns(min(len(figs), 2))
            for j, fig_b64 in enumerate(figs):
                with fig_cols[j % len(fig_cols)]:
                    st.image(base64.b64decode(fig_b64), use_container_width=True)

        # Findings & insights
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown(f"""
            <div class="dm-card dm-card-accent">
                <div style="font-size:0.6rem;color:#00ff88;text-transform:uppercase;letter-spacing:2px;margin-bottom:6px;">
                    Key Findings
                </div>
                <div style="font-size:0.8rem;color:#c0c0c0;line-height:1.7;">
                    {interp.get('findings', 'No findings generated.')}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            insights = interp.get("business_insights", [])
            insights_html = "".join([
                f'<div style="display:flex;gap:8px;margin-bottom:8px;">'
                f'<span style="color:#ff6b35;font-size:0.7rem;margin-top:2px;">▸</span>'
                f'<span style="font-size:0.78rem;color:#c0c0c0;line-height:1.5;">{ins}</span>'
                f'</div>'
                for ins in insights
            ])
            st.markdown(f"""
            <div class="dm-card dm-card-orange">
                <div style="font-size:0.6rem;color:#ff6b35;text-transform:uppercase;letter-spacing:2px;margin-bottom:8px;">
                    Business Insights
                </div>
                {insights_html}
            </div>
            """, unsafe_allow_html=True)

        # Code expander
        if msg.get("code"):
            with st.expander("▸ View generated code", expanded=False):
                st.code(msg["code"], language="python")

        # Risks
        risks = interp.get("risks_or_concerns", "")
        if risks:
            st.markdown(f"""
            <div class="dm-card" style="border-left:3px solid #333;">
                <div style="font-size:0.6rem;color:#444;text-transform:uppercase;letter-spacing:2px;margin-bottom:4px;">
                    Caveats
                </div>
                <div style="font-size:0.75rem;color:#555;">{risks}</div>
            </div>
            """, unsafe_allow_html=True)

        # Follow-up suggestions
        followups = interp.get("follow_up_questions", [])
        if followups:
            st.markdown("""
            <div style="font-size:0.6rem;color:#333;text-transform:uppercase;letter-spacing:2px;margin:0.5rem 0 0.3rem;">
                Suggested follow-ups ↓
            </div>
            """, unsafe_allow_html=True)
            fq_cols = st.columns(len(followups))
            for j, (fq_col, fq) in enumerate(zip(fq_cols, followups)):
                with fq_col:
                    if st.button(fq, key=f"fq_{i}_{j}", use_container_width=True):
                        run_analysis(fq)
                        st.rerun()

    elif msg["role"] == "assistant" and msg.get("type") == "chat_response":
        st.markdown(f"""
        <div class="chat-ai">
            <div class="chat-label">DataMind</div>
            {msg['content']}
        </div>
        """, unsafe_allow_html=True)
        if msg.get("figures"):
            for fig_b64 in msg["figures"]:
                st.image(base64.b64decode(fig_b64), use_container_width=True)

    elif msg["role"] == "error":
        st.markdown(f"""
        <div class="dm-card" style="border-left:3px solid #ff6b35;">
            <span class="status-ok status-err">Error</span>
            <div style="font-size:0.75rem;color:#ff6b35;margin-top:6px;font-family:monospace;">
                {msg['content']}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─── Multi-turn Chat ──────────────────────────────────────────────────────────
if st.session_state.conversation:
    st.markdown('<div class="dm-section-title">Ask a Follow-up</div>', unsafe_allow_html=True)

    chat_input = st.chat_input(
        "Ask anything about your data... e.g. 'Which region drives most revenue?' or 'Show me outliers in sales'"
    )

    if chat_input:
        st.session_state.conversation.append({
            "role": "user",
            "content": chat_input,
            "type": "chat",
        })

        with st.spinner("◈ Thinking..."):
            response = answer_followup(
                chat_input, df, understanding,
                st.session_state.analysis_history,
            )

        if response.startswith("CODE:"):
            code = response[5:].strip()
            result = execute_python(code, df)
            interp = interpret_results(
                chat_input, result["output"], result["error"],
                understanding, df.shape
            )
            st.session_state.analysis_history.append({
                "topic": chat_input,
                "findings": interp.get("findings", ""),
                "summary": interp.get("findings", "")[:150],
            })
            st.session_state.conversation.append({
                "role": "assistant",
                "type": "analysis_result",
                "topic": chat_input,
                "code": code,
                "output": result["output"],
                "error": result["error"],
                "figures": result["figures"],
                "interpretation": interp,
            })
        elif response.startswith("TEXT:"):
            answer = response[5:].strip()
            st.session_state.conversation.append({
                "role": "assistant",
                "type": "chat_response",
                "content": answer,
            })
        else:
            st.session_state.conversation.append({
                "role": "assistant",
                "type": "chat_response",
                "content": response,
            })

        st.rerun()
