"""
Call Transcript Analyzer & Insights Dashboard
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A multi-agent RAG system that analyses diarised customer call transcripts,
detects repeat calls, generates executive summaries, action items, sentiment
classifications, and provides a semantic QA chat over the transcript.

Architecture: Streamlit → LangGraph (StateGraph) → ChromaDB ← HuggingFace Embeddings
LLM Backend : Gemini 1.5-Flash (primary) / Groq llama3-8b-8192 (fallback)
"""

import os
import re
from collections import Counter
from html import escape

import altair as alt
import pandas as pd
import streamlit as st
import config
from ingestion import ingest_transcript
from graph import run_analysis, run_qa

# ── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Call Insights Dashboard",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Injected CSS (Dark glassmorphic premium theme) ────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;800&display=swap');

/* ─── Global ─── */
html, .stApp { background-color:#0d1117; font-family:'Inter',sans-serif; color:#c9d1d9; }
h1,h2,h3,h4  { font-family:'Outfit',sans-serif !important; font-weight:600 !important; color:#ffffff !important; }

/* ─── Gradient Title ─── */
.main-title {
    background:linear-gradient(90deg,#a855f7 0%,#3b82f6 60%,#06b6d4 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    font-size:2.6rem; font-weight:800; margin-bottom:0;
}
.subtitle { color:#8b949e; font-size:1rem; margin-bottom:28px; }

/* ─── Cards ─── */
.card {
    background:rgba(22,27,34,.85); backdrop-filter:blur(12px);
    border:1px solid rgba(240,246,252,.09); border-radius:16px;
    padding:24px; box-shadow:0 8px 32px rgba(0,0,0,.45);
    margin-bottom:22px; transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;
}
.card:hover {
    transform:translateY(-3px);
    border-color:rgba(168,85,247,.35);
    box-shadow:0 14px 42px rgba(168,85,247,.12);
}

/* ─── KPI row ─── */
.kpi-row { display:flex; gap:16px; margin-bottom:22px; flex-wrap:wrap; }
.kpi-box {
    flex:1; min-width:160px;
    background:rgba(33,38,45,.65);
    border:1px solid rgba(240,246,252,.07);
    border-radius:12px; padding:18px 20px;
    transition:border-color .2s,background .2s;
}
.kpi-box:hover { background:rgba(33,38,45,.9); border-color:rgba(59,130,246,.35); }
.kpi-label { font-size:.75rem; color:#8b949e; text-transform:uppercase; letter-spacing:1.4px; }
.kpi-value { font-family:'Outfit',sans-serif; font-size:1.65rem; font-weight:700; margin-top:4px; }
.kpi-tags  { margin-top:10px; line-height:2.2; }

/* ─── Badges ─── */
.badge {
    display:inline-block; padding:4px 11px; border-radius:20px;
    font-size:.75rem; font-weight:600; margin:2px 4px 2px 0;
    background:rgba(168,85,247,.14); color:#d8b4fe;
    border:1px solid rgba(168,85,247,.28);
}
.badge-alert {
    background:rgba(239,68,68,.14); color:#fca5a5;
    border:1px solid rgba(239,68,68,.28);
}
.badge-ok {
    background:rgba(16,185,129,.14); color:#6ee7b7;
    border:1px solid rgba(16,185,129,.28);
}

/* ─── Action items ─── */
.action-item {
    margin:8px 0; padding:10px 14px;
    background:rgba(168,85,247,.08);
    border-left:3px solid #a855f7;
    border-radius:0 8px 8px 0;
    font-size:.93rem; line-height:1.55;
}

/* ─── Sidebar ─── */
[data-testid="stSidebar"] {
    background:#0b0e14 !important;
    border-right:1px solid rgba(240,246,252,.07) !important;
}

/* ─── Chat bubbles ─── */
[data-testid="stChatMessage"] { background:transparent !important; }

/* ─── Welcome cards ─── */
.welcome-step {
    background:rgba(33,38,45,.55); border-radius:12px;
    padding:22px; text-align:center; flex:1; min-width:200px;
    border:1px dashed rgba(168,85,247,.3);
}
.section-label {
    color:#7d8590; font-size:.74rem; font-weight:700;
    letter-spacing:1.5px; text-transform:uppercase; margin-bottom:6px;
}
.panel-title {
    color:#f0f6fc; font-family:'Outfit',sans-serif;
    font-size:1.08rem; font-weight:700; margin-bottom:12px;
}
.chart-card {
    background:rgba(22,27,34,.86);
    border:1px solid rgba(240,246,252,.08);
    border-radius:8px;
    padding:18px;
    margin-bottom:16px;
}
.insight-strip {
    display:grid; grid-template-columns:repeat(3,minmax(0,1fr));
    gap:12px; margin-bottom:16px;
}
.mini-stat {
    background:rgba(33,38,45,.72);
    border:1px solid rgba(240,246,252,.08);
    border-radius:8px; padding:14px 15px;
}
.mini-stat .value {
    color:#f0f6fc; font-family:'Outfit',sans-serif;
    font-size:1.35rem; font-weight:700;
}
.mini-stat .label {
    color:#8b949e; font-size:.72rem; text-transform:uppercase;
    letter-spacing:1px; margin-top:2px;
}
.rag-panel {
    background:rgba(13,17,23,.96);
    border:1px solid rgba(240,246,252,.1);
    border-radius:8px;
    padding:18px;
    position:sticky;
    top:76px;
}
.rag-hint {
    color:#8b949e;
    font-size:.86rem;
    line-height:1.5;
    margin-bottom:12px;
}
div[data-testid="stVerticalBlock"] > div:has(.rag-panel) {
    min-width:310px;
}
@media (max-width: 900px) {
    .insight-strip { grid-template-columns:1fr; }
    .rag-panel { position:relative; top:auto; }
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────
def _sentiment_color(sentiment: str) -> str:
    return {"Positive": "#6ee7b7", "Negative": "#fca5a5"}.get(sentiment, "#93c5fd")


def _parse_turns(text: str):
    turns = []
    for line in text.splitlines():
        match = re.match(r"^\s*([^:]{2,40}):\s*(.+)$", line)
        if not match:
            continue
        speaker = match.group(1).strip()
        utterance = match.group(2).strip()
        words = re.findall(r"\b[\w'-]+\b", utterance)
        turns.append(
            {
                "speaker": speaker,
                "utterance": utterance,
                "words": len(words),
                "chars": len(utterance),
            }
        )
    return turns


def _build_dashboard_data(text: str, sentiment: str, tags: list, action_items: list):
    turns = _parse_turns(text)
    total_words = sum(t["words"] for t in turns) or len(re.findall(r"\b[\w'-]+\b", text))
    speaker_counts = Counter()
    speaker_words = Counter()
    for turn in turns:
        speaker_counts[turn["speaker"]] += 1
        speaker_words[turn["speaker"]] += turn["words"]

    speaker_df = pd.DataFrame(
        [
            {"Speaker": speaker, "Words": words, "Turns": speaker_counts[speaker]}
            for speaker, words in speaker_words.items()
        ]
    )
    if speaker_df.empty:
        speaker_df = pd.DataFrame([{"Speaker": "Transcript", "Words": total_words, "Turns": 1}])

    stages = ["Opening", "Diagnosis", "Resolution"]
    stage_rows = []
    if turns:
        for index, turn in enumerate(turns):
            stage = stages[min(index * 3 // max(len(turns), 1), 2)]
            stage_rows.append({"Stage": stage, "Words": turn["words"], "Turns": 1})
        stage_df = pd.DataFrame(stage_rows).groupby("Stage", as_index=False).sum()
    else:
        stage_df = pd.DataFrame({"Stage": stages, "Words": [1, 1, 1], "Turns": [0, 0, 0]})

    keywords = {
        "Issue": ["issue", "problem", "down", "dropout", "broken", "failed"],
        "Repeat": ["again", "third", "fourth", "repeat", "yesterday", "previous"],
        "Root Cause": ["cause", "diagnostic", "signal", "router", "line", "cabinet"],
        "Escalation": ["priority", "escalate", "dispatch", "technician", "ticket"],
        "Follow-up": ["follow", "email", "appointment", "monitor", "schedule"],
    }
    lowered = text.lower()
    keyword_df = pd.DataFrame(
        {
            "Signal": name,
            "Mentions": sum(len(re.findall(rf"\b{re.escape(word)}\b", lowered)) for word in words),
        }
        for name, words in keywords.items()
    )

    sentiment_df = pd.DataFrame(
        [
            {"Sentiment": "Positive", "Score": 82 if sentiment == "Positive" else 10},
            {"Sentiment": "Neutral", "Score": 72 if sentiment == "Neutral" else 12},
            {"Sentiment": "Negative", "Score": 82 if sentiment == "Negative" else 10},
        ]
    )

    action_labels = ["Committed", "Needs Follow-up", "Informational"]
    action_df = pd.DataFrame(
        {
            "Type": action_labels,
            "Items": [
                max(1, sum("schedule" in item.lower() or "book" in item.lower() for item in action_items)),
                max(1, sum("follow" in item.lower() or "monitor" in item.lower() for item in action_items)),
                max(1, max(len(action_items), 1) - 1),
            ],
        }
    )

    tag_df = pd.DataFrame({"Tag": tags or ["Uncategorised"], "Count": [1] * max(len(tags), 1)})

    return {
        "turns": turns,
        "total_words": total_words,
        "speaker_df": speaker_df,
        "stage_df": stage_df,
        "keyword_df": keyword_df,
        "sentiment_df": sentiment_df,
        "action_df": action_df,
        "tag_df": tag_df,
    }


def _base_chart(chart):
    return chart.configure_view(strokeOpacity=0).configure_axis(
        labelColor="#8b949e",
        titleColor="#8b949e",
        gridColor="rgba(240,246,252,.08)",
        domainColor="rgba(240,246,252,.14)",
    ).configure_legend(
        labelColor="#c9d1d9",
        titleColor="#8b949e",
        orient="bottom",
    )


def _ask_rag(question: str, active_name: str):
    if not question.strip():
        return
    st.session_state["chat_history"].append({"role": "user", "text": question})
    with st.spinner("Retrieving context and generating answer..."):
        try:
            qa_result = run_qa(question, active_name)
            answer = qa_result.get("response", "No answer generated.")
            st.session_state["chat_history"].append({"role": "assistant", "text": answer})
        except Exception as e:
            st.session_state["chat_history"].append(
                {"role": "assistant", "text": f"Error: {e}"}
            )


def _ensure_demo_transcript():
    """Write the built-in demo transcript if it does not exist yet."""
    demo_path = os.path.join(config.TRANSCRIPTS_DIR, "demo_repeat_call.txt")
    if not os.path.exists(demo_path):
        content = """Agent: Thank you for calling TechSphere support. My name is Alex. How can I help you today?
Customer: Hi Alex, I'm calling because my internet connection is down again. This is the third time I'm calling this week, and it's extremely frustrating.
Agent: I'm very sorry to hear that. I understand how disruptive that must be. Let me check your account details. Could you please confirm your account number?
Customer: Sure, it's TS-982734.
Agent: Thank you. I see here that a ticket was opened yesterday for a line issue, and the agent marked it as resolved. Are you still experiencing dropouts?
Customer: Yes! It worked for about two hours after I hung up yesterday, and then it died again. I'm running a business from home and I can't keep losing connection. I need this fixed permanently.
Agent: I completely understand. Looking at the diagnostics, there seems to be an unstable signal coming from the external street cabinet, not your router. The previous agent only restarted your router remotely, which was a temporary fix. We need to dispatch a technician to repair the line card at the cabinet.
Customer: Okay, when can a technician come out? I don't want to call a fourth time.
Agent: I can schedule a technician for tomorrow morning between 8 AM and 12 PM. I will also flag this ticket as a 'High Priority Repeat Issue' so the dispatch team monitors it closely.
Customer: Alright, please do that. Tomorrow morning works.
Agent: I've booked the appointment and sent the details to your email. I will also follow up with you tomorrow afternoon to ensure everything is resolved.
Customer: Thanks, Alex. I appreciate you finding the real cause this time.
Agent: You're welcome. Thank you for your patience, and have a good day."""
        with open(demo_path, "w", encoding="utf-8") as f:
            f.write(content)
    return demo_path


def _load_demo():
    """Ingest the demo transcript and set it as active."""
    demo_path = _ensure_demo_transcript()
    ingest_transcript(demo_path)
    st.session_state["active_transcript"] = "demo_repeat_call.txt"
    st.session_state["analysis_results"] = {}
    st.session_state["chat_history"] = []


def _ingest_file(path: str, name: str):
    try:
        ingest_transcript(path)
        st.session_state["active_transcript"] = name
        st.session_state["analysis_results"] = {}
        st.session_state["chat_history"] = []
        return True
    except Exception as e:
        st.sidebar.error(f"Ingestion failed: {e}")
        return False


# ── Session state init ────────────────────────────────────────────────────────
_ensure_demo_transcript()

for _key, _default in [
    ("active_transcript", ""),
    ("analysis_results", {}),
    ("chat_history", []),
    ("api_error", ""),
]:
    if _key not in st.session_state:
        st.session_state[_key] = _default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Dashboard Config")
    st.markdown("---")

    # --- API Keys ---
    st.subheader("🔑 API Keys")
    env_gemini = os.getenv("GEMINI_API_KEY", "")
    env_groq   = os.getenv("GROQ_API_KEY", "")

    if env_gemini:
        st.success("✅ Gemini key loaded from `.env`")
    else:
        st.text_input(
            "Gemini API Key",
            type="password",
            key="GEMINI_API_KEY",
            placeholder="AIza...",
            help="Get a free key at aistudio.google.com",
        )

    if env_groq:
        st.success("✅ Groq key loaded from `.env`")
    else:
        st.text_input(
            "Groq API Key (optional fallback)",
            type="password",
            key="GROQ_API_KEY",
            placeholder="gsk_...",
            help="Get a free key at console.groq.com",
        )

    has_key = bool(config.get_gemini_api_key() or config.get_groq_api_key())

    st.markdown("---")

    # --- Upload ---
    st.subheader("📂 Upload Transcript")
    uploaded = st.file_uploader(
        "Upload a diarised .txt file",
        type=["txt"],
        help="Format: 'Speaker A: [text]' per line",
    )
    if uploaded is not None:
        save_path = os.path.join(config.TRANSCRIPTS_DIR, uploaded.name)
        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())
        with st.spinner("Embedding & indexing transcript…"):
            if _ingest_file(save_path, uploaded.name):
                st.success(f"✅ Indexed: **{uploaded.name}**")

    st.markdown("---")

    # --- Transcript selector ---
    st.subheader("📋 Active Transcript")
    available = sorted(
        f for f in os.listdir(config.TRANSCRIPTS_DIR) if f.endswith(".txt")
    )

    if available:
        current = st.session_state["active_transcript"]
        idx = available.index(current) if current in available else 0
        selected = st.selectbox("Choose a call to analyse:", available, index=idx)

        if selected != st.session_state["active_transcript"]:
            _ingest_file(os.path.join(config.TRANSCRIPTS_DIR, selected), selected)
            st.rerun()
    else:
        st.info("No transcripts yet – upload one or load the demo below.")

    if st.button("💡 Load Demo Call (Repeat Issue)", use_container_width=True):
        with st.spinner("Loading demo transcript…"):
            _load_demo()
        st.rerun()


# ── Main Panel ────────────────────────────────────────────────────────────────
st.markdown("<div class='main-title'>📞 Call Transcript Analyzer</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Multi-Agent Insights · Repeat-Call Audit · Semantic QA – powered by LangGraph & ChromaDB</div>",
    unsafe_allow_html=True,
)

if not has_key:
    st.warning(
        "⚠️  **No LLM API key detected.** Add your `GEMINI_API_KEY` (or `GROQ_API_KEY`) "
        "to the sidebar or to a `.env` file in the project folder to enable AI analysis.",
        icon="🔑",
    )

active = st.session_state["active_transcript"]

# ── Welcome / landing screen ──────────────────────────────────────────────────
if not active:
    st.markdown("""
<div class='card' style='text-align:center; padding:56px 40px;'>
    <h2 style='font-size:2rem; margin-bottom:10px;'>Welcome to the Agentic Call Insight Centre</h2>
    <p style='color:#8b949e; max-width:620px; margin:0 auto 36px;'>
        This dashboard runs a <strong>LangGraph multi-agent workflow</strong> to parse diarised call
        transcripts, detect <strong>repeat customer contacts</strong>, summarise key points, classify
        sentiment &amp; category, and answer your questions via semantic vector search.
    </p>
    <div style='display:flex; justify-content:center; gap:18px; flex-wrap:wrap;'>
        <div class='welcome-step'>
            <div style='font-size:1.8rem;'>📤</div>
            <h4>1. Ingest</h4>
            <p style='font-size:.85rem; color:#8b949e;'>Upload a customer call transcript or load the built-in demo.</p>
        </div>
        <div class='welcome-step' style='border-color:rgba(59,130,246,.3);'>
            <div style='font-size:1.8rem;'>🤖</div>
            <h4>2. Multi-Agent Audit</h4>
            <p style='font-size:.85rem; color:#8b949e;'>Orchestrator fans out to Summarizer + Insight agents in parallel.</p>
        </div>
        <div class='welcome-step' style='border-color:rgba(16,185,129,.3);'>
            <div style='font-size:1.8rem;'>💬</div>
            <h4>3. Retrieve &amp; QA</h4>
            <p style='font-size:.85rem; color:#8b949e;'>Ask specific questions; the Retrieval agent answers from ChromaDB.</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns([1, 2, 1])
    with col_b:
        if st.button("🚀  Load & Analyse Demo Call", type="primary", use_container_width=True):
            with st.spinner("Preparing demo transcript…"):
                _load_demo()
            st.rerun()
    st.stop()

# ── Load transcript text ──────────────────────────────────────────────────────
transcript_path = os.path.join(config.TRANSCRIPTS_DIR, active)
with open(transcript_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

st.markdown(f"### 📑 Active call: `{active}`")

# ── Run analysis if not cached ────────────────────────────────────────────────
if not st.session_state["analysis_results"]:
    if has_key:
        with st.spinner("🧠 Running multi-agent LangGraph workflow…"):
            try:
                result = run_analysis(raw_text, active)
                st.session_state["analysis_results"] = result
                if result.get("errors"):
                    st.warning("⚠️  Some agents encountered errors: " + "; ".join(result["errors"]))
            except Exception as e:
                st.error(f"Workflow error: {e}")
    else:
        st.info("Add an API key in the sidebar then the analysis will run automatically.")
        with st.expander("📄 View raw transcript"):
            st.code(raw_text, language="text")
        st.stop()

analysis = st.session_state["analysis_results"]

# ── KPI Metrics ───────────────────────────────────────────────────────────────
sentiment   = analysis.get("sentiment", "Neutral")
tags        = analysis.get("tags", [])
repeat_note = analysis.get("response", "")
items       = analysis.get("action_items", [])
is_repeat   = "Repeat Call" in tags or "Yes" in repeat_note
dashboard   = _build_dashboard_data(raw_text, sentiment, tags, items)

s_color      = _sentiment_color(sentiment)
repeat_color = "#fca5a5" if is_repeat else "#6ee7b7"
turn_count   = len(dashboard["turns"])
word_count   = dashboard["total_words"]
repeat_label = "🚨 REPEAT CALL" if is_repeat else "✅ FIRST CONTACT"

badge_html = "".join(
    f"<span class='badge{' badge-alert' if t=='Repeat Call' else ''}'>{escape(str(t))}</span>"
    for t in tags
) or "<span class='badge'>Uncategorised</span>"

st.markdown(f"""
<div class='kpi-row'>
    <div class='kpi-box' style='border-left:4px solid {s_color};'>
        <div class='kpi-label'>Customer Sentiment</div>
        <div class='kpi-value' style='color:{s_color};'>{sentiment}</div>
    </div>
    <div class='kpi-box' style='border-left:4px solid {repeat_color};'>
        <div class='kpi-label'>Repeat-Call Audit</div>
        <div class='kpi-value' style='color:{repeat_color};'>{repeat_label}</div>
    </div>
    <div class='kpi-box' style='border-left:4px solid #a855f7; min-width:260px;'>
        <div class='kpi-label'>Category Tags</div>
        <div class='kpi-tags'>{badge_html}</div>
    </div>
    <div class='kpi-box' style='border-left:4px solid #f59e0b;'>
        <div class='kpi-label'>Transcript Volume</div>
        <div class='kpi-value' style='color:#fbbf24;'>{word_count:,} words</div>
    </div>
</div>
""", unsafe_allow_html=True)

if is_repeat and repeat_note:
    st.error(f"🔴 **Repeat-Call Details** — {repeat_note}", icon="⚠️")

# ── Two-column layout: Summary + QA ──────────────────────────────────────────
main_col, rag_col = st.columns([2.25, 1], gap="large")

with main_col:
    st.markdown("<div class='section-label'>Main Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Call Health Overview</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='insight-strip'>
        <div class='mini-stat'><div class='value'>{turn_count}</div><div class='label'>Conversation Turns</div></div>
        <div class='mini-stat'><div class='value'>{len(items)}</div><div class='label'>Action Items</div></div>
        <div class='mini-stat'><div class='value'>{len(tags) or 1}</div><div class='label'>Detected Signals</div></div>
    </div>
    """, unsafe_allow_html=True)

    chart_top_left, chart_top_right = st.columns([1.05, .95], gap="medium")
    with chart_top_left:
        st.markdown("<div class='chart-card'><div class='panel-title'>Speaker Talk Ratio</div>", unsafe_allow_html=True)
        speaker_chart = alt.Chart(dashboard["speaker_df"]).mark_arc(innerRadius=58, outerRadius=96).encode(
            theta=alt.Theta("Words:Q"),
            color=alt.Color(
                "Speaker:N",
                scale=alt.Scale(range=["#38bdf8", "#f97316", "#22c55e", "#a78bfa"]),
                legend=alt.Legend(title=None),
            ),
            tooltip=["Speaker:N", "Words:Q", "Turns:Q"],
        ).properties(height=250)
        st.altair_chart(_base_chart(speaker_chart), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_top_right:
        st.markdown("<div class='chart-card'><div class='panel-title'>Sentiment Confidence</div>", unsafe_allow_html=True)
        sentiment_chart = alt.Chart(dashboard["sentiment_df"]).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            x=alt.X("Score:Q", title=None, scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Sentiment:N", title=None, sort=["Positive", "Neutral", "Negative"]),
            color=alt.Color(
                "Sentiment:N",
                scale=alt.Scale(domain=["Positive", "Neutral", "Negative"], range=["#10b981", "#3b82f6", "#ef4444"]),
                legend=None,
            ),
            tooltip=["Sentiment:N", "Score:Q"],
        ).properties(height=250)
        st.altair_chart(_base_chart(sentiment_chart), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    chart_mid_left, chart_mid_right = st.columns([1.15, .85], gap="medium")
    with chart_mid_left:
        st.markdown("<div class='chart-card'><div class='panel-title'>Conversation Flow</div>", unsafe_allow_html=True)
        stage_chart = alt.Chart(dashboard["stage_df"]).mark_area(
            line={"color": "#38bdf8"},
            color="rgba(56,189,248,.38)",
        ).encode(
            x=alt.X("Stage:N", title=None, sort=["Opening", "Diagnosis", "Resolution"]),
            y=alt.Y("Words:Q", title="Words"),
            tooltip=["Stage:N", "Words:Q", "Turns:Q"],
        ).properties(height=250)
        st.altair_chart(_base_chart(stage_chart), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_mid_right:
        st.markdown("<div class='chart-card'><div class='panel-title'>Action Mix</div>", unsafe_allow_html=True)
        action_chart = alt.Chart(dashboard["action_df"]).mark_arc(innerRadius=45).encode(
            theta=alt.Theta("Items:Q"),
            color=alt.Color(
                "Type:N",
                scale=alt.Scale(range=["#22c55e", "#f59e0b", "#64748b"]),
                legend=alt.Legend(title=None),
            ),
            tooltip=["Type:N", "Items:Q"],
        ).properties(height=250)
        st.altair_chart(_base_chart(action_chart), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='chart-card'><div class='panel-title'>Issue Signals Detected</div>", unsafe_allow_html=True)
    keyword_chart = alt.Chart(dashboard["keyword_df"]).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Signal:N", title=None, sort="-y"),
        y=alt.Y("Mentions:Q", title="Mentions"),
        color=alt.Color(
            "Signal:N",
            scale=alt.Scale(range=["#38bdf8", "#ef4444", "#a78bfa", "#f59e0b", "#22c55e"]),
            legend=None,
        ),
        tooltip=["Signal:N", "Mentions:Q"],
    ).properties(height=260)
    st.altair_chart(_base_chart(keyword_chart), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    summary_col, action_col = st.columns([1, 1], gap="medium")
    with summary_col:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("ðŸ“‹ Executive Summary")
        st.markdown(
            f"<div style='line-height:1.7; font-size:.95rem;'>{escape(analysis.get('summary','No summary generated.'))}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with action_col:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("ðŸŽ¯ Action Items")
        if items:
            items_html = "".join(f"<div class='action-item'>- {escape(str(item))}</div>" for item in items)
            st.markdown(items_html, unsafe_allow_html=True)
        else:
            st.caption("No action items extracted.")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("ðŸ” View Raw Transcript"):
        st.code(raw_text, language="text")

    if st.button("ðŸ”„ Re-run Analysis", use_container_width=True):
        st.session_state["analysis_results"] = {}
        st.session_state["chat_history"] = []
        st.rerun()

with rag_col:
    st.markdown("<div class='rag-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>RAG Assistant</div>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Transcript QA Search</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='rag-hint'>Ask grounded questions about the selected call. Answers are retrieved from ChromaDB and generated from transcript context.</div>",
        unsafe_allow_html=True,
    )

    quick_questions = [
        "Why did the customer call back?",
        "What root cause was identified?",
        "What did the agent promise next?",
    ]
    for idx, question in enumerate(quick_questions):
        if st.button(question, key=f"quick_q_{idx}", use_container_width=True):
            _ask_rag(question, active)
            st.rerun()

    chat_box = st.container(height=420)
    with chat_box:
        if st.session_state["chat_history"]:
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["text"])
        else:
            st.info("Start with a suggested question or type your own below.")

    with st.form("rag_question_form", clear_on_submit=True):
        qa_input = st.text_area("Ask about this call", height=88, placeholder="Example: What should the support team do next?")
        submitted = st.form_submit_button("Ask RAG Assistant", use_container_width=True)
        if submitted and qa_input.strip():
            _ask_rag(qa_input, active)
            st.rerun()

    if st.session_state["chat_history"] and st.button("Clear Chat", use_container_width=True):
        st.session_state["chat_history"] = []
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

st.stop()

col_left, col_right = st.columns([1, 1], gap="medium")

# ── Left: Summary & Action Items ──────────────────────────────────────────────
with col_left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📋 Executive Summary")
    st.markdown(
        f"<div style='line-height:1.7; font-size:.95rem;'>{analysis.get('summary','No summary generated.')}</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🎯 Action Items")
    items = analysis.get("action_items", [])
    if items:
        items_html = "".join(f"<div class='action-item'>✦ {item}</div>" for item in items)
        st.markdown(items_html, unsafe_allow_html=True)
    else:
        st.caption("No action items extracted.")
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("🔍 View Raw Transcript"):
        st.code(raw_text, language="text")

    # Re-run button
    if st.button("🔄 Re-run Analysis", use_container_width=True):
        st.session_state["analysis_results"] = {}
        st.session_state["chat_history"] = []
        st.rerun()

# ── Right: QA Chat ────────────────────────────────────────────────────────────
with col_right:
    st.markdown("<div class='card' style='min-height:560px;'>", unsafe_allow_html=True)
    st.subheader("💬 Transcript QA Search")
    st.caption(
        "Ask specific questions about this call. "
        "The Retrieval Agent will search ChromaDB and the QA Responder will answer."
    )

    # Display history
    chat_box = st.container(height=390)
    with chat_box:
        if st.session_state["chat_history"]:
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["text"])
        else:
            st.info(
                "💡 Try asking:\n"
                "- *Why is the customer calling back?*\n"
                "- *What root cause was identified?*\n"
                "- *What actions did the agent promise?*"
            )

    # Chat input
    if qa_input := st.chat_input("Ask about this call…"):
        st.session_state["chat_history"].append({"role": "user", "text": qa_input})
        with st.spinner("Retrieving context & generating answer…"):
            try:
                qa_result = run_qa(qa_input, active)
                answer = qa_result.get("response", "No answer generated.")
                st.session_state["chat_history"].append({"role": "assistant", "text": answer})
            except Exception as e:
                st.session_state["chat_history"].append(
                    {"role": "assistant", "text": f"⚠️ Error: {e}"}
                )
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
