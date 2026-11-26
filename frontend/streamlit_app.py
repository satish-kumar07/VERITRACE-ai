"""
VERITRACE AI - Professional Autonomous Intelligence Platform
Streamlit UI designed according to high-standard intelligence and investigative layouts.
"""
import io
import json
import time
import httpx
import streamlit as st
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# Page configuration
st.set_page_config(
    page_title="VERITRACE AI | Autonomous Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND_URL = "http://127.0.0.1:8000"

# Custom Modern Clean Styling (CSS)
st.markdown("""
<style>
    /* Global Styling */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Headers & Typography */
    h1, h2, h3, h4 {
        color: #f0f6fc !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
        font-weight: 600;
    }
    
    /* Header Container */
    .brand-header {
        border-bottom: 1px solid #30363d;
        padding-bottom: 15px;
        margin-bottom: 25px;
    }
    
    .brand-title {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #58a6ff !important;
        display: inline-block;
    }
    
    .brand-badge {
        background-color: #1f6feb22;
        color: #58a6ff;
        border: 1px solid #388bfd44;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 10px;
        vertical-align: middle;
    }
    
    /* Metrics & Verdict Cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 18px 22px;
        margin-bottom: 15px;
    }
    
    .metric-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        color: #8b949e;
        letter-spacing: 0.5px;
        font-weight: 600;
        margin-bottom: 6px;
    }
    
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f0f6fc;
    }
    
    /* Verdict Badges */
    .verdict-true { color: #3fb950; }
    .verdict-mostly-true { color: #56d364; }
    .verdict-partially-true { color: #d29922; }
    .verdict-misleading { color: #db6d28; }
    .verdict-mostly-false { color: #f85149; }
    .verdict-false { color: #f85149; }
    .verdict-unverified { color: #8b949e; }
    
    /* Claims Table / List */
    .claim-item {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    
    .claim-tag {
        background: #21262d;
        color: #8b949e;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 4px;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Top Bar / Branding
st.markdown("""
<div class="brand-header">
    <span class="brand-title">VERITRACE AI</span>
    <span class="brand-badge">AUTONOMOUS INVESTIGATION ENGINE</span>
    <p style="color: #8b949e; margin-top: 6px; font-size: 0.95rem;">
        Autonomous Intelligence Pipeline for Factual Claim Extraction, Multi-Source Web Tracing, DeBERTa NLI Inference, and Credibility Auditing.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar System Architecture & Controls
with st.sidebar:
    st.markdown("### System Telemetry")
    try:
        health_resp = httpx.get(f"{BACKEND_URL}/api/health", timeout=3.0)
        if health_resp.status_code == 200:
            hdata = health_resp.json()
            st.success(f"Backend Core: Online (v{hdata.get('version', '1.0.0')})")
            if hdata.get("ollama_available"):
                st.info("LLM Engine: Qwen3 Connected")
            else:
                st.caption("LLM Engine: Autonomous Fallback Active")
        else:
            st.error("Backend Error")
    except Exception:
        st.error("Backend: Disconnected (Check Port 8000)")

    st.markdown("---")
    st.markdown("### Investigation Archive")
    try:
        hist_resp = httpx.get(f"{BACKEND_URL}/api/history?limit=10", timeout=3.0)
        if hist_resp.status_code == 200:
            history = hist_resp.json()
            if history:
                for item in history:
                    inv_id = item.get("investigation_id")
                    verdict = item.get("overall_verdict") or "PENDING"
                    label = f"[{inv_id}] {verdict}"
                    if st.button(label, key=f"hist_{inv_id}", use_container_width=True):
                        st.session_state["active_investigation_id"] = inv_id
            else:
                st.caption("No prior investigations recorded.")
    except Exception:
        st.caption("Unable to fetch archive.")

# Central Submission Workspace
st.markdown("### 1. New Investigation Case")
tab_url, tab_text, tab_claim = st.tabs(["🌐 News Article URL", "📄 Unstructured Text", "🎯 Single Factual Claim"])

with tab_url:
    url_input = st.text_input(
        "Enter Public News URL:",
        placeholder="https://example.com/breaking-news",
        key="url_field"
    )
    col_u1, col_u2 = st.columns([1, 4])
    with col_u1:
        scrape_btn = st.button("Inspect Content", use_container_width=True)
    with col_u2:
        verify_url_btn = st.button("🚀 Run Full Autonomous Verification", type="primary", use_container_width=True)

    if scrape_btn and url_input.strip():
        with st.spinner("Scraping and analyzing website content..."):
            try:
                sc_res = httpx.post(f"{BACKEND_URL}/api/scrape", json={"url": url_input.strip()}, timeout=15.0)
                if sc_res.status_code == 200:
                    d = sc_res.json()
                    if d.get("success"):
                        st.info(f"**Publisher:** {d.get('publisher')} | **Author:** {d.get('author', 'Unknown')} | **Date:** {d.get('publish_date', 'N/A')}")
                        st.text_area("Scraped Content Preview:", value=d.get("text_preview", ""), height=140)
                    else:
                        st.warning(f"Notice: {d.get('error')}")
            except Exception as e:
                st.error(f"Failed to inspect: {e}")

    if verify_url_btn and url_input.strip():
        try:
            resp = httpx.post(f"{BACKEND_URL}/api/verify-url", json={"url": url_input.strip()}, timeout=10.0)
            if resp.status_code == 202:
                inv_id = resp.json()["investigation_id"]
                st.session_state["active_investigation_id"] = inv_id
                st.rerun()
        except Exception as e:
            st.error(f"Failed to trigger verification: {e}")

with tab_text:
    text_input = st.text_area("Paste Full Story Body:", height=160, placeholder="Paste article text...")
    if st.button("🚀 Verify Article Body", type="primary", key="btn_text"):
        if text_input.strip():
            try:
                resp = httpx.post(f"{BACKEND_URL}/api/verify-text", json={"text": text_input.strip()}, timeout=10.0)
                if resp.status_code == 202:
                    st.session_state["active_investigation_id"] = resp.json()["investigation_id"]
                    st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

with tab_claim:
    claim_input = st.text_input("Enter Specific Factual Assertion:", placeholder="e.g. World Bank approved $1.5B loan to fund renewable grid expansion.")
    if st.button("🚀 Investigate Assertion", type="primary", key="btn_claim"):
        if claim_input.strip():
            try:
                resp = httpx.post(f"{BACKEND_URL}/api/investigate", json={"claim": claim_input.strip()}, timeout=10.0)
                if resp.status_code == 202:
                    st.session_state["active_investigation_id"] = resp.json()["investigation_id"]
                    st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

# Live Dashboard Container
active_id = st.session_state.get("active_investigation_id")

if active_id:
    st.markdown("---")
    st.markdown(f"### 2. Case Assessment: `#{active_id}`")

    status_box = st.empty()
    inv_data = None
    done = False

    # Poll status
    for _ in range(40):
        try:
            r = httpx.get(f"{BACKEND_URL}/api/investigate/{active_id}", timeout=5.0)
            if r.status_code == 200:
                inv_data = r.json()
                st_phase = inv_data.get("status")
                prog = float(inv_data.get("progress") or 0.0)
                msg = inv_data.get("progress_message") or ""

                with status_box.container():
                    st.progress(prog)
                    st.caption(f"**Current Pipeline Phase:** `{st_phase}` — {msg}")

                if st_phase in ("COMPLETED", "FAILED"):
                    done = True
                    break
        except Exception:
            break
        time.sleep(2)

    if inv_data and (done or inv_data.get("status") == "COMPLETED"):
        status_box.empty()

        # High-Impact Verdict Metrics
        ov_verdict = inv_data.get("overall_verdict") or "UNVERIFIED"
        ov_conf = float(inv_data.get("overall_confidence") or 0.0)
        claims = inv_data.get("claims", [])
        verifications = inv_data.get("verifications", [])
        sources = inv_data.get("source_urls", [])

        # Color map for verdict
        v_class = f"verdict-{ov_verdict.lower().replace('_', '-')}"

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Article Verdict</div>
                <div class="metric-val {v_class}">{ov_verdict}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Confidence Assessment</div>
                <div class="metric-val">{ov_conf * 100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Atomic Claims Analyzed</div>
                <div class="metric-val">{len(claims)}</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Independent Citations</div>
                <div class="metric-val">{len(sources)}</div>
            </div>
            """, unsafe_allow_html=True)

        # Decomposed Factual Claims Section
        st.markdown("#### Factual Claims Extracted & Scrutinized")
        if claims:
            for idx, clm in enumerate(claims, 1):
                cat = clm.get("category", "factual")
                entities = ", ".join(clm.get("entities", [])) or "None identified"
                st.markdown(f"""
                <div class="claim-item">
                    <span class="claim-tag">CLAIM #{idx}</span>
                    <span class="claim-tag">{cat.upper()}</span>
                    <strong style="color: #f0f6fc;">{clm.get('text')}</strong>
                    <div style="margin-top: 6px; font-size: 0.8rem; color: #8b949e;">
                        Identified Entities: {entities}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("No claims extracted.")

        # Evidence Verification & NLI Inference
        st.markdown("#### Evidence Analysis & Cross-Source Entailment")
        for v in verifications:
            v_badge = v.get("verdict")
            with st.expander(f"🔎 {v.get('claim_text')} — Verdict: {v_badge} (Conf: {v.get('confidence', 0)*100:.0f}%)"):
                st.write(f"**Analytical Reasoning:** {v.get('reasoning')}")
                if v.get("limitations"):
                    st.caption(f"Limitations: {v.get('limitations')}")

                sup = v.get("supporting_evidence", [])
                con = v.get("contradicting_evidence", [])
                neu = v.get("neutral_evidence", [])

                t_sup, t_con, t_neu = st.tabs([
                    f"Corroborating Evidence ({len(sup)})",
                    f"Contradicting Evidence ({len(con)})",
                    f"Contextual ({len(neu)})"
                ])

                with t_sup:
                    if sup:
                        for item in sup:
                            st.markdown(f"- [{item.get('source_title', 'Source')}]({item.get('source_url', '#')}): *\"{item.get('text')}\"* (Sim: `{item.get('similarity_score', 0):.2f}`, NLI: `{item.get('nli_confidence', 0):.2f}`)")
                    else:
                        st.caption("No direct corroborating evidence discovered.")

                with t_con:
                    if con:
                        for item in con:
                            st.markdown(f"- [{item.get('source_title', 'Source')}]({item.get('source_url', '#')}): *\"{item.get('text')}\"* (Sim: `{item.get('similarity_score', 0):.2f}`, NLI: `{item.get('nli_confidence', 0):.2f}`)")
                    else:
                        st.caption("No refuting evidence discovered.")

                with t_neu:
                    if neu:
                        for item in neu:
                            st.markdown(f"- [{item.get('source_title', 'Source')}]({item.get('source_url', '#')}): *\"{item.get('text')}\"*")
                    else:
                        st.caption("No neutral context.")

        # Citations & Source Transparency
        st.markdown("#### Verified Citations & References")
        if sources:
            for s in sources:
                st.markdown(f"- [{s}]({s})")
        else:
            st.caption("No external sources referenced.")

        # Structured Report & Export Controls
        st.markdown("#### Investigation Deliverables")
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            json_blob = json.dumps(inv_data, indent=2)
            st.download_button(
                label="📥 Export Structured Evidence (JSON)",
                data=json_blob,
                file_name=f"veritrace_{active_id}.json",
                mime="application/json",
                use_container_width=True,
            )
        with exp_col2:
            pdf_buf = io.BytesIO()
            p = canvas.Canvas(pdf_buf, pagesize=letter)
            p.drawString(50, 750, f"VERITRACE AI Intelligence Report: Case {active_id}")
            p.drawString(50, 730, f"Verdict: {ov_verdict} | Confidence: {ov_conf*100:.1f}%")
            p.drawString(50, 700, "Analyzed Claims:")
            y = 675
            for c in claims[:10]:
                p.drawString(60, y, f"- {c.get('text', '')[:85]}")
                y -= 20
                if y < 100:
                    p.showPage()
                    y = 750
            p.save()
            pdf_bytes = pdf_buf.getvalue()

            st.download_button(
                label="📥 Export Formal Report (PDF)",
                data=pdf_bytes,
                file_name=f"veritrace_{active_id}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
