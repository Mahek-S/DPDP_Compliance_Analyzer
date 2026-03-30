from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dpdp_compliance import DPDP_CHECKPOINTS, analyze_dpdp_compliance, build_export_rows
from dpdp_compliance_report import generate_html_report, generate_pdf_report


st.set_page_config(
    page_title="DPDP Compliance Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #11212d;
        --slate: #253745;
        --sand: #eae4d5;
        --stone: #ccd0cf;
        --mist: #f7f5ef;
        --good: #1f7a4d;
        --risk: #b83b3b;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(234, 228, 213, 0.9), transparent 35%),
            linear-gradient(180deg, #fdfcf8 0%, #f3efe4 100%);
        color: var(--ink);
    }

    .main {
        font-family: 'Manrope', sans-serif;
        padding-top: 1.25rem;
    }

    .hero {
        background: linear-gradient(135deg, rgba(17, 33, 45, 0.98), rgba(37, 55, 69, 0.96));
        color: white;
        border-radius: 24px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 20px 50px rgba(17, 33, 45, 0.16);
    }

    .hero h1 {
        margin: 0;
        font-size: 2.75rem;
        font-weight: 800;
    }

    .hero p {
        margin: 0.75rem 0 0;
        max-width: 900px;
        line-height: 1.6;
        color: rgba(255, 255, 255, 0.85);
    }

    .notice {
        background: rgba(234, 228, 213, 0.8);
        border-left: 4px solid var(--slate);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
        color: var(--ink);
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid rgba(17, 33, 45, 0.08);
        border-radius: 18px;
        padding: 1rem;
    }

    .checkpoint-card {
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        border: 1px solid rgba(17, 33, 45, 0.08);
        background: rgba(255, 255, 255, 0.9);
    }

    .checkpoint-card.good {
        border-left: 5px solid var(--good);
    }

    .checkpoint-card.risk {
        border-left: 5px solid var(--risk);
    }

    .small-label {
        font-size: 0.82rem;
        color: #516170;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
</style>
""",
    unsafe_allow_html=True,
)


def create_radar_chart(findings: dict, threshold: float):
    label_overrides = {
        "Notice and transparent processing": "Notice &<br>transparency",
        "Consent management and withdrawal": "Consent &<br>withdrawal",
        "Purpose limitation": "Purpose<br>limitation",
        "Data minimisation": "Data<br>minimisation",
        "Accuracy and correction": "Accuracy &<br>correction",
        "Retention limitation and erasure": "Retention &<br>erasure",
        "Security safeguards": "Security<br>safeguards",
        "Grievance redressal": "Grievance<br>redressal",
        "Children's data and parental consent": "Children's data &<br>parental consent",
        "Accountability and governance": "Accountability &<br>governance",
    }
    labels = [label_overrides.get(label, label) for label in findings.keys()]
    scores = [details["score"] for details in findings.values()]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=scores + [scores[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(37, 55, 69, 0.20)",
            line=dict(color="#253745", width=3),
            name="Checkpoint score",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=[threshold] * (len(labels) + 1),
            theta=labels + [labels[0]],
            line=dict(color="#b83b3b", width=1, dash="dash"),
            name="Compliance threshold",
        )
    )
    fig.update_layout(
        height=620,
        margin=dict(l=110, r=110, t=50, b=60),
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="rgba(255,255,255,0.75)",
            radialaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#d5d7d6"),
            angularaxis=dict(
                tickfont=dict(size=13, color="#11212d"),
                rotation=90,
                direction="clockwise",
            ),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0),
    )
    return fig


def load_sample_policy():
    sample_path = Path("sample_policy.txt")
    if sample_path.exists():
        return sample_path.read_text(encoding="utf-8")
    return ""


def load_demo_samples():
    sample_dir = Path("samples")
    samples = {
        "Strong sample": Path("sample_policy.txt"),
        "Mixed sample": sample_dir / "sample_policy_mixed.txt",
        "Weak sample": sample_dir / "sample_policy_weak.txt",
    }
    loaded_samples = {}
    for label, path in samples.items():
        if path.exists():
            loaded_samples[label] = path.read_text(encoding="utf-8")
    return loaded_samples


def risk_level(overall_score: float) -> str:
    if overall_score >= 80:
        return "Low"
    if overall_score >= 55:
        return "Medium"
    return "High"


def create_export_dataframe(findings: dict) -> pd.DataFrame:
    return pd.DataFrame(build_export_rows(findings))


def initialize_state():
    demo_samples = load_demo_samples()
    if "demo_samples" not in st.session_state:
        st.session_state.demo_samples = demo_samples
    if "sample_label" not in st.session_state:
        st.session_state.sample_label = next(iter(demo_samples.keys()), "Strong sample")
    if "input_method" not in st.session_state:
        st.session_state.input_method = "Paste text"
    if "policy_text" not in st.session_state:
        if st.session_state.input_method == "Paste text":
            st.session_state.policy_text = ""
        else:
            st.session_state.policy_text = demo_samples.get(
                st.session_state.sample_label, load_sample_policy()
            )
    if "analysis" not in st.session_state:
        st.session_state.analysis = None
    if "analysis_threshold" not in st.session_state:
        st.session_state.analysis_threshold = 0.70


def clear_analysis():
    st.session_state.analysis = None


def sync_policy_text_from_sample():
    st.session_state.policy_text = st.session_state.demo_samples.get(
        st.session_state.sample_label, load_sample_policy()
    )
    clear_analysis()


def analyze_current_policy(threshold: float):
    st.session_state.analysis = analyze_dpdp_compliance(
        st.session_state.policy_text, threshold=threshold
    )
    st.session_state.analysis_threshold = threshold


def main():
    initialize_state()

    st.markdown(
        """
        <div class="hero">
            <h1>DPDP Compliance Analyzer</h1>
            <p>
                Review privacy policies against DPDP-aligned checkpoints inspired by India’s
                Digital Personal Data Protection Act, 2023. The analyzer combines the existing
                sentence classifier with rule-based DPDP evidence checks so the output stays
                practical while remaining transparent about how each checkpoint was scored.
            </p>
            <div class="notice">
                This is a compliance acceleration tool, not legal advice. Use it to identify likely gaps,
                collect evidence, and prepare policies for legal review.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Analysis settings")
        threshold = st.slider(
            "Compliance threshold",
            min_value=0.5,
            max_value=0.95,
            value=st.session_state.analysis_threshold,
            step=0.05,
            help="A checkpoint is marked covered when either the DPDP keyword evidence or the mapped model signal crosses this threshold.",
        )
        st.caption("DPDP checkpoints in this version")
        for checkpoint in DPDP_CHECKPOINTS:
            st.write(f"- {checkpoint.name} ({checkpoint.priority.title()} priority)")

    st.subheader("Policy input")
    input_method = st.radio(
        "Choose how to provide the policy",
        ["Upload file", "Paste text", "Use curated sample"],
        horizontal=True,
        key="input_method",
        on_change=clear_analysis,
    )

    if input_method == "Upload file":
        uploaded_file = st.file_uploader(
            "Upload a privacy policy (.txt)",
            type=["txt"],
            on_change=clear_analysis,
        )
        if uploaded_file:
            st.session_state.policy_text = uploaded_file.getvalue().decode("utf-8")
        st.text_area(
            "Uploaded policy",
            height=260,
            key="policy_text",
            on_change=clear_analysis,
        )
    elif input_method == "Paste text":
        st.text_area(
            "Paste policy text",
            height=260,
            key="policy_text",
            on_change=clear_analysis,
        )
    else:
        st.selectbox(
            "Choose a demo policy",
            list(st.session_state.demo_samples.keys()),
            key="sample_label",
            on_change=sync_policy_text_from_sample,
        )
        st.text_area("Sample policy", height=260, key="policy_text", disabled=True)

    if st.button("Analyze DPDP posture", disabled=not st.session_state.policy_text.strip()):
        with st.spinner("Evaluating policy against DPDP checkpoints..."):
            analyze_current_policy(threshold)

    if st.session_state.analysis:
        analysis = st.session_state.analysis
        summary = analysis["summary"]
        findings = analysis["findings"]
        gap_summary = analysis["gap_summary"]
        export_df = create_export_dataframe(findings)
        risk = risk_level(summary["overall_score"])

        st.subheader("Summary")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Covered checkpoints", summary["compliant_checkpoints"])
        with col2:
            st.metric("Needs work", summary["non_compliant_checkpoints"])
        with col3:
            st.metric("Overall readiness", f"{summary['overall_score']}%")
        with col4:
            st.metric("Risk level", risk)

        if risk == "Low":
            st.success(
                "Low risk: the policy covers most high-priority DPDP checkpoints at the selected threshold."
            )
        elif risk == "Medium":
            st.warning(
                "Medium risk: the policy shows partial coverage, but some important DPDP controls are incomplete."
            )
        else:
            st.error(
                "High risk: the analyzer found multiple missing or weak DPDP checkpoints that need remediation."
            )

        if gap_summary["priority_gaps"]:
            st.caption("Highest-priority gaps: " + ", ".join(gap_summary["priority_gaps"]))
        elif summary["non_compliant_checkpoints"]:
            st.caption("No critical gaps, but some checkpoints still need policy improvement.")
        else:
            st.caption("All checkpoints are covered at the selected threshold.")

        st.subheader("Compliance overview")
        left_spacer, chart_col, right_spacer = st.columns([0.12, 0.76, 0.12])
        with chart_col:
            st.plotly_chart(
                create_radar_chart(findings, threshold),
                use_container_width=True,
                config={"displayModeBar": False, "staticPlot": True},
            )

        st.subheader("Gap analysis")
        gap_col1, gap_col2 = st.columns(2)
        with gap_col1:
            st.markdown("**Priority gaps to address first**")
            if gap_summary["priority_gaps"]:
                for checkpoint in gap_summary["priority_gaps"]:
                    st.write(f"- {checkpoint}")
            else:
                st.write("No high-priority gaps at the current threshold.")
            st.markdown("**Secondary gaps**")
            if gap_summary["secondary_gaps"]:
                for checkpoint in gap_summary["secondary_gaps"]:
                    st.write(f"- {checkpoint}")
            else:
                st.write("No secondary gaps detected.")
        with gap_col2:
            st.markdown("**Strongest covered areas**")
            if gap_summary["strong_areas"]:
                for checkpoint in gap_summary["strong_areas"]:
                    st.write(f"- {checkpoint}")
            else:
                st.write("No checkpoint crossed the strong-area score band yet.")

        st.subheader("Detailed findings")
        for checkpoint, details in findings.items():
            status_text = "Covered" if details["compliant"] else "Needs work"
            card_class = "good" if details["compliant"] else "risk"
            with st.expander(f"{status_text}: {checkpoint}", expanded=False):
                st.markdown(
                    f"""
                    <div class="checkpoint-card {card_class}">
                        <div class="small-label">Checkpoint description</div>
                        <div>{details["description"]}</div>
                        <br>
                        <div class="small-label">Signals</div>
                        <div>Combined score: <strong>{details["score"]:.2f}</strong></div>
                        <div>Keyword evidence: <strong>{details["keyword_signal"]:.2f}</strong></div>
                        <div>Mapped model signal: <strong>{details["model_signal"]:.2f}</strong></div>
                        <div>Evidence source: <strong>{details["signal_source"]}</strong></div>
                        <div>Priority: <strong>{details["priority"].title()}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if details["evidence"]:
                    st.markdown(f"**Best evidence sentence**\n\n> {details['evidence']}")
                else:
                    st.markdown("**Best evidence sentence**\n\nNo supporting sentence was detected.")
                if not details["compliant"]:
                    st.markdown(f"**Recommended improvement**\n\n{details['recommendation']}")

        st.subheader("Exportable summary table")
        st.dataframe(export_df, use_container_width=True)
        export_col1, export_col2, export_col3, export_col4 = st.columns(4)
        with export_col1:
            st.download_button(
                "Download CSV",
                export_df.to_csv(index=False).encode("utf-8"),
                file_name="dpdp_compliance_report.csv",
                mime="text/csv",
                key="download_csv",
            )
        with export_col2:
            st.download_button(
                "Download JSON",
                json.dumps(analysis, indent=2).encode("utf-8"),
                file_name="dpdp_compliance_report.json",
                mime="application/json",
                key="download_json",
            )
        with export_col3:
            st.download_button(
                "Download HTML",
                generate_html_report("streamlit_policy_input.txt", analysis).encode("utf-8"),
                file_name="dpdp_compliance_report.html",
                mime="text/html",
                key="download_html",
            )
        with export_col4:
            st.download_button(
                "Download PDF",
                generate_pdf_report("streamlit_policy_input.txt", analysis),
                file_name="dpdp_compliance_report.pdf",
                mime="application/pdf",
                key="download_pdf",
            )

if __name__ == "__main__":
    main()
