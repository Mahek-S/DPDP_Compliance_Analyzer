import io
import sys
import webbrowser
from html import escape
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from dpdp_compliance import analyze_dpdp_compliance, build_export_rows


def generate_html_report(policy_name: str, analysis: dict) -> str:
    summary = analysis["summary"]
    findings = analysis["findings"]
    gap_summary = analysis["gap_summary"]
    finding_blocks = []

    for checkpoint, details in findings.items():
        status = "Covered" if details["compliant"] else "Needs work"
        css_class = "covered" if details["compliant"] else "gap"
        evidence = escape(details["evidence"] or "No supporting sentence detected.")
        recommendation = escape(details["recommendation"])
        mapping_note = ""
        if details["mapped_model_label"]:
            mapping_note = (
                f"<p><strong>Model mapping:</strong> Existing classifier label "
                f"'{escape(details['mapped_model_label'])}' reused for this DPDP checkpoint.</p>"
            )

        report_section = f"""
        <div class="section {css_class}">
            <h3>{escape(checkpoint)}: {status}</h3>
            <p><strong>Description:</strong> {escape(details['description'])}</p>
            <p><strong>Combined score:</strong> {details['score']:.2f}</p>
            <p><strong>Keyword evidence:</strong> {details['keyword_signal']:.2f}</p>
            <p><strong>Mapped model signal:</strong> {details['model_signal']:.2f}</p>
            {mapping_note}
            <p><strong>Evidence:</strong> {evidence}</p>
            <p><strong>Recommendation:</strong> {recommendation}</p>
        </div>
        """
        finding_blocks.append(report_section)

    if summary["non_compliant_checkpoints"]:
        recommendations = "".join(
            f"<li>{escape(checkpoint)}</li>"
            for checkpoint, details in findings.items()
            if not details["compliant"]
        )
        recommendation_block = f"""
        <h2>Priority gaps</h2>
        <ul>{recommendations}</ul>
        """
    else:
        recommendation_block = "<h2>Priority gaps</h2><p>No major gaps were detected at the chosen threshold.</p>"

    finding_blocks_html = "".join(finding_blocks)

    strong_areas = "".join(
        f"<li>{escape(checkpoint)}</li>" for checkpoint in gap_summary["strong_areas"]
    )
    if strong_areas:
        strengths_block = f"<h2>Strongest covered areas</h2><ul>{strong_areas}</ul>"
    else:
        strengths_block = ""

    return f"""
    <html>
    <head>
        <title>DPDP Compliance Report for {escape(policy_name)}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background: #f7f5ef; color: #11212d; }}
            .hero {{ background: #253745; color: white; padding: 24px; border-radius: 18px; }}
            .summary {{ display: flex; gap: 16px; margin: 24px 0; }}
            .metric {{ background: white; padding: 16px; border-radius: 14px; min-width: 180px; }}
            .section {{ background: white; padding: 18px; border-radius: 14px; margin-bottom: 14px; }}
            .covered {{ border-left: 5px solid #1f7a4d; }}
            .gap {{ border-left: 5px solid #b83b3b; }}
            h1, h2, h3 {{ margin-top: 0; }}
            ul {{ padding-left: 20px; }}
        </style>
    </head>
    <body>
        <div class="hero">
            <h1>DPDP Compliance Report</h1>
            <p><strong>Policy:</strong> {escape(policy_name)}</p>
            <p>This report evaluates DPDP-aligned checkpoints using a hybrid of the existing sentence classifier and rule-based DPDP evidence detection.</p>
        </div>
        <div class="summary">
            <div class="metric"><strong>Covered checkpoints</strong><br>{summary['compliant_checkpoints']}</div>
            <div class="metric"><strong>Needs work</strong><br>{summary['non_compliant_checkpoints']}</div>
            <div class="metric"><strong>Overall readiness</strong><br>{summary['overall_score']}%</div>
        </div>
        {recommendation_block}
        {strengths_block}
        <h2>Detailed findings</h2>
        {finding_blocks_html}
    </body>
    </html>
    """


def build_export_dataframe(analysis: dict) -> pd.DataFrame:
    return pd.DataFrame(build_export_rows(analysis["findings"]))


def generate_pdf_report(policy_name: str, analysis: dict) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"DPDP Compliance Report: {escape(policy_name)}", styles["Title"]),
        Spacer(1, 12),
        Paragraph(
            "Hybrid analysis using mapped model signals plus DPDP-specific keyword evidence.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]

    summary = analysis["summary"]
    summary_rows = [
        ["Covered checkpoints", str(summary["compliant_checkpoints"])],
        ["Needs work", str(summary["non_compliant_checkpoints"])],
        ["Overall readiness", f"{summary['overall_score']}%"],
    ]
    summary_table = Table(summary_rows, colWidths=[180, 120])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([summary_table, Spacer(1, 16)])

    export_df = build_export_dataframe(analysis)
    story.append(Paragraph("Checkpoint Summary", styles["Heading2"]))
    table_rows = [export_df.columns.tolist()] + export_df.astype(str).values.tolist()
    detail_table = Table(table_rows, repeatRows=1, colWidths=[100, 55, 70, 45, 55, 55, 70, 120, 120])
    detail_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#253745")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(detail_table)
    doc.build(story)
    return buffer.getvalue()


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 dpdp_compliance_report.py policy.txt")
        sys.exit(1)

    policy_file = Path(sys.argv[1])
    policy_content = policy_file.read_text(encoding="utf-8")

    analysis = analyze_dpdp_compliance(policy_content, threshold=0.75)
    html_content = generate_html_report(policy_file.name, analysis)

    html_file_path = policy_file.with_name(f"{policy_file.stem}_DPDP_Compliance_Report.html")
    html_file_path.write_text(html_content, encoding="utf-8")
    pdf_file_path = policy_file.with_name(f"{policy_file.stem}_DPDP_Compliance_Report.pdf")
    pdf_file_path.write_bytes(generate_pdf_report(policy_file.name, analysis))
    webbrowser.open(html_file_path.resolve().as_uri())
    print(f"DPDP reports generated: {html_file_path} and {pdf_file_path}")


if __name__ == "__main__":
    main()
