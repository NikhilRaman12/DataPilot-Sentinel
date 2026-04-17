"""
"""app.py — Gradio UI entrypoint for DataPilot Sentinel.

DataPilot Sentinel: Trust-first AI data analyst for automated EDA, preprocessing,
and auditable business insights. Combines deterministic routing with LLM fallback,
state-of-the-art quality gates, and evidence-based certification.

Responsibilities (only):
  1. Accept a file upload from the user.
  2. Copy it to the uploads/ staging directory.
  3. Load the DataFrame via loader.py.
  4. Compute the DataProfile via analyst.py.
  5. Run trust certification (contracts, gates, outlier diagnostics, consistency checks).
  6. Run the agent pipeline (load → EDA → report → summary) via agent.py (if trust gates pass).
  7. Generate preprocessed dataset (impute → deduplicate → outlier cap).
  8. Render all results as markdown via ui.py with quality score and evidence.
  9. Export the analyzed dataset and evidence ledger for download.

All business logic lives in analyst.py / tools.py / agent.py / trust.py.
All rendering logic lives in ui.py.
This file is intentionally minimal.
"""

import os
import socket
import uuid
from pathlib import Path

import gradio as gr

from agent import build_agent
from analyst import preprocess, profile
from loader import SUPPORTED_EXTENSIONS, load_dataframe
from trust import (
    build_evidence_ledger,
    certify_dataset,
    compute_outlier_diagnostics,
    compute_significant_correlations,
)
from ui import build_eda_panel, build_load_panel, build_report_panel, build_summary_panel

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
ANALYZED_DIR = BASE_DIR / "analyzed"
UPLOAD_DIR.mkdir(exist_ok=True)
ANALYZED_DIR.mkdir(exist_ok=True)

# Build the agent once at startup (loads LLM, tools, checkpointer)
_agent = build_agent()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _ask(session_id: str, question: str) -> str:
    """Send one question to the hybrid agent and return the reply text."""
    config = {"configurable": {"thread_id": session_id}}
    result = _agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config=config,
    )
    return result["messages"][-1].content


def run_pipeline(uploaded_file, session_id: str):
    """Main pipeline called by the Gradio button click.

    Returns a 6-tuple:
        (status_md, load_md, eda_md, report_md, summary_md, download_path)
    """
    _ERR = ("", "", "", "", "", None)

    if uploaded_file is None:
        return ("No file uploaded.", *_ERR[1:])

    src = Path(uploaded_file)
    if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return (f"Unsupported file type '{src.suffix}'. Allowed: {allowed}", *_ERR[1:])

    # --- Stage the upload ---
    job_id = uuid.uuid4().hex
    upload_path = UPLOAD_DIR / f"{job_id}_{src.name}"
    upload_path.write_bytes(src.read_bytes())

    # --- Load & profile ---
    try:
        df = load_dataframe(upload_path)
    except Exception as e:
        return (f"Failed to read file: {e}", *_ERR[1:])

    p = profile(df)

    # --- Trust layer: significance, evidence ledger, and gate-based verdict ---
    sig_corr = compute_significant_correlations(df)
    certification = certify_dataset(df, p, sig_corr)
    outlier_diag = compute_outlier_diagnostics(df)
    evidence_ledger = build_evidence_ledger(p, sig_corr, outlier_diag, certification)

    # --- Persist preprocessed dataset (impute + de-duplicate + outlier capping) ---
    analyzed_df, prep = preprocess(df)
    analyzed_path = ANALYZED_DIR / f"{job_id}_analyzed.csv"
    analyzed_df.to_csv(analyzed_path, index=False)

    ledger_path = ANALYZED_DIR / f"{job_id}_evidence.json"
    ledger_path.write_text(__import__("json").dumps(evidence_ledger, indent=2), encoding="utf-8")

    # --- Run agent pipeline only if trust gates allow it ---
    # Use a per-job session so conversations don't bleed across uploads.
    session = (session_id or "default").strip() + "-" + job_id
    dataset_ref = str(upload_path.relative_to(BASE_DIR)).replace("\\", "/")
    if not certification.blocked:
        _ask(session, f"Load the dataset from {dataset_ref}")
        _ask(session, f"Perform exploratory data analysis on {dataset_ref}")
        _ask(session, f"Generate a full insights report for {dataset_ref}")
        _ask(session, f"Give an executive summary for {dataset_ref}")

    # --- Build UI panels ---
    failed_gates = [g for g in certification.gates if not g.passed]
    failed_gate_text = (
        ", ".join(f"{g.name}({g.severity})" for g in failed_gates[:4])
        if failed_gates
        else "none"
    )

    status_md = (
        f"### Analysis Complete\n"
        f"- **Job:** `{job_id}`\n"
        f"- **File:** {src.name}\n"
        f"- **Shape:** {p.rows:,} rows \u00d7 {p.cols} columns\n"
        f"- **Missing cells:** {p.missing_total:,} ({p.missing_pct}%)\n"
        f"- **Duplicate rows:** {p.duplicate_rows:,} ({p.duplicate_pct}%)\n"
        f"- **Outlier columns flagged:** {len(p.outliers_by_col)}\n"
        f"- **Trust verdict:** {certification.verdict} ({certification.confidence} confidence)\n"
        f"- **Quality score:** {certification.quality_score}/100\n"
        f"- **Auto-blocked:** {'Yes' if certification.blocked else 'No'}\n"
        f"- **Significant correlations (FDR-adjusted):** {len(sig_corr)}\n"
        f"- **Failed gates:** {failed_gate_text}\n"
        f"- **Preprocessing:** missing {prep['missing_cells_before']:,}→{prep['missing_cells_after']:,}, "
        f"duplicates removed {prep['duplicates_removed']:,}, outliers capped {prep['outliers_capped']:,}\n"
        f"- **Evidence ledger:** {ledger_path.name}"
    )
    load_md = build_load_panel(p, src.name, job_id)
    eda_md = build_eda_panel(p)
    report_md = build_report_panel(df, p, sig_corr)
    summary_md = build_summary_panel(p, certification)

    if certification.blocked:
        report_md = (
            "### Insights Report Blocked\n\n"
            "Automated insight generation was blocked by trust gates.\n\n"
            "Review failed gates in the status panel and fix data quality/contract issues before rerun."
        )
        summary_md = (
            "### Executive Summary Blocked\n\n"
            f"Dataset marked **{certification.verdict}** with score **{certification.quality_score}/100**."
        )

    return status_md, load_md, eda_md, report_md, summary_md, str(analyzed_path)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="DataPilot Sentinel") as demo:
    gr.Markdown("# DataPilot Sentinel")
    gr.Markdown(
        "**Trust-first AI data analyst.** Upload a raw dataset (CSV, Excel, JSON, SQL, SQLite) "
        "→ automated EDA with quality gates → auditable insights → download cleaned dataset + evidence ledger."
    )

    with gr.Row():
        file_input = gr.File(
            label="Upload dataset",
            file_count="single",
            type="filepath",
        )
        session_input = gr.Textbox(label="Session ID (optional)", value="default")

    run_btn = gr.Button("Analyse Dataset", variant="primary")

    status_md = gr.Markdown()
    load_box = gr.Markdown(label="Dataset Profile")
    eda_box = gr.Markdown(label="EDA")
    report_box = gr.Markdown(label="Insights Report")
    summary_box = gr.Markdown(label="Executive Summary")
    download_file = gr.File(label="Download cleaned dataset (CSV)")

    run_btn.click(
        fn=run_pipeline,
        inputs=[file_input, session_input],
        outputs=[status_md, load_box, eda_box, report_box, summary_box, download_file],
        api_name=False,   # prevents gradio_client schema crash on public links
    )

demo.queue(default_concurrency_limit=2)


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    preferred_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    share_public = os.getenv("GRADIO_SHARE", "false").strip().lower() in {"1", "true", "yes", "y"}

    # Auto-scan for a free port
    selected_port = preferred_port
    for port in range(preferred_port, preferred_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                selected_port = port
                break

    demo.launch(
        server_port=selected_port,
        share=share_public,
        show_error=True,
    )
