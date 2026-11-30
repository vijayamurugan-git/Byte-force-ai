"""Placeholder content generator for autonomous PDF creation.

Provides a clean Markdown document with structured sections and a sample table
when a quick generic/demo report is requested without specific user content.
"""

import random


def _sample_table() -> str:
    """Build a small Markdown metrics table."""
    rows = [
        ("Accuracy", f"{random.uniform(0.82, 0.98):.2f}"),
        ("Precision", f"{random.uniform(0.80, 0.96):.2f}"),
        ("Recall", f"{random.uniform(0.78, 0.95):.2f}"),
    ]
    lines = ["| Metric | Value |", "| --- | --- |"]
    for metric, val in rows:
        lines.append(f"| {metric} | {val} |")
    return "\n".join(lines)


def generate_placeholder_content(title: str = "Autonomous Research Report") -> str:
    """Return a structured placeholder Markdown document for the given title.

    Includes Introduction, Methodology with a sample table, Results, and Conclusion.
    """
    sections = [
        (
            "## Introduction\n"
            f"This is an autonomously generated report titled **{title}**. "
            "It demonstrates end-to-end structured document synthesis and PDF export."
        ),
        (
            "## Methodology\n"
            "The workflow evaluates baseline metrics across a synthetic benchmark.\n\n"
            "### Sample Metrics\n"
            f"{_sample_table()}"
        ),
        (
            "## Results & Observations\n"
            "- Consistent performance across all evaluated dimensions.\n"
            "- Automated formatting, heading hierarchy, and safe line wrapping verified."
        ),
        (
            "## Conclusion\n"
            "This report was generated autonomously by the Multi-Agent Research Studio."
        ),
    ]
    return f"# {title}\n\n" + "\n\n".join(sections)
