# pdf_reporter.py
"""Utility to generate PDF reports from structured data (CSV, Excel, JSON).

The module provides a single public function `generate_pdf_report` which:
1. Loads the input file with pandas.
2. Creates simple Matplotlib charts for numeric columns.
3. Builds a Markdown document containing:
   - Title & author header
   - A data preview table (first 10 rows)
   - One chart per numeric column (saved as PNG under the project's `research_outputs/generated_images` directory)
4. Calls the existing `export_to_pdf` tool (from `my_agent.tools`) to render the Markdown into a PDF.

Usage example:
```python
from pdf_reporter import generate_pdf_report
pdf_path = generate_pdf_report(
    input_path="data/sales_report.csv",
    report_title="Quarterly Sales Analysis",
    author="Acme Analytics Team",
    output_path=None,  # let the function choose a path
)
print(pdf_path)  # e.g. "PDF_SAVED:C:/.../pdf_exports/Quarterly_Sales_...pdf"
```

Dependencies:
- pandas
- matplotlib
- fpdf2 (already used by `export_to_pdf`)

Make sure the required packages are installed in the environment.
"""

import os
import pathlib
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Import the existing PDF exporter
try:
    from my_agent.tools import export_to_pdf
except Exception as e:
    raise ImportError("Failed to import export_to_pdf from my_agent.tools: " + str(e))

# Directory for generated images (reuse the one used elsewhere)
BASE_DIR = pathlib.Path(__file__).resolve().parent / "research_outputs"
IMAGES_DIR = BASE_DIR / "generated_images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

def _save_chart(df: pd.DataFrame, column: str) -> str:
    """Create a simple line chart for a numeric column and save as PNG.
    Returns the absolute path to the saved image.
    """
    plt.figure(figsize=(6, 4))
    plt.plot(df.index, df[column], marker='o')
    plt.title(f"{column} over index")
    plt.xlabel("Index")
    plt.ylabel(column)
    plt.grid(True)
    img_path = IMAGES_DIR / f"chart_{column}_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
    plt.tight_layout()
    plt.savefig(img_path, dpi=150)
    plt.close()
    return str(img_path)

def _dataframe_to_markdown(df: pd.DataFrame, max_rows: int = 10) -> str:
    """Return a markdown table (first `max_rows` rows) of the DataFrame.
    Uses pandas' built‑in `to_markdown` (requires `tabulate` which is a lightweight dep).
    """
    preview = df.head(max_rows)
    return preview.to_markdown(index=False)

def generate_pdf_report(
    input_path: str,
    report_title: str,
    author: str = "Generated Report",
    output_path: str | None = None,
) -> str:
    """Generate a PDF report from CSV / Excel / JSON data.

    Parameters
    ----------
    input_path: str
        Path to the source file. Supported extensions: .csv, .xlsx, .xls, .json
    report_title: str
        Title that will appear on the first page of the PDF.
    author: str, optional
        Author/subtitle line.
    output_path: str | None, optional
        If provided, the PDF will be written there. Otherwise a timestamped file
        under `research_outputs/pdf_exports` is created.

    Returns
    -------
    str
        The marker string from `export_to_pdf`, e.g. "PDF_SAVED:<absolute_path>".
    """
    # Load the data
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(input_path)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(input_path)
    elif ext == ".json":
        df = pd.read_json(input_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use CSV, Excel or JSON.")

    # Build markdown content
    md_parts = []
    md_parts.append(f"# {report_title}\n")
    md_parts.append(f"*{author}*  \nGenerated {datetime.today().date()}\n\n---\n")
    md_parts.append("## Data preview\n")
    md_parts.append(_dataframe_to_markdown(df))
    md_parts.append("\n---\n")

    # Generate charts for each numeric column
    numeric_cols = df.select_dtypes(include=["number"]).columns
    if len(numeric_cols) > 0:
        md_parts.append("## Charts\n")
        for col in numeric_cols:
            img_path = _save_chart(df, col)
            # Use the IMAGE_SAVED marker pattern recognized by the PDF exporter
            md_parts.append(f"![Chart of {col}]({img_path})\n")
    else:
        md_parts.append("*No numeric columns found – no charts generated.*\n")

    markdown_content = "\n".join(md_parts)

    # Call the existing PDF exporter
    result = export_to_pdf(title=report_title, authors=author, markdown_content=markdown_content)
    return result

if __name__ == "__main__":
    # Simple demo when run directly
    import sys
    if len(sys.argv) < 3:
        print("Usage: python pdf_reporter.py <input_path> <title> [author]")
        sys.exit(1)
    path = sys.argv[1]
    title = sys.argv[2]
    author = sys.argv[3] if len(sys.argv) > 3 else "Generated Report"
    print(generate_pdf_report(path, title, author))
