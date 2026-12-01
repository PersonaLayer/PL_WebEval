#!/usr/bin/env python3
"""Generate a single-file version of an analysis dashboard.

This script takes an `analysis_output` directory (e.g.
`results/run_20251111_014204kurlySONET/analysis_output`), reads the
`dashboard.html` inside it, and produces **the same dashboard layout and
content**, but with all PNG figures inlined as base64 `data:` URIs.

No extra sections (markdown, CSV, TEX, etc.) are added. The goal is to
have a self-contained HTML file that looks exactly like the original
`dashboard.html`, but does not depend on external image files.
"""

import base64
import sys
from pathlib import Path


def png_to_data_uri(png_path: Path) -> str:
    """Convert a PNG file into a data URI string."""
    with png_path.open("rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def inline_figures(dashboard_html: str, figures_dir: Path) -> str:
    """Replace any occurrences of figures/<name>.png with base64 data URIs."""
    if not figures_dir.exists():
        return dashboard_html

    # Build mapping from filename -> data URI
    mapping = {}
    for png_path in figures_dir.glob("*.png"):
        try:
            mapping[png_path.name] = png_to_data_uri(png_path)
        except Exception as e:
            print(f"Warning: failed to inline {png_path}: {e}")

    # Replace src paths like figures/<name>.png with data URIs
    for filename, uri in mapping.items():
        dashboard_html = dashboard_html.replace(f"figures/{filename}", uri)

    return dashboard_html


def generate_single_html(analysis_dir: Path, output_path: Path | None = None) -> Path:
    """Build a single self-contained dashboard HTML file.

    - Reads `<analysis_dir>/dashboard.html`
    - Inlines `<analysis_dir>/figures/*.png` as base64 images
    - Writes the result to `analysis_output_combined.html` by default
    """

    analysis_dir = analysis_dir.resolve()

    dashboard_path = analysis_dir / "dashboard.html"
    if not dashboard_path.exists():
        raise FileNotFoundError(f"dashboard.html not found in {analysis_dir}")

    dashboard_html = dashboard_path.read_text(encoding="utf-8")

    # Inline figures as base64 data URIs (no other changes)
    dashboard_html = inline_figures(dashboard_html, analysis_dir / "figures")

    if output_path is None:
        output_path = analysis_dir / "analysis_output_combined.html"

    output_path = output_path.resolve()
    output_path.write_text(dashboard_html, encoding="utf-8")

    print(f"Single-file dashboard written to: {output_path}")
    print(f"File size: {len(dashboard_html):,} characters")
    return output_path


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]

    if len(argv) >= 1:
        analysis_dir = Path(argv[0])
    else:
        analysis_dir = Path("results/run_20251111_014204kurlySONET/analysis_output")

    if len(argv) >= 2:
        output_path = Path(argv[1])
    else:
        output_path = None

    if not analysis_dir.exists():
        print(f"Error: analysis directory not found: {analysis_dir}")
        return

    generate_single_html(analysis_dir, output_path)
    print("\nOpen the generated HTML file in your browser to view the dashboard.")


if __name__ == "__main__":
    main()
