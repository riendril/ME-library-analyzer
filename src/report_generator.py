"""
Report generation module for chord library analysis.

This module provides functionality to generate HTML summary reports
from experimental results and visualization outputs.
"""

import logging
from pathlib import Path
from typing import Dict

from src.metrics import ExperimentResults

logger = logging.getLogger(__name__)


def generate_html_report(
    results: ExperimentResults,
    plot_paths: Dict[str, Path],
    output_path: str,
    title: str,
    open_automatically: bool,
) -> Path:
    """Generate an HTML summary report with embedded plots and result tables.

    Args:
        results: Experiment results to summarize
        plot_paths: Dictionary mapping plot names to their file paths
        output_path: Path to save HTML file
        title: Title for the HTML report
        open_automatically: Whether to open the report in a browser

    Returns:
        Path to the generated HTML file
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    logger.info("📄 Generating HTML report...")

    # Build HTML document
    html_parts = []

    # HTML header with CSS
    html_parts.append(
        f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 40px;
            background: #f8f9fa;
            color: #2c3e50;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 40px;
            border-bottom: 2px solid #95a5a6;
            padding-bottom: 5px;
        }}
        h3 {{
            color: #7f8c8d;
        }}
        .plot-container {{
            background: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
            background: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        th {{
            background-color: #3498db;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: bold;
        }}
        td {{
            padding: 10px;
            border-bottom: 1px solid #ecf0f1;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .summary-stats {{
            background: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 15px 0;
        }}
        .stat-box {{
            background: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            text-align: center;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
            color: #2c3e50;
        }}
        .stat-label {{
            font-size: 12px;
            color: #7f8c8d;
            margin-top: 5px;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <p><strong>Generated:</strong> {output_file.name}</p>
"""
    )

    # Summary statistics
    html_parts.append("<h2>Summary Statistics</h2>")
    html_parts.append('<div class="summary-stats">')

    # Calculate overall statistics
    n_libraries = len(set((m.token_set_name, m.library_size) for m in results.metrics))
    n_corpora = len(set(m.corpus_name for m in results.metrics))
    n_evaluations = len(results.metrics)

    # Best performance
    best_metric = max(results.metrics, key=lambda m: m.relative_input_reduction)

    html_parts.append('<div class="stat-grid">')
    html_parts.append(
        f"""
        <div class="stat-box">
            <div class="stat-value">{n_libraries}</div>
            <div class="stat-label">Libraries Evaluated</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{n_corpora}</div>
            <div class="stat-label">Test Corpora</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{n_evaluations}</div>
            <div class="stat-label">Total Evaluations</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{best_metric.relative_input_reduction * 100:.2f}%</div>
            <div class="stat-label">Best R% ({best_metric.library_name} on {best_metric.corpus_name})</div>
        </div>
    """
    )
    html_parts.append("</div></div>")

    # Visualizations
    html_parts.append("<h2>Visualizations</h2>")

    for plot_name, plot_path in sorted(plot_paths.items()):
        if plot_path.exists():
            # Make path relative to HTML file
            rel_path = plot_path.relative_to(output_file.parent)

            html_parts.append(f'<div class="plot-container">')
            html_parts.append(f"<h3>{plot_name}</h3>")
            html_parts.append(f'<img src="{rel_path}" alt="{plot_name}">')
            html_parts.append("</div>")

    # Baseline table (corpus lengths - same for all libraries)
    html_parts.append("<h2>Baseline Segmentation (No Chords)</h2>")
    html_parts.append("<table>")
    html_parts.append(
        """
        <tr>
            <th>Corpus</th>
            <th>Baseline Segments (Character Count)</th>
        </tr>
    """
    )

    # Get unique corpus baseline values
    corpus_baselines = {}
    for metric in results.metrics:
        if metric.corpus_name not in corpus_baselines:
            corpus_baselines[metric.corpus_name] = metric.corpus_length

    for corpus_name in sorted(corpus_baselines.keys()):
        html_parts.append(
            f"""
            <tr>
                <td>{corpus_name}</td>
                <td>{corpus_baselines[corpus_name]:,}</td>
            </tr>
        """
        )

    html_parts.append("</table>")

    # Get all unique library sizes and token sets
    all_sizes = sorted(set(m.library_size for m in results.metrics))
    all_token_sets = sorted(set(m.token_set_name for m in results.metrics))
    all_corpora = sorted(set(m.corpus_name for m in results.metrics))

    # Create a lookup structure: size -> token_set -> corpus -> metrics
    metrics_lookup = {}
    for metric in results.metrics:
        size = metric.library_size
        token_set = metric.token_set_name
        corpus = metric.corpus_name

        if size not in metrics_lookup:
            metrics_lookup[size] = {}
        if token_set not in metrics_lookup[size]:
            metrics_lookup[size][token_set] = {}
        metrics_lookup[size][token_set][corpus] = metric

    # Create one table per library size
    for size in all_sizes:
        html_parts.append(f"<h2>Library Size N = {size}</h2>")
        html_parts.append("<table>")

        # Header row with corpora as columns
        html_parts.append("<tr>")
        html_parts.append("<th>Token Set</th>")
        for corpus in all_corpora:
            html_parts.append(f"<th>{corpus}</th>")
        html_parts.append("</tr>")

        # One row per token set
        for token_set in all_token_sets:
            html_parts.append("<tr>")
            html_parts.append(f"<td><strong>{token_set}</strong></td>")

            # One cell per corpus
            for corpus in all_corpora:
                if (
                    size in metrics_lookup
                    and token_set in metrics_lookup[size]
                    and corpus in metrics_lookup[size][token_set]
                ):

                    metric = metrics_lookup[size][token_set][corpus]
                    cell_content = f"""
                        R: {metric.relative_input_reduction * 100:.2f}%<br>
                        R̄: {metric.avg_reduction_per_chord * 100:.4f}%<br>
                        Segments: {metric.optimal_segmentation_length:,}
                    """
                    html_parts.append(f"<td>{cell_content}</td>")
                else:
                    html_parts.append("<td>—</td>")

            html_parts.append("</tr>")

        html_parts.append("</table>")

    # HTML footer
    html_parts.append(
        """
</body>
</html>
"""
    )

    # Write HTML file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("".join(html_parts))

    logger.info(f"✓ Saved HTML report: {output_file}")

    # Open in browser if requested
    if open_automatically:
        import webbrowser

        webbrowser.open(output_file.resolve().as_uri())
        logger.info("🌐 Opened report in browser")

    return output_file
