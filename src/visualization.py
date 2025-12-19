"""
Visualization module for chord library analysis results.

This module provides functionality to generate plots for a paper
All plots use matplotlib with an academic color scheme optimized for papers.
"""

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from src.metrics import ExperimentResults
from src.shared_types import ChordLibrary

logger = logging.getLogger(__name__)

# Mapping from token_set_name to library short name
TOKEN_SET_TO_LIBRARY = {
    "SC": "LC",
    "S1": "L1",
    "S2": "L2",
    "S3": "L3",
}

# Academic color palette (colorblind-friendly)
# Note: These colors are chosen to be distinct and work in both color and grayscale
# They are consistent with matplotlib's default academic color scheme (tab10)
# Blue (#1f77b4) and Orange (#ff7f0e) are also used in TikZ figures in the paper
COLORS = {
    "LC": "#d62728",  # Red - CharaChorder library (baseline)
    "L1": "#1f77b4",  # Blue - Generated library 1
    "L2": "#ff7f0e",  # Orange - Generated library 2
    "L3": "#2ca02c",  # Green - Generated library 3
}

# Marker styles for line plots
MARKERS = {
    "LC": "D",
    "L1": "o",
    "L2": "s",
    "L3": "^",
}

# Default figure parameters
FIGURE_SIZE_SINGLE = (8, 6)


def generate_all_plots(
    results: ExperimentResults,
    output_dir: str,
    file_type: str,
    dpi: int,
    libraries: List[ChordLibrary],
    target_size: int,
) -> Dict[str, Path]:
    """Generate all visualization plots.

    Args:
        results: Experiment results to visualize
        output_dir: Directory to save plots
        file_type: Output format ('svg', 'png', 'pdf')
        dpi: Resolution for raster formats
        libraries: List of chord libraries (required for token usage and spectrum plots)
        target_size: Library size to analyze (e.g., 500)

    Returns:
        Dictionary mapping plot names to output file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("📊 Generating visualizations...")

    plot_paths = {}

    # Graph 1: Violin plot - R% distribution by corpus and library
    logger.info("   Creating Graph 1: R% Distribution (Violin Plot)")
    fig = plot_reduction_violin(results, target_size)
    path = output_path / f"graph1_reduction_violin.{file_type}"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    plot_paths["graph1"] = path
    logger.info(f"   ✓ Saved: {path}")

    # Graph 2: CV comparison across libraries and corpora
    logger.info("   Creating Graph 2: Coefficient of Variation Comparison")
    fig = plot_cv_comparison(results, target_size)
    path = output_path / f"graph2_cv_comparison.{file_type}"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    plot_paths["graph2"] = path
    logger.info(f"   ✓ Saved: {path}")

    # Graph 3: Token composition and usage analysis
    if libraries:
        logger.info("   Creating Graph 3: Token Composition and Usage")
        fig = plot_token_composition_and_usage(results, libraries, target_size)
        path = output_path / f"graph3_token_usage.{file_type}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        plot_paths["graph3"] = path
        logger.info(f"   ✓ Saved: {path}")

        # Graph 4: Token value spectrum with corpus small multiples (semi-log)
        logger.info("   Creating Graph 4: Token Value Spectrum by Corpus (Semi-Log)")
        fig = plot_token_value_spectrum_semilog(results, libraries, target_size)
        path = output_path / f"graph4_token_value_spectrum_semilog.{file_type}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        plot_paths["graph4"] = path
        logger.info(f"   ✓ Saved: {path}")

        # Graph 5: Token value spectrum with corpus small multiples (log-log)
        logger.info("   Creating Graph 5: Token Value Spectrum by Corpus (Log-Log)")
        fig = plot_token_value_spectrum_by_corpus(results, libraries, target_size)
        path = output_path / f"graph5_token_value_spectrum_loglog.{file_type}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        plot_paths["graph5"] = path
        logger.info(f"   ✓ Saved: {path}")

    logger.info(f"✅ Generated {len(plot_paths)} plots")
    return plot_paths


def aggregate_cv_by_corpus_and_library(
    results: ExperimentResults, target_size: int
) -> Dict[str, Dict[str, float]]:
    """Aggregate coefficient of variation by corpus and library.

    Args:
        results: Experiment results
        target_size: Library size to analyze

    Returns:
        Nested dict: corpus_name -> library_name -> cv_percentage
    """
    aggregated = {}

    for metric in results.metrics:
        if metric.library_size != target_size:
            continue

        corpus = metric.corpus_name
        library = TOKEN_SET_TO_LIBRARY.get(metric.token_set_name, metric.token_set_name)

        if corpus not in aggregated:
            aggregated[corpus] = {}

        # Use CV from metric if available, otherwise set to 0
        cv = metric.coefficient_of_variation if metric.coefficient_of_variation else 0.0
        aggregated[corpus][library] = cv

    return aggregated


def plot_reduction_violin(results: ExperimentResults, target_size: int) -> Figure:
    """Graph 1: Violin plot showing R% distribution by corpus and library.

    Shows the distribution of relative input reduction across chunks for each
    library on each corpus, revealing the shape and variance of performance.

    Args:
        results: Experiment results
        target_size: Library size to analyze (e.g., 500)

    Returns:
        Matplotlib figure
    """
    # Collect all R values across chunks for each corpus-library combination
    # We need to get the individual chunk values, not just aggregated statistics
    data_by_corpus_and_lib = defaultdict(lambda: defaultdict(list))

    for metric in results.metrics:
        if metric.library_size != target_size:
            continue

        corpus = metric.corpus_name
        library = TOKEN_SET_TO_LIBRARY.get(metric.token_set_name, metric.token_set_name)

        # Use actual chunk reductions if available
        if metric.chunk_reductions:
            data_by_corpus_and_lib[corpus][library] = metric.chunk_reductions
        else:
            # Fallback for non-chunked data
            data_by_corpus_and_lib[corpus][library] = [metric.relative_input_reduction]

    if not data_by_corpus_and_lib:
        logger.warning(f"No data available for library size {target_size}")
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SINGLE)
        ax.text(
            0.5,
            0.5,
            f"No data available for N={target_size}",
            ha="center",
            va="center",
            fontsize=14,
        )
        return fig

    # Get sorted lists of corpora and libraries
    corpora = sorted(data_by_corpus_and_lib.keys())
    # Define explicit library order
    libraries = [
        lib
        for lib in ["LC", "L1", "L2", "L3"]
        if any(lib in corpus_data for corpus_data in data_by_corpus_and_lib.values())
    ]

    # Set up the plot
    fig, ax = plt.subplots(figsize=(12, 6))

    # Prepare data for violin plots
    n_corpora = len(corpora)
    n_libs = len(libraries)
    width = 0.8 / n_libs
    x_positions = np.arange(n_corpora)

    # Create violin plots for each library
    for i, library in enumerate(libraries):
        # Collect data for this library across all corpora
        data_for_violins = []
        positions = []
        ci_data = []  # Store CI bounds for each corpus

        for j, corpus in enumerate(corpora):
            values = data_by_corpus_and_lib[corpus].get(library, [])
            if values:
                data_for_violins.append(
                    [v * 100 for v in values]
                )  # Convert to percentage
            else:
                data_for_violins.append([0])

            offset = (i - n_libs / 2 + 0.5) * width
            positions.append(x_positions[j] + offset)

            # Get CI bounds for this corpus-library if available
            # Need to reverse lookup: library -> token_set_name
            token_set_name = next(
                (ts for ts, lib in TOKEN_SET_TO_LIBRARY.items() if lib == library),
                library,
            )
            matching_metric = next(
                (
                    m
                    for m in results.metrics
                    if m.corpus_name == corpus
                    and m.token_set_name == token_set_name
                    and m.library_size == target_size
                ),
                None,
            )
            if matching_metric and matching_metric.confidence_interval_95:
                ci_lower, ci_upper = matching_metric.confidence_interval_95
                ci_data.append((ci_lower * 100, ci_upper * 100))
            else:
                ci_data.append(None)

        # Create violin plot for this library
        parts = ax.violinplot(
            data_for_violins,
            positions=positions,
            widths=width * 0.8,
            showmeans=False,
            showextrema=False,
        )

        # Style the violins with library color
        color = COLORS.get(library)
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.6)
            pc.set_edgecolor("black")
            pc.set_linewidth(1)

        # Add raw data points (strip plot)
        for idx, (pos, data) in enumerate(zip(positions, data_for_violins)):
            if len(data) > 0 and not (len(data) == 1 and data[0] == 0):
                # Add random jitter to x position across the violin width
                np.random.seed(42 + idx)  # Reproducible jitter
                jitter = np.random.normal(0, width * 0.12, len(data))
                ax.scatter(
                    [pos] * len(data) + jitter,
                    data,
                    color=color,
                    s=8,
                    alpha=0.4,
                    zorder=10,
                    edgecolors="none",
                )

        # Add 95% CI markers as error bars centered on the mean
        for idx, (pos, ci, data) in enumerate(
            zip(positions, ci_data, data_for_violins)
        ):
            if ci and len(data) > 0:
                ci_lower, ci_upper = ci
                mean_val = np.mean(data)
                # Draw error bar for CI in black
                ax.errorbar(
                    pos,
                    mean_val,
                    yerr=[[mean_val - ci_lower], [ci_upper - mean_val]],
                    fmt="o",
                    color="black",
                    markersize=5,
                    capsize=4,
                    capthick=1.5,
                    linewidth=1.5,
                    alpha=0.9,
                    zorder=13,
                )

        # Create a dummy plot for the legend
        ax.plot([], [], color=color, linewidth=4, label=library, alpha=0.7)

    # Add 95% CI to legend (separate from libraries, shown in black)
    ax.errorbar(
        [],
        [],
        yerr=1,
        fmt="o",
        color="black",
        markersize=5,
        capsize=4,
        capthick=1.5,
        linewidth=1.5,
        alpha=0.9,
        label="95% CI",
    )

    # Formatting
    ax.set_xlabel("Corpus", fontsize=13, fontweight="bold")
    ax.set_ylabel("Relative Input Reduction R (%)", fontsize=13, fontweight="bold")
    ax.set_title(
        f"Input Reduction Distribution Across Chunks",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(corpora, fontsize=12)
    ax.tick_params(axis="y", labelsize=11)

    # Create two separate legends: one for libraries, one for CI
    handles, labels = ax.get_legend_handles_labels()

    # Separate library handles from CI handle
    library_handles = []
    library_labels = []
    ci_handles = []
    ci_labels = []

    for handle, label in zip(handles, labels):
        if label == "95% CI":
            ci_handles.append(handle)
            ci_labels.append(label)
        else:
            library_handles.append(handle)
            library_labels.append(label)

    # Create library legend with title on the left
    legend1 = ax.legend(
        library_handles,
        library_labels,
        title="Library",
        title_fontsize=12,
        fontsize=11,
        loc="upper left",
        framealpha=0.95,
    )
    ax.add_artist(legend1)  # Keep first legend when adding second

    # Create CI legend without title on the lower left to avoid overlap
    ax.legend(
        ci_handles,
        ci_labels,
        fontsize=11,
        loc="lower left",
        framealpha=0.95,
    )
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    return fig


def plot_cv_comparison(results: ExperimentResults, target_size: int) -> Figure:
    """Graph 2: Coefficient of variation comparison across libraries and corpora.

    Shows the stability of performance (CV%) for each library on each corpus,
    where lower CV indicates more consistent performance across chunks.

    Args:
        results: Experiment results
        target_size: Library size to analyze

    Returns:
        Matplotlib figure
    """
    # Aggregate data
    aggregated = aggregate_cv_by_corpus_and_library(results, target_size)

    if not aggregated:
        logger.warning(f"No data available for library size {target_size}")
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SINGLE)
        ax.text(
            0.5,
            0.5,
            f"No data available for N={target_size}",
            ha="center",
            va="center",
            fontsize=14,
        )
        return fig

    # Get sorted lists of corpora and libraries
    corpora = sorted(aggregated.keys())
    # Define explicit library order
    libraries = [
        lib
        for lib in ["LC", "L1", "L2", "L3"]
        if any(lib in corpus_data for corpus_data in aggregated.values())
    ]

    # Set up the plot - adjusted for single column width
    fig, ax = plt.subplots(figsize=(8, 5))

    # Bar positioning with thinner bars for single column
    n_corpora = len(corpora)
    x_positions = np.arange(n_corpora)

    # Plot bars for each library with reduced width for better single-column fit
    width = 0.15  # Thinner bars instead of 0.8 / len(libraries)
    for i, library in enumerate(libraries):
        cvs = []

        for corpus in corpora:
            if library in aggregated[corpus]:
                cvs.append(aggregated[corpus][library])
            else:
                cvs.append(0)

        # Calculate offset for grouped bars
        offset = (i - len(libraries) / 2 + 0.5) * width

        # Plot bars for this library
        ax.bar(
            x_positions + offset,
            cvs,
            width,
            label=library,
            color=COLORS.get(library),
        )

    # Formatting - increased text sizes for single column
    ax.set_xlabel("Corpus", fontsize=14, fontweight="bold")
    ax.set_ylabel("Coefficient of Variation (%)", fontsize=14, fontweight="bold")
    ax.set_title(
        f"Performance Stability Across Corpora",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(corpora, fontsize=13)
    ax.tick_params(axis="y", labelsize=12)
    ax.legend(
        fontsize=12,
        title="Library",
        title_fontsize=13,
        loc="upper left",
        framealpha=0.95,
    )
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    # Set y-axis to start at 0
    ax.set_ylim(bottom=0)

    # Add annotation explaining CV with increased font size
    ax.text(
        0.98,
        0.98,
        "Lower CV = more stable performance",
        transform=ax.transAxes,
        fontsize=11,
        style="italic",
        ha="right",
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="white", alpha=0.8, edgecolor="gray"
        ),
    )

    fig.tight_layout()
    return fig


def plot_token_composition_and_usage(
    results: ExperimentResults, libraries: List[ChordLibrary], target_size: int
) -> Figure:
    """Graph 3: Token composition analysis showing token origins.

    Shows a single plot with stacked bars displaying where tokens in each
    library come from (L1, L2, LC, or unique).

    Args:
        results: Experiment results
        libraries: List of chord libraries
        target_size: Library size to analyze

    Returns:
        Matplotlib figure
    """
    # Filter libraries to target size
    libs_at_size = [lib for lib in libraries if lib.target_size == target_size]

    if not libs_at_size:
        logger.warning(f"No libraries found with size {target_size}")
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SINGLE)
        ax.text(
            0.5,
            0.5,
            f"No data available for N={target_size}",
            ha="center",
            va="center",
            fontsize=14,
        )
        return fig

    # Create figure with single plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # For each library, determine token origins
    composition_data = {}
    for lib in libs_at_size:
        token_set = lib.token_set_name
        library_name = TOKEN_SET_TO_LIBRARY.get(token_set, token_set)
        token_strings = {token.token_info.string for token in lib.tokens}

        # Get reference sets for comparison
        s1_lib = next((l for l in libs_at_size if l.token_set_name == "S1"), None)
        s1_tokens = (
            {token.token_info.string for token in s1_lib.tokens} if s1_lib else set()
        )

        s2_lib = next((l for l in libs_at_size if l.token_set_name == "S2"), None)
        s2_tokens = (
            {token.token_info.string for token in s2_lib.tokens} if s2_lib else set()
        )

        sc_lib = next((l for l in libs_at_size if l.token_set_name == "SC"), None)
        sc_tokens = (
            {token.token_info.string for token in sc_lib.tokens} if sc_lib else set()
        )

        # Determine origin of each token based on the library type
        if token_set == "SC":
            # LC is all unique by definition
            composition_data[library_name] = {"Unique": len(token_strings)}
        elif token_set == "S1":
            # L1 may have tokens from LC
            from_sc = len(token_strings & sc_tokens)
            unique = len(token_strings - sc_tokens)
            composition_data[library_name] = {
                "From LC": from_sc,
                "Unique": unique,
            }
        elif token_set == "S2":
            # L2 may have tokens from L1 and LC
            from_s1 = len((token_strings & s1_tokens) - sc_tokens)
            from_sc = len(token_strings & sc_tokens)
            unique = len(token_strings - s1_tokens - sc_tokens)
            composition_data[library_name] = {
                "From L1": from_s1,
                "From LC": from_sc,
                "Unique": unique,
            }
        elif token_set == "S3":
            # L3 may have tokens from L1, L2, and LC
            # Priority: LC > L1 > L2 > Unique (count each token only once)
            from_sc = len(token_strings & sc_tokens)
            from_s1_only = len((token_strings & s1_tokens) - sc_tokens)
            from_s2_only = len((token_strings & s2_tokens) - s1_tokens - sc_tokens)
            unique = len(token_strings - s1_tokens - s2_tokens - sc_tokens)
            composition_data[library_name] = {
                "From L1": from_s1_only,
                "From L2": from_s2_only,
                "From LC": from_sc,
                "Unique": unique,
            }

    # Plot composition bars
    # Define explicit library order
    all_libraries_ordered = ["LC", "L1", "L2", "L3"]
    libraries_present = [
        lib for lib in all_libraries_ordered if lib in composition_data
    ]
    x_pos = np.arange(len(libraries_present))

    # Define colors for composition categories
    # Light tones for inherited tokens, normal brightness for unique
    comp_colors = {
        "From LC": "#ff9999",  # Light red (lighter than LC's #d62728)
        "From L1": "#a6cee3",  # Light blue (lighter than L1's #1f77b4)
        "From L2": "#ffcc99",  # Light orange (lighter than L2's #ff7f0e)
        "Unique": None,  # Will be set per library below
    }

    # Stack bars in consistent order - Unique tokens first, then "From" entries
    category_order = ["Unique", "From LC", "From L1", "From L2"]
    bottom_values = np.zeros(len(libraries_present))

    # Track which categories are actually used
    legend_handles = []
    legend_labels = []

    for category in category_order:
        heights = []
        for lib in libraries_present:
            heights.append(composition_data[lib].get(category, 0))

        if any(h > 0 for h in heights):
            # For "Unique", use the library's main color
            if category == "Unique":
                # Create a bar for each library with its own color
                for idx, lib in enumerate(libraries_present):
                    if composition_data[lib].get(category, 0) > 0:
                        bar = ax.bar(
                            x_pos[idx],
                            composition_data[lib][category],
                            bottom=bottom_values[idx],
                            color=COLORS.get(lib),
                            alpha=0.9,
                        )
                        # Add to legend with just library name (no "Unique to" prefix)
                        if lib not in legend_labels:
                            legend_handles.append(bar)
                            legend_labels.append(lib)
            else:
                bar = ax.bar(
                    x_pos,
                    heights,
                    bottom=bottom_values,
                    color=comp_colors[category],
                    alpha=0.9,
                )
                legend_handles.append(bar)
                legend_labels.append(category)
            bottom_values += np.array(heights)

    # Formatting
    ax.set_xlabel("Library", fontsize=13, fontweight="bold")
    ax.set_ylabel("Token Count", fontsize=13, fontweight="bold")
    ax.set_title(
        f"Token Composition by Origin",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(libraries_present, fontsize=12)
    ax.tick_params(axis="y", labelsize=11)

    # Create custom legend with proper labels and colors
    ax.legend(
        legend_handles,
        legend_labels,
        fontsize=11,
        title_fontsize=12,
        loc="upper left",
        framealpha=0.95,
    )
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    return fig


def _create_spectrum_plot(
    results: ExperimentResults,
    libraries: List[ChordLibrary],
    target_size: int,
    log_x: bool = True,
    log_y: bool = True,
) -> Figure:
    """Helper function to create token value spectrum plots.

    Args:
        results: Experiment results
        libraries: List of chord libraries
        target_size: Library size to analyze
        log_x: Whether to use logarithmic x-axis
        log_y: Whether to use logarithmic y-axis

    Returns:
        Matplotlib figure with small multiples
    """
    # Get all unique corpora from results
    corpora = sorted(set(m.corpus_name for m in results.metrics))
    n_corpora = len(corpora)

    # Calculate grid dimensions
    n_cols = 2
    n_rows = (n_corpora + n_cols - 1) // n_cols

    # Match figure proportions to small multiples pattern (5 * n_cols, 4 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes_flat = axes.flatten() if n_corpora > 1 else [axes]

    # Filter libraries to target size
    libs_at_size = [lib for lib in libraries if lib.target_size == target_size]

    if not libs_at_size:
        logger.warning(f"No libraries found with size {target_size}")
        fig.text(
            0.5,
            0.5,
            f"No data available for N={target_size}",
            ha="center",
            va="center",
            fontsize=14,
        )
        return fig

    # For each corpus, plot the token value distribution
    for idx, corpus_name in enumerate(corpora):
        ax = axes_flat[idx]

        # Get metrics for this corpus at the target size
        corpus_metrics = [
            m
            for m in results.metrics
            if m.corpus_name == corpus_name and m.library_size == target_size
        ]

        if not corpus_metrics:
            ax.text(
                0.5,
                0.5,
                f"No data for {corpus_name}",
                ha="center",
                va="center",
                fontsize=10,
            )
            continue

        # For each library, plot the value spectrum
        # Use explicit library order instead of alphabetical sort
        library_order = ["LC", "L1", "L2", "L3"]
        ordered_libs = sorted(
            libs_at_size,
            key=lambda l: (
                library_order.index(
                    TOKEN_SET_TO_LIBRARY.get(l.token_set_name, l.token_set_name)
                )
                if TOKEN_SET_TO_LIBRARY.get(l.token_set_name, l.token_set_name)
                in library_order
                else 999
            ),
        )
        for lib in ordered_libs:
            # Find the corresponding metric to get actual usage on this corpus
            lib_metric = next(
                (m for m in corpus_metrics if m.token_set_name == lib.token_set_name),
                None,
            )

            if not lib_metric:
                continue

            # Get token usage from the metric
            token_usage_dict = {
                tu.token_string: tu.reduction_contribution
                for tu in lib_metric.token_usage
            }

            # Sort tokens by their reduction contribution on this corpus
            tokens_with_scores = []
            for token in lib.tokens:
                score = token_usage_dict.get(token.token_info.string, 0)
                # Include all tokens, even those with 0 contribution
                tokens_with_scores.append((token, score))

            tokens_with_scores.sort(key=lambda x: x[1], reverse=True)

            # Extract ranks and scores
            # For log plots, we need to handle zeros specially
            ranks = list(range(1, len(tokens_with_scores) + 1))
            scores = [score for _, score in tokens_with_scores]

            # Replace zeros with a small positive value for log plotting
            if log_y:
                # Find the minimum non-zero score to determine appropriate floor
                non_zero_scores = [s for s in scores if s > 0]
                if non_zero_scores:
                    min_nonzero = min(non_zero_scores)
                    # Use 1/10th of the minimum non-zero value as floor
                    floor_value = min_nonzero / 10
                    scores = [max(s, floor_value) for s in scores]

            if not scores:
                continue

            # Convert token_set_name to library name for display
            library_name = TOKEN_SET_TO_LIBRARY.get(
                lib.token_set_name, lib.token_set_name
            )

            # Plot scatter
            ax.scatter(
                ranks,
                scores,
                marker=MARKERS.get(library_name, "o"),
                label=library_name,
                color=COLORS.get(library_name),
                s=15,
                alpha=0.6,
            )

        # Add reference power law line (only for log-log plots)
        if log_x and log_y:
            # Get all data points to determine range
            all_data = [
                child for child in ax.get_children() if hasattr(child, "get_offsets")
            ]
            if all_data:
                all_offsets = np.vstack([child.get_offsets() for child in all_data])
                if len(all_offsets) > 0:
                    min_rank = max(1, np.min(all_offsets[:, 0]))
                    max_rank = np.max(all_offsets[:, 0])
                    max_score = np.max(all_offsets[:, 1])

                    ref_ranks = np.logspace(np.log10(min_rank), np.log10(max_rank), 50)
                    ref_scores = max_score * (ref_ranks / min_rank) ** (-1)

                    ax.plot(
                        ref_ranks,
                        ref_scores,
                        "--",
                        color="gray",
                        alpha=0.4,
                        linewidth=1,
                        label="α=-1" if idx == 0 else "",
                        zorder=0,
                    )

        # Formatting
        ax.set_title(corpus_name, fontsize=13, fontweight="bold")
        ax.set_xlabel("Token Rank", fontsize=12)
        ax.set_ylabel("Reduction Contribution", fontsize=12)

        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")

        ax.grid(True, which="both", alpha=0.2, linestyle="--")
        ax.set_axisbelow(True)

        # Increase tick label size
        ax.tick_params(axis="both", which="major", labelsize=11)

        # Only show legend in first subplot
        if idx == 0:
            ax.legend(fontsize=11, title_fontsize=12, loc="upper right")

    # Hide unused subplots
    for idx in range(n_corpora, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    return fig


def plot_token_value_spectrum_by_corpus(
    results: ExperimentResults,
    libraries: List[ChordLibrary],
    target_size: int,
) -> Figure:
    """Graph 5: Token value spectrum with small multiples for each corpus (log-log).

    Creates a grid of log-log plots showing how token value (reduction score)
    distribution varies across different corpora. Each subplot shows all token
    sets for one corpus, revealing whether power-law distributions hold across domains.

    Args:
        results: Experiment results (used to get corpus names and per-corpus metrics)
        libraries: List of chord libraries (used to get token reduction scores)
        target_size: Library size to analyze

    Returns:
        Matplotlib figure with small multiples
    """
    fig = _create_spectrum_plot(results, libraries, target_size, log_x=True, log_y=True)

    # Overall title
    fig.suptitle(
        f"Token Value Distribution Across Corpora (Log-Log)",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    fig.tight_layout()
    return fig


def plot_token_value_spectrum_semilog(
    results: ExperimentResults,
    libraries: List[ChordLibrary],
    target_size: int,
) -> Figure:
    """Graph 4: Token value spectrum with small multiples for each corpus (semi-log).

    Creates a grid of semi-log plots (linear x-axis, log y-axis) showing how token
    value (reduction score) distribution varies across different corpora. This view
    emphasizes the absolute ranking differences rather than power-law relationships.

    Args:
        results: Experiment results (used to get corpus names and per-corpus metrics)
        libraries: List of chord libraries (used to get token reduction scores)
        target_size: Library size to analyze

    Returns:
        Matplotlib figure with small multiples
    """
    fig = _create_spectrum_plot(
        results, libraries, target_size, log_x=False, log_y=True
    )

    # Overall title
    fig.suptitle(
        f"Token Value Distribution Across Corpora (Semi-Log)",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    fig.tight_layout()
    return fig
