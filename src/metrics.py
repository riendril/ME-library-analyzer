"""
Metrics computation module.

This module provides functionality to:
1. Compute efficiency metrics I, R, and R̄ from the paper (§3.1)
2. Analyze chord performance and value distribution
3. Compute comparative statistics across token sets and corpora
"""

import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from scipy import stats
from src.shared_types import ChordLibrary
from src.text_segmentation import (
    count_token_usage_in_segmentation,
    find_optimal_text_segmentation,
)


@dataclass
class TokenUsageStats:
    """Per-token usage statistics for a library on a specific corpus.

    Represents how a single token performs on a test corpus C_z.
    """

    token_string: str  # The token text
    usage_count: int  # f*(t, C_z) - frequency in optimal segmentation
    segments_replaced: int  # n_s(t) - how many segments this token replaces
    reduction_contribution: int  # f*(t) × (n_s(t) - 1) - segments saved by this token

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "token_string": self.token_string,
            "usage_count": self.usage_count,
            "segments_replaced": self.segments_replaced,
            "reduction_contribution": self.reduction_contribution,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "TokenUsageStats":
        """Create from dictionary after JSON deserialization."""
        return cls(
            token_string=data["token_string"],
            usage_count=data["usage_count"],
            segments_replaced=data["segments_replaced"],
            reduction_contribution=data["reduction_contribution"],
        )


@dataclass
class LibraryMetrics:
    """Metrics for a single library evaluated on a single corpus.

    Represents the evaluation of library L_xy on corpus C_z, with optional
    chunking for deviation analysis. When chunking is enabled, stores aggregated
    statistics across all chunks.
    """

    library_name: str  # e.g., "L_N100_S1"
    library_size: int  # N_x
    token_set_name: str  # e.g., "S1"
    corpus_name: str  # e.g., "reddit"
    corpus_length: int  # I(S0, C_z) - baseline inputs = text length

    # Core metrics from §3.1
    optimal_segmentation_length: int  # I(L_xy, C_z) - sum across chunks if chunked
    relative_input_reduction: float  # R(L_xy, C_z) - mean across chunks if chunked
    avg_reduction_per_chord: float  # R̄(L_xy, C_z)

    # Chunking statistics (None if num_chunks == 1)
    num_chunks: int  # Number of chunks evaluated (1 = full corpus, no chunking)
    chunk_reductions: Optional[List[float]]  # Individual R values for each chunk
    std_dev_reduction: Optional[float]  # Standard deviation of R across chunks
    min_reduction: Optional[float]  # Minimum R across chunks
    max_reduction: Optional[float]  # Maximum R across chunks
    confidence_interval_95: Optional[tuple[float, float]]  # 95% CI for R across chunks
    coefficient_of_variation: Optional[float]  # CV = (std_dev / mean) × 100

    # Construction metadata
    tau: int  # Minimum frequency threshold used for m_tau determination
    min_viable_score: int  # Minimum score threshold for token viability
    min_viable_score_validated: bool  # True if all selected tokens meet threshold

    # Per-token statistics on this corpus (aggregated across chunks if chunked)
    token_usage: List[TokenUsageStats]  # Usage stats for each token in library

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "library_name": self.library_name,
            "library_size": self.library_size,
            "token_set_name": self.token_set_name,
            "corpus_name": self.corpus_name,
            "corpus_length": self.corpus_length,
            "optimal_segmentation_length": self.optimal_segmentation_length,
            "relative_input_reduction": self.relative_input_reduction,
            "avg_reduction_per_chord": self.avg_reduction_per_chord,
            "num_chunks": self.num_chunks,
            "chunk_reductions": self.chunk_reductions,
            "std_dev_reduction": self.std_dev_reduction,
            "min_reduction": self.min_reduction,
            "max_reduction": self.max_reduction,
            "confidence_interval_95": self.confidence_interval_95,
            "coefficient_of_variation": self.coefficient_of_variation,
            "tau": self.tau,
            "min_viable_score": self.min_viable_score,
            "min_viable_score_validated": self.min_viable_score_validated,
            "token_usage": [tu.to_dict() for tu in self.token_usage],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "LibraryMetrics":
        """Create from dictionary after JSON deserialization."""
        return cls(
            library_name=data["library_name"],
            library_size=data["library_size"],
            token_set_name=data["token_set_name"],
            corpus_name=data["corpus_name"],
            corpus_length=data["corpus_length"],
            optimal_segmentation_length=data["optimal_segmentation_length"],
            relative_input_reduction=data["relative_input_reduction"],
            avg_reduction_per_chord=data["avg_reduction_per_chord"],
            num_chunks=data["num_chunks"],
            chunk_reductions=data.get("chunk_reductions"),
            std_dev_reduction=data.get("std_dev_reduction"),
            min_reduction=data.get("min_reduction"),
            max_reduction=data.get("max_reduction"),
            confidence_interval_95=(
                tuple(data["confidence_interval_95"])
                if data.get("confidence_interval_95")
                else None
            ),
            coefficient_of_variation=data.get("coefficient_of_variation"),
            tau=data["tau"],
            min_viable_score=data["min_viable_score"],
            min_viable_score_validated=data["min_viable_score_validated"],
            token_usage=[TokenUsageStats.from_dict(tu) for tu in data["token_usage"]],
        )


@dataclass
class ExperimentResults:
    """Complete results from experimental evaluation."""

    metrics: List[LibraryMetrics]

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "metrics": [m.to_dict() for m in self.metrics],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "ExperimentResults":
        """Create from dictionary after JSON deserialization."""
        return cls(
            metrics=[LibraryMetrics.from_dict(m) for m in data["metrics"]],
        )


def compute_metrics_for_library(
    library: ChordLibrary,
    corpus: str,
    corpus_name: str,
    chunk_size: Optional[int] = None,
    min_chunk_size: Optional[int] = None,
) -> LibraryMetrics:
    """Compute all metrics for a library on a test corpus.

    Implements the metrics from §3.1:
    - I(L_xy, C_z): Total inputs required (Eq. 4)
    - R(L_xy, C_z): Relative reduction (Eq. 5)
    - R̄(L_xy, C_z): Average reduction per chord (Eq. 6)

    If chunk_size is provided, splits corpus into sequential non-overlapping
    chunks and computes aggregated statistics across chunks.

    Args:
        library: Chord library to evaluate
        corpus: Test corpus text
        corpus_name: Name of the corpus (e.g., "reddit")
        chunk_size: Optional size of chunks in characters (None = evaluate full corpus)
        min_chunk_size: Minimum size for a chunk to be included

    Returns:
        LibraryMetrics with aggregated statistics across chunks (if chunked)
    """
    # Create library name
    library_name = f"L_N{library.target_size}_{library.token_set_name}"

    # Build set of library token strings for efficient lookup
    library_token_strings = {token.token_info.string for token in library.tokens}

    # Determine if we should chunk this corpus
    should_chunk = (
        chunk_size is not None
        and min_chunk_size is not None
        and len(corpus) >= min_chunk_size
    )

    if should_chunk:
        # Evaluate on chunks and aggregate
        chunk_reductions = []
        chunk_segmentation_lengths = []
        chunk_token_usage = {token.token_info.string: 0 for token in library.tokens}

        position = 0
        while position < len(corpus):
            # Extract chunk
            chunk_start = position
            chunk_end = min(position + chunk_size, len(corpus))
            chunk_text = corpus[chunk_start:chunk_end]

            # Only evaluate chunks meeting minimum size
            if len(chunk_text) >= min_chunk_size:
                # Compute segmentation for this chunk
                segmentation = find_optimal_text_segmentation(
                    chunk_text, library.tokens
                )
                segmentation_length = len(segmentation.segments)

                # Compute relative reduction for this chunk
                baseline = len(chunk_text)
                reduction = (baseline - segmentation_length) / baseline

                chunk_reductions.append(reduction)
                chunk_segmentation_lengths.append(segmentation_length)

                # Aggregate token usage (only for library tokens, not single characters)
                token_counts = count_token_usage_in_segmentation(segmentation)
                for token_string, count in token_counts.items():
                    if token_string in library_token_strings:
                        chunk_token_usage[token_string] += count

            # Move to next chunk
            position += chunk_size

        # Compute aggregated statistics
        num_chunks = len(chunk_reductions)
        mean_reduction = statistics.mean(chunk_reductions)
        std_dev = statistics.stdev(chunk_reductions) if num_chunks > 1 else 0.0
        min_reduction = min(chunk_reductions)
        max_reduction = max(chunk_reductions)

        # Calculate 95% confidence interval using t-distribution
        if num_chunks > 1:
            confidence_level = 0.95
            degrees_freedom = num_chunks - 1
            t_critical = stats.t.ppf((1 + confidence_level) / 2, degrees_freedom)
            margin_of_error = t_critical * (std_dev / (num_chunks**0.5))
            ci_lower = mean_reduction - margin_of_error
            ci_upper = mean_reduction + margin_of_error
            confidence_interval = (ci_lower, ci_upper)

            # Calculate coefficient of variation (as percentage)
            coefficient_variation = (
                (std_dev / mean_reduction) * 100 if mean_reduction != 0 else 0.0
            )
        else:
            confidence_interval = None
            coefficient_variation = None

        # Total segmentation length across all chunks
        total_segmentation_length = sum(chunk_segmentation_lengths)

        # Build per-token statistics (aggregated across chunks)
        token_usage_stats = []
        for lib_token in library.tokens:
            token_string = lib_token.token_info.string
            usage_count = chunk_token_usage[token_string]
            segments_replaced = lib_token.subsegment_count
            reduction_contribution = usage_count * (segments_replaced - 1)

            usage_stats = TokenUsageStats(
                token_string=token_string,
                usage_count=usage_count,
                segments_replaced=segments_replaced,
                reduction_contribution=reduction_contribution,
            )
            token_usage_stats.append(usage_stats)

    else:
        # Evaluate on full corpus (no chunking)
        baseline_inputs = len(corpus)

        # Compute optimal segmentation
        segmentation = find_optimal_text_segmentation(corpus, library.tokens)
        total_segmentation_length = len(segmentation.segments)

        # Compute relative reduction
        mean_reduction = (baseline_inputs - total_segmentation_length) / baseline_inputs

        # No chunk statistics for full corpus evaluation
        num_chunks = 1
        chunk_reductions = None
        std_dev = None
        min_reduction = None
        max_reduction = None
        confidence_interval = None
        coefficient_variation = None

        # Count token usage (only for library tokens, not single characters)
        token_usage_counts = count_token_usage_in_segmentation(segmentation)

        # Build per-token statistics
        token_usage_stats = []
        for lib_token in library.tokens:
            token_string = lib_token.token_info.string
            usage_count = token_usage_counts.get(token_string, 0)
            segments_replaced = lib_token.subsegment_count
            reduction_contribution = usage_count * (segments_replaced - 1)

            usage_stats = TokenUsageStats(
                token_string=token_string,
                usage_count=usage_count,
                segments_replaced=segments_replaced,
                reduction_contribution=reduction_contribution,
            )
            token_usage_stats.append(usage_stats)

    # Compute average reduction per chord
    avg_reduction_per_chord = mean_reduction / library.target_size

    # Validate that all selected tokens meet min_viable_score threshold
    min_viable_score_validated = all(
        lib_token.token_info.max_score_bound >= library.min_viable_score
        for lib_token in library.tokens
    )

    return LibraryMetrics(
        library_name=library_name,
        library_size=library.target_size,
        token_set_name=library.token_set_name,
        corpus_name=corpus_name,
        corpus_length=len(corpus),
        optimal_segmentation_length=total_segmentation_length,
        relative_input_reduction=mean_reduction,
        avg_reduction_per_chord=avg_reduction_per_chord,
        num_chunks=num_chunks,
        chunk_reductions=chunk_reductions,
        std_dev_reduction=std_dev,
        min_reduction=min_reduction,
        max_reduction=max_reduction,
        confidence_interval_95=confidence_interval,
        coefficient_of_variation=coefficient_variation,
        tau=library.tau,
        min_viable_score=library.min_viable_score,
        min_viable_score_validated=min_viable_score_validated,
        token_usage=sorted(
            token_usage_stats, key=lambda t: t.reduction_contribution, reverse=True
        ),
    )


def compute_all_metrics(
    libraries: List[ChordLibrary],
    test_corpora: Dict[str, str],
    chunk_size: Optional[int],
    min_chunk_size: Optional[int],
) -> ExperimentResults:
    """Compute metrics for all libraries on all test corpora.

    If chunk_size is provided, evaluates each corpus in chunks and returns
    aggregated statistics per corpus.

    Args:
        libraries: List of chord libraries to evaluate
        test_corpora: Dictionary mapping corpus names to corpus text
        chunk_size: Optional size of chunks in characters (None = evaluate full corpus)
        min_chunk_size: Minimum size for a chunk to be included

    Returns:
        ExperimentResults containing all computed metrics (one per library-corpus pair)
    """
    all_metrics = []

    # Evaluate each library on each corpus
    for library in libraries:
        for corpus_name, corpus_text in test_corpora.items():
            metrics = compute_metrics_for_library(
                library=library,
                corpus=corpus_text,
                corpus_name=corpus_name,
                chunk_size=chunk_size,
                min_chunk_size=min_chunk_size,
            )
            all_metrics.append(metrics)

    return ExperimentResults(metrics=all_metrics)
