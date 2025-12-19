"""
Main pipeline orchestration for chord library analysis.

This module coordinates all pipeline stages with flexible CLI controls:
1. Corpus Analysis: Determine maximum token length
2. Token Set Building: Extract and classify candidate tokens
3. Library Construction: Build chord libraries iteratively
4. Evaluation: Test libraries on multiple corpora
5. Report Generation: Create visualizations and summary reports

ARCHITECTURE:
The pipeline uses a clear separation between stage execution and data loading:

- stage_X() functions: Pure computation that always performs the work
- load_X() functions: Load intermediate results from disk without computation
- run_pipeline(): Orchestrator that decides which to call based on config/args

STAGE DEPENDENCIES:
Stage 1 → produces: max_token_length
Stage 2 → requires: max_token_length → produces: token_sets
Stage 3 → requires: token_sets, max_token_length → produces: libraries
Stage 4 → requires: libraries → produces: results
Stage 5 → requires: results, libraries → produces: visualizations

SMART LOADING:
The orchestrator only loads data that's actually needed:
- If Stage X is skipped but Stage Y needs its output → load from resume
- If Stage X is skipped and no later stage needs its output → don't load at all

Example: Running only Stage 5 (report generation)
- Loads: results (needed by Stage 5)
- Skips loading: max_token_length, token_sets, libraries (not needed)
"""

import argparse
import json
import logging
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import yaml
from src.corpus_analysis import (
    build_external_token_sets,
    determine_max_token_length,
    extract_token_sets,
)
from src.library_builder import build_chord_library_iterative
from src.metrics import ExperimentResults, compute_all_metrics
from src.report_generator import generate_html_report
from src.shared_types import ChordLibrary, TokenSet
from src.text_segmentation import find_optimal_text_segmentation
from src.visualization import generate_all_plots

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class Config:
    """Configuration loaded from YAML file with attribute access."""

    def __init__(self, config_dict: Dict[str, Any]):
        self.raw = config_dict
        self.pipeline = config_dict["pipeline"]
        self.resume = config_dict["resume"]
        self.experiment = config_dict["experiment"]
        self.input = config_dict["input"]
        self.output = config_dict["output"]
        self.determine_max_length = config_dict["determine_max_length"]
        self.extracted_token_sets = config_dict["extracted_token_sets"]
        self.external_token_sets = config_dict["external_token_sets"]
        self.library_building = config_dict["library_building"]
        self.evaluation = config_dict["evaluation"]
        self.reporting = config_dict["reporting"]
        self.advanced = config_dict["advanced"]

    @classmethod
    def load_from_file(cls, config_path: Path) -> "Config":
        """Load configuration from YAML file.

        Args:
            config_path: Path to configuration file

        Returns:
            Config object

        Raises:
            FileNotFoundError: If config file doesn't exist
        """
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(
        description="Chord Library Efficiency Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python main.py

  # Run with custom config
  python main.py --config my_config.yaml

  # Run only specific stages
  python main.py --stages build_token_sets build_libraries

  # Resume from intermediate results
  python main.py --resume-from libraries

  # Override log level
  python main.py --log-level DEBUG
        """,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("input/config.yaml"),
        help="Path to configuration YAML file (default: config.yaml)",
    )

    parser.add_argument(
        "--stages",
        nargs="+",
        choices=[
            "determine_max_length",
            "build_token_sets",
            "build_libraries",
            "evaluate_libraries",
            "generate_report",
        ],
        help="Run only specified stages (overrides config)",
    )

    parser.add_argument(
        "--skip-stage",
        action="append",
        dest="skip_stages",
        choices=[
            "determine_max_length",
            "build_token_sets",
            "build_libraries",
            "evaluate_libraries",
            "generate_report",
        ],
        help="Skip specific stage(s) (can be used multiple times)",
    )

    parser.add_argument(
        "--resume-from",
        choices=["token_sets", "libraries", "evaluation"],
        help="Resume from intermediate results",
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging level from config",
    )

    return parser.parse_args()


def setup_logging(config: Config, args: argparse.Namespace) -> None:
    """Configure logging based on config and arguments.

    Args:
        config: Configuration object
        args: Command line arguments
    """
    log_level = args.log_level or config.pipeline["log_level"]
    numeric_level = getattr(logging, log_level.upper())
    logging.getLogger().setLevel(numeric_level)
    logger.info(f"Logging level: {log_level}")


def ensure_directories(config: Config) -> None:
    """Create all output directories.

    Args:
        config: Configuration object
    """
    for subdir_path in config.output["subdirs"].values():
        Path(subdir_path).mkdir(parents=True, exist_ok=True)


def should_run_stage(stage_name: str, config: Config, args: argparse.Namespace) -> bool:
    """Determine if a stage should execute based on config and CLI args.

    Args:
        stage_name: Name of the pipeline stage
        config: Configuration object
        args: Command line arguments

    Returns:
        True if stage should run, False otherwise
    """
    # CLI skip overrides everything
    if args.skip_stages and stage_name in args.skip_stages:
        logger.info(f"⏭️  Skipping '{stage_name}' (--skip-stage)")
        return False

    # CLI stages selection overrides config
    if args.stages:
        should_run = stage_name in args.stages
        if should_run:
            logger.info(f"▶️  Running '{stage_name}' (--stages)")
        return should_run

    # Default to config
    return config.pipeline["stages"].get(stage_name, False)


def determine_stages_to_run(config: Config, args: argparse.Namespace) -> Set[str]:
    """Determine which stages will actually run.

    Args:
        config: Configuration object
        args: Command line arguments

    Returns:
        Set of stage names that will run
    """
    all_stages = [
        "determine_max_length",
        "build_token_sets",
        "build_libraries",
        "evaluate_libraries",
        "generate_report",
    ]
    return {stage for stage in all_stages if should_run_stage(stage, config, args)}


def load_corpus(path: str, description: str = "corpus") -> str:
    """Load corpus text from file.

    Args:
        path: Path to corpus file
        description: Description for logging

    Returns:
        Corpus text content

    Raises:
        FileNotFoundError: If corpus file doesn't exist
    """
    corpus_path = Path(path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"{description} not found: {corpus_path}")

    logger.info(f"📖 Loading {description}: {corpus_path}")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()
    logger.info(f"   {len(text):,} characters")
    return text


# =============================================================================
# STAGE 1: Determine Max Token Length
# =============================================================================


def stage_determine_max_length(config: Config) -> int:
    """Stage 1: Determine maximum token length using conservative lower bound strategy.

    Computes:
    - m_τ: Largest length where any token appears ≥ τ times
    - safe_max_length: Conservative lower bound where longer tokens
      have max_score_bound < min_viable_score

    Args:
        config: Configuration object

    Returns:
        safe_max_length for use in library construction
    """
    logger.info("=" * 80)
    logger.info("STAGE 1: Determine Maximum Token Length")
    logger.info("=" * 80)

    logger.info("⚙️  Computing max token length from corpus...")
    corpus = load_corpus(config.input["training_corpus"], "training corpus")

    m_tau, safe_max_length = determine_max_token_length(
        corpus=corpus,
        tau=config.determine_max_length["tau"],
        min_viable_score=config.experiment["min_viable_score"],
        max_tries=config.determine_max_length["max_tries"],
        verbose=config.determine_max_length["verbose"],
    )

    # Save report
    output_path = (
        Path(config.output["subdirs"]["max_length"]) / "max_token_length_report.json"
    )
    report = {
        "m_tau": m_tau,
        "safe_max_length": safe_max_length,
        "tau": config.determine_max_length["tau"],
        "min_viable_score": config.experiment["min_viable_score"],
        "corpus_length": len(corpus),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"✓ m_τ (largest with freq ≥ τ): {m_tau}")
    logger.info(f"✓ Safe max length: {safe_max_length}")
    logger.info(f"💾 Saved report: {output_path}")
    return safe_max_length


def load_max_token_length(config: Config) -> int:
    """Load safe_max_length from Stage 1 report file.

    Args:
        config: Configuration object

    Returns:
        Safe maximum token length

    Raises:
        ValueError: If report file is not available
    """
    resume_path = config.resume.get("max_token_length_report")
    if not resume_path or not Path(resume_path).exists():
        raise ValueError(
            "max_token_length unavailable: enable Stage 1 (determine_max_length) "
            "or set resume.max_token_length_report"
        )

    with open(resume_path, "r", encoding="utf-8") as f:
        report = json.load(f)
        safe_max_length = report["safe_max_length"]

    logger.info(
        f"⏭️  Skipped Stage 1 (safe_max_length={safe_max_length} from {resume_path})"
    )
    return safe_max_length


# =============================================================================
# STAGE 2: Build Token Sets
# =============================================================================


def stage_build_token_sets(config: Config, safe_max_length: int) -> Dict[str, TokenSet]:
    """Stage 2: Build token sets from training corpus by computing.

    Args:
        config: Configuration object
        safe_max_length: Maximum token length to extract

    Returns:
        Dictionary mapping token set names to TokenSet objects
    """
    logger.info("=" * 80)
    logger.info("STAGE 2: Build Token Sets")
    logger.info("=" * 80)

    token_sets_dir = Path(config.output["subdirs"]["token_sets"])

    # Build token sets
    logger.info("⚙️  Building token sets from corpus...")
    corpus = load_corpus(config.input["training_corpus"], "training corpus")

    token_sets = {}

    # Build extracted token sets
    extracted_names = [
        name
        for name in config.experiment["token_sets"]
        if name in config.extracted_token_sets
    ]

    if extracted_names:
        logger.info(f"   Extracting {len(extracted_names)} token sets...")
        restrictions_list = [
            config.extracted_token_sets[name]["allowed_types"]
            for name in extracted_names
        ]
        descriptions = [
            config.extracted_token_sets[name]["description"] for name in extracted_names
        ]

        # Get tau and min_viable_score from config
        tau = config.determine_max_length["tau"]
        min_viable_score = config.experiment["min_viable_score"]

        token_sets_list = extract_token_sets(
            corpus=corpus,
            restrictions_list=restrictions_list,
            max_length=safe_max_length,
            token_set_names=extracted_names,
            extraction_corpus_name=config.input["training_corpus"],
            restriction_descriptions=descriptions,
            tau=tau,
            min_viable_score=min_viable_score,
        )

        for token_set in token_sets_list:
            # Save token set to file (already filtered by min_viable_score and sorted)
            output_path = token_sets_dir / f"{token_set.name}.json"
            token_set.save_to_file(output_path)
            logger.info(
                f"   ✓ {token_set.name}: {len(token_set.tokens):,} tokens → {output_path.name}"
            )
            token_sets[token_set.name] = token_set

    # Build external token sets (SC)
    external_names = [
        name
        for name in config.experiment["token_sets"]
        if name in config.external_token_sets
    ]

    if external_names:
        logger.info(f"   Loading {len(external_names)} external token sets...")
        file_paths = [
            config.external_token_sets[name]["path"] for name in external_names
        ]
        descriptions = [
            config.external_token_sets[name]["description"] for name in external_names
        ]

        external_sets = build_external_token_sets(
            corpus=corpus,
            file_paths=file_paths,
            set_names=external_names,
            descriptions=descriptions,
        )

        for token_set in external_sets:
            # Save token set to file
            output_path = token_sets_dir / f"{token_set.name}.json"
            token_set.save_to_file(output_path)
            logger.info(
                f"   ✓ {token_set.name}: {len(token_set.tokens):,} tokens → {output_path.name}"
            )

            token_sets[token_set.name] = token_set

    logger.info(f"✓ Built {len(token_sets)} token sets")
    return token_sets


def load_token_sets(config: Config) -> Dict[str, TokenSet]:
    """Load token sets from resume directory.

    Args:
        config: Configuration object

    Returns:
        Dictionary mapping token set names to TokenSet objects

    Raises:
        ValueError: If token sets cannot be loaded
    """
    resume_dir = config.resume.get("token_sets_dir")
    if not resume_dir or not Path(resume_dir).exists():
        raise ValueError(
            "Token sets unavailable: enable stage or set resume.token_sets_dir"
        )

    logger.info(f"⏭️  Skipped Stage 2 (loading from {resume_dir})")

    token_sets = {}
    configured_min_viable_score = config.experiment["min_viable_score"]

    for name in config.experiment["token_sets"]:
        path = Path(resume_dir) / f"{name}.json"
        if not path.exists():
            raise ValueError(f"Token set '{name}' not found in {resume_dir}")

        if configured_min_viable_score is not None:
            token_sets[name] = TokenSet.stream_load_from_file(
                path, configured_min_viable_score
            )
            logger.info(
                f"   ✓ {name}: {len(token_sets[name].tokens):,} tokens "
                f"(streamed with min_viable_score={configured_min_viable_score})"
            )
        else:
            token_sets[name] = TokenSet.load_from_file(path)
            logger.info(f"   ✓ {name}: {len(token_sets[name].tokens):,} tokens")

    logger.info(f"✓ Loaded {len(token_sets)} token sets")
    return token_sets


# =============================================================================
# STAGE 3: Build Libraries
# =============================================================================


def stage_build_libraries(
    config: Config,
    token_sets: Dict[str, TokenSet],
    safe_max_length: int,
) -> List[ChordLibrary]:
    """Stage 3: Build chord libraries iteratively with post-hoc validation.

    Constructs libraries using safe_max_length as a conservative lower bound,
    then validates that all selected tokens have reduction_score >= min_viable_score.
    This confirms no tokens beyond safe_max_length could have been selected.

    Args:
        config: Configuration object
        token_sets: Dictionary of token sets (already filtered by
            max_score_bound > min_viable_score)
        safe_max_length: Conservative lower bound on maximum token length

    Returns:
        List of constructed chord libraries
    """
    logger.info("=" * 80)
    logger.info("STAGE 3: Build Chord Libraries")
    logger.info("=" * 80)

    libraries_dir = Path(config.output["subdirs"]["libraries"])

    # Build libraries
    logger.info("⚙️  Building libraries from token sets...")
    corpus = load_corpus(config.input["training_corpus"], "training corpus")
    libraries = []

    for name in config.experiment["token_sets"]:
        if name not in token_sets:
            logger.warning(f"⚠️  Token set '{name}' not found, skipping")
            continue

        token_set = token_sets[name]

        # Sort sizes to enable incremental building
        sorted_sizes = sorted(config.experiment["library_sizes"])
        previous_library = None

        for size in sorted_sizes:
            logger.info(f"\n▶️  Building L_{name}_N{size}")
            logger.info("-" * 80)

            # Calculate top_excluded_count based on configuration
            top_excluded_percentage = config.library_building["top_excluded_percentage"]
            top_excluded_count = max(1, int(size * top_excluded_percentage / 100))

            # Check if we can use incremental building
            initial_library = None
            if (
                config.library_building.get("incremental_building")
                and previous_library is not None
                and previous_library.target_size < size
            ):
                initial_library = previous_library
                logger.info(
                    f"🔄 Using incremental building from N={previous_library.target_size}"
                )

            # Build library with refinement
            library = build_chord_library_iterative(
                train_corpus=corpus,
                token_set=token_set,
                target_size=size,
                safe_max_length=safe_max_length,
                num_tokens_to_test=config.library_building["refinement"][
                    "num_tokens_to_test"
                ],
                max_refinement_swaps=config.library_building["refinement"]["max_swaps"],
                top_excluded_count=top_excluded_count,
                initial_library=initial_library,
                verbose=config.library_building["verbose"],
            )

            # Update metadata
            library.training_corpus = config.input["training_corpus"]

            # POST-HOC VALIDATION of conservative lower bound strategy:
            # If all selected tokens have reduction_score >= min_viable_score,
            # then tokens of length > safe_max_length (which have
            # max_score_bound < min_viable_score) could not have been selected.
            # This validates that using safe_max_length didn't constrain selection.
            min_viable_score = config.experiment["min_viable_score"]
            if library.tokens:
                worst_token = min(library.tokens, key=lambda t: t.reduction_score)
                if worst_token.reduction_score < min_viable_score:
                    logger.warning(
                        f"⚠️  Worst token '{worst_token.token_info.string}' has "
                        f"reduction_score={worst_token.reduction_score:.1f} < "
                        f"min_viable_score={min_viable_score}. "
                        f"This invalidates the safe_max_length bound - "
                        f"tokens > safe_max_length might have been selectable."
                    )

            # Save
            output_path = libraries_dir / f"L_{name}_N{size}.json"
            library.save_to_file(output_path)
            logger.info(f"💾 Saved: {output_path.name}")

            libraries.append(library)
            previous_library = library  # Store for next size

    logger.info(f"\n✓ Built {len(libraries)} libraries")
    return libraries


def load_libraries(config: Config) -> List[ChordLibrary]:
    """Load libraries from resume directory.

    Skips missing library files with a warning rather than failing.
    This allows evaluation to continue with available libraries
    (e.g., when SC_500 and SC_1000 are missing).

    Args:
        config: Configuration object

    Returns:
        List of chord libraries (may be incomplete if some files are missing)

    Raises:
        ValueError: If resume directory doesn't exist or no libraries found
    """
    resume_dir = config.resume.get("libraries_dir")
    if not resume_dir or not Path(resume_dir).exists():
        raise ValueError(
            "Libraries unavailable: enable stage or set resume.libraries_dir"
        )

    logger.info(f"⏭️  Skipped Stage 3 (loading from {resume_dir})")

    libraries = []
    missing_libraries = []

    for name in config.experiment["token_sets"]:
        for size in config.experiment["library_sizes"]:
            lib_path = Path(resume_dir) / f"L_{name}_N{size}.json"
            if not lib_path.exists():
                missing_libraries.append(f"L_{name}_N{size}")
                logger.warning(f"   ⚠️  L_{name}_N{size} not found - skipping")
                continue

            libraries.append(ChordLibrary.load_from_file(lib_path))
            logger.info(f"   ✓ L_{name}_N{size}")

    if not libraries:
        raise ValueError(
            f"No libraries found in {resume_dir}. "
            f"Expected files like L_{{token_set}}_N{{size}}.json"
        )

    if missing_libraries:
        logger.warning(
            f"⚠️  {len(missing_libraries)} libraries missing: {', '.join(missing_libraries[:5])}"
            + (
                f" and {len(missing_libraries) - 5} more"
                if len(missing_libraries) > 5
                else ""
            )
        )

    logger.info(f"✓ Loaded {len(libraries)} libraries")
    return libraries


# =============================================================================
# STAGE 4: Evaluate Libraries
# =============================================================================


def stage_evaluate_libraries(
    config: Config,
    libraries: List[ChordLibrary],
) -> ExperimentResults:
    """Stage 4: Evaluate libraries on test corpora.

    If chunking is enabled in config, evaluates on sequential non-overlapping
    chunks and returns aggregated statistics. Otherwise evaluates on full corpora.

    Args:
        config: Configuration object
        libraries: List of chord libraries to evaluate

    Returns:
        Experiment results with aggregated metrics per library-corpus pair
    """
    logger.info("=" * 80)
    logger.info("STAGE 4: Evaluate Libraries")
    logger.info("=" * 80)

    # Load test corpora
    logger.info("⚙️  Loading test corpora...")
    test_corpora = {}
    for corpus_config in config.input["test_corpora"]:
        name = corpus_config["name"]
        path = corpus_config["path"]
        corpus_text = load_corpus(path, f"test corpus '{name}'")
        test_corpora[name] = corpus_text
        logger.info(f"   📄 {name}: {len(corpus_text):,} characters")

    # Get chunking parameters from config
    chunk_size = None
    min_chunk_size = None

    if config.evaluation["chunking"]["enabled"]:
        chunk_size = config.evaluation["chunking"]["chunk_size"]
        min_chunk_size = config.evaluation["chunking"]["min_chunk_size"]

        logger.info(f"\n📊 Chunking enabled:")
        logger.info(f"   Chunk size: {chunk_size:,} characters")
        logger.info(f"   Min chunk size: {min_chunk_size:,} characters")

        # Preview expected chunk counts
        for name, corpus_text in test_corpora.items():
            if len(corpus_text) >= min_chunk_size:
                expected_chunks = len(corpus_text) // chunk_size
                if len(corpus_text) % chunk_size >= min_chunk_size:
                    expected_chunks += 1
                logger.info(f"   {name}: ~{expected_chunks} chunks expected")

    # Compute metrics (with or without chunking)
    logger.info(
        f"\n▶️  Evaluating {len(libraries)} libraries on {len(test_corpora)} corpora"
    )
    logger.info(f"   Total evaluations: {len(libraries) * len(test_corpora)}")

    results = compute_all_metrics(
        libraries=libraries,
        test_corpora=test_corpora,
        chunk_size=chunk_size,
        min_chunk_size=min_chunk_size,
    )

    logger.info(f"✓ Completed {len(results.metrics)} evaluations")

    # Log summary statistics
    logger.info("\n📈 Evaluation summary:")
    for metric in results.metrics:
        if metric.num_chunks > 1:
            logger.info(
                f"   {metric.library_name} on {metric.corpus_name}: "
                f"R = {metric.relative_input_reduction:.1%} ± {metric.std_dev_reduction:.1%} "
                f"({metric.num_chunks} chunks)"
            )
        else:
            logger.info(
                f"   {metric.library_name} on {metric.corpus_name}: "
                f"R = {metric.relative_input_reduction:.1%} "
                f"(full corpus)"
            )

    # Save results
    output_path = Path(config.output["results_dir"]) / "experiment_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results.to_dict(), f, indent=2)
    logger.info(f"\n💾 Saved results: {output_path}")

    # Save segmentations if requested
    if config.evaluation["save_segmentations"]:
        save_segmentations(config, libraries, test_corpora)

    return results


def load_evaluation_results(config: Config) -> ExperimentResults:
    """Load evaluation results from resume file.

    Args:
        config: Configuration object

    Returns:
        Experiment results

    Raises:
        ValueError: If evaluation results cannot be loaded
    """
    resume_path = config.resume.get("evaluation_results")
    if not resume_path or not Path(resume_path).exists():
        raise ValueError(
            "Evaluation results unavailable: enable stage or set resume.evaluation_results"
        )

    logger.info(f"⏭️  Skipped Stage 4 (loading from {resume_path})")

    with open(resume_path, "r", encoding="utf-8") as f:
        results = ExperimentResults.from_dict(json.load(f))

    logger.info(f"✓ Loaded {len(results.metrics)} evaluation results")
    return results


def save_segmentations(
    config: Config,
    libraries: List[ChordLibrary],
    test_corpora: Dict[str, str],
) -> None:
    """Save optimal segmentations for inspection.

    Args:
        config: Configuration object
        libraries: List of chord libraries
        test_corpora: Dictionary of test corpus texts
    """
    logger.info("\n⚙️  Saving segmentations...")
    segmentations_dir = Path(config.output["subdirs"]["segmentations"])
    count = 0

    for library in libraries:
        for corpus_name, corpus_text in test_corpora.items():
            segmentation = find_optimal_text_segmentation(corpus_text, library.tokens)
            segmentation.library_name = (
                f"L_{library.token_set_name}_N{library.target_size}"
            )
            segmentation.corpus_name = corpus_name

            filename = f"{segmentation.library_name}_{corpus_name}.json"
            output_path = segmentations_dir / filename
            segmentation.save_to_file(output_path)
            count += 1

    logger.info(f"   ✓ Saved {count} segmentations")


# =============================================================================
# STAGE 5: Generate Report
# =============================================================================


def stage_generate_report(
    config: Config,
    results: ExperimentResults,
    libraries: List[ChordLibrary],
) -> None:
    """Stage 5: Generate visualizations and summary report.

    Args:
        config: Configuration object
        results: Experiment results
        libraries: List of chord libraries (required for graphs 6 and 7)
    """
    logger.info("=" * 80)
    logger.info("STAGE 5: Generate Report")
    logger.info("=" * 80)

    if config.reporting.get("verbose", True):
        print_summary_statistics(results)

    # Generate plots
    plots_config = config.reporting["plots"]
    file_types = plots_config["file_types"]
    dpi = plots_config["dpi"]
    output_dir = config.output["subdirs"]["visualizations"]
    overlap_sizes = config.reporting["overlap_sizes"]
    safe_max_length = load_max_token_length(config)

    # Generate plots for each file type
    all_plot_paths = {}
    for file_type in file_types:
        logger.info(f"   Generating plots as {file_type.upper()}...")
        plot_paths = generate_all_plots(
            results=results,
            output_dir=output_dir,
            file_type=file_type,
            dpi=dpi,
            libraries=libraries,
            target_size=config.reporting["target_size"],
        )
        # Store paths for each format
        for plot_name, plot_path in plot_paths.items():
            if plot_name not in all_plot_paths:
                all_plot_paths[plot_name] = {}
            all_plot_paths[plot_name][file_type] = plot_path

    # Generate HTML report using SVG versions (always use SVG for HTML)
    html_config = config.reporting["html_report"]
    if html_config:
        html_path = Path(config.output["results_dir"]) / "experiment_report.html"

        # Extract SVG paths for HTML (generate if not already created)
        html_plot_paths = {}
        if "svg" in file_types:
            # Use existing SVG paths
            for plot_name, paths_dict in all_plot_paths.items():
                html_plot_paths[plot_name] = paths_dict["svg"]
        else:
            # Generate SVG versions specifically for HTML
            logger.info("   Generating SVG plots for HTML report...")
            html_plot_paths = generate_all_plots(
                results=results,
                output_dir=output_dir,
                file_type="svg",
                dpi=dpi,
                libraries=libraries,
                overlap_sizes=overlap_sizes,
                max_token_length=safe_max_length,
            )

        generate_html_report(
            results=results,
            plot_paths=html_plot_paths,
            output_path=str(html_path),
            title=html_config.get("title", "Chord Library Efficiency Analysis"),
            open_automatically=html_config.get("open_automatically", False),
        )


def print_summary_statistics(results: ExperimentResults) -> None:
    """Print summary statistics to console.

    Args:
        results: Experiment results
    """
    logger.info("\n")
    logger.info("=" * 80)
    logger.info("SUMMARY STATISTICS")
    logger.info("=" * 80)

    # Group by token set
    by_token_set = defaultdict(list)
    for metric in results.metrics:
        by_token_set[metric.token_set_name].append(metric)

    for token_set_name in sorted(by_token_set.keys()):
        logger.info(f"\nToken Set: {token_set_name}")
        logger.info("-" * 80)

        # Group by library size
        by_size = defaultdict(list)
        for metric in by_token_set[token_set_name]:
            by_size[metric.library_size].append(metric)

        for size in sorted(by_size.keys()):
            size_metrics = by_size[size]

            # Calculate averages across corpora
            avg_R = sum(m.relative_input_reduction for m in size_metrics) / len(
                size_metrics
            )
            avg_R_bar = sum(m.avg_reduction_per_chord for m in size_metrics) / len(
                size_metrics
            )

            logger.info(
                f"   N={size:4d}: R={avg_R:6.4f}  R̄={avg_R_bar:8.6f}  "
                f"({len(size_metrics)} corpora)"
            )


# =============================================================================
# Pipeline Orchestration
# =============================================================================


def run_pipeline(config: Config, args: argparse.Namespace) -> None:
    """Run the complete analysis pipeline.

    Args:
        config: Configuration object
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("CHORD LIBRARY ANALYSIS PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Config: {args.config}")
    logger.info(f"Continue on error: {config.pipeline.get('continue_on_error', False)}")

    # Set random seed for reproducibility
    random_seed = config.advanced.get("random_seed")
    if random_seed is not None:
        random.seed(random_seed)
        logger.info(f"Random seed: {random_seed}")

    ensure_directories(config)

    # Determine which stages will run
    stages_to_run = determine_stages_to_run(config, args)
    logger.info(f"Stages to run: {sorted(stages_to_run)}\n")

    try:
        # Stage 1: Determine max length
        safe_max_length = None
        if "determine_max_length" in stages_to_run:
            safe_max_length = stage_determine_max_length(config)
        elif "build_token_sets" in stages_to_run or "build_libraries" in stages_to_run:
            safe_max_length = load_max_token_length(config)

        # Stage 2: Build token sets
        token_sets = {}
        if "build_token_sets" in stages_to_run:
            token_sets = stage_build_token_sets(config, safe_max_length)
        elif "build_libraries" in stages_to_run:
            token_sets = load_token_sets(config)

        # Stage 3: Build libraries
        libraries = []
        if "build_libraries" in stages_to_run:
            libraries = stage_build_libraries(config, token_sets, safe_max_length)
        elif (
            "evaluate_libraries" in stages_to_run or "generate_report" in stages_to_run
        ):
            libraries = load_libraries(config)

        # Stage 4: Evaluate libraries
        results = None
        if "evaluate_libraries" in stages_to_run:
            results = stage_evaluate_libraries(config, libraries)
        elif "generate_report" in stages_to_run:
            results = load_evaluation_results(config)

        # Stage 5: Generate report
        if "generate_report" in stages_to_run:
            stage_generate_report(config, results, libraries)

        logger.info("\n")
        logger.info("=" * 80)
        logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)

    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}", exc_info=True)
        if not config.pipeline["continue_on_error"]:
            sys.exit(1)
        else:
            logger.warning("⚠️  Continuing despite error (continue_on_error=True)")


def main() -> None:
    """Main entry point for the pipeline."""
    args = parse_arguments()

    try:
        config = Config.load_from_file(args.config)
    except FileNotFoundError as e:
        logger.error(f"❌ {e}")
        sys.exit(1)

    setup_logging(config, args)

    # Handle --resume-from shortcuts
    if args.resume_from == "token_sets":
        config.resume["token_sets_dir"] = config.output["subdirs"]["token_sets"]
        logger.info(f"📂 Resuming from token sets: {config.resume['token_sets_dir']}")
    elif args.resume_from == "libraries":
        config.resume["libraries_dir"] = config.output["subdirs"]["libraries"]
        logger.info(f"📂 Resuming from libraries: {config.resume['libraries_dir']}")
    elif args.resume_from == "evaluation":
        config.resume["evaluation_results"] = str(
            Path(config.output["results_dir"]) / "experiment_results.json"
        )
        logger.info(
            f"📂 Resuming from evaluation: {config.resume['evaluation_results']}"
        )

    run_pipeline(config, args)


if __name__ == "__main__":
    main()
