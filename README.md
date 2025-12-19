# Input Reduction: Mixed Entry Chord Library Analysis Tool

Companion code for the paper **"Input Reduction: An Objective Metric for Evaluating Mixed Entry Chord Libraries"** by Leonard Rienks (University of Basel, 2025).

## Table of Contents

- [About](#about)
- [Reproducing Paper Results](#reproducing-paper-results)
- [Usage](#usage)
- [Pipeline Stages](#pipeline-stages)
- [Output Files](#output-files)
- [Utilities](#utilities)
- [Using This Tool for Your Own Libraries](#using-this-tool-for-your-own-libraries)
- [Key Findings from the Paper](#key-findings-from-the-paper)
- [Citation](#citation)
- [Contact](#contact)

## About

This repository contains the implementation and experimental pipeline used to evaluate Mixed Entry (ME) chord libraries as described in the paper. The tool computes **input reduction**—a deterministic metric quantifying the percentage decrease in required keypresses when a chord library is used optimally.

The paper introduces input reduction as the first objective framework for evaluating ME chord libraries, addressing the gap in standardized metrics for chord-based text input systems. This implementation enables reproducible measurement and comparison of different library design strategies.

### Paper Abstract

Mixed Entry gives users the option to gradually enhance their text input efficiency by combining traditional typing with chording. Although its adoption is growing, ME lacks objective metrics for evaluating different chord library designs. We introduce _input reduction_, a deterministic metric that quantifies the percentage decrease in required keypresses during optimal use of a library. We evaluate the CharaChorder Starter Library across four diverse text corpora, achieving 18.6-30% input reduction. Comparative analysis against algorithmically generated libraries reveals reductions of 31.7-54.5%, demonstrating substantial room for improvement over current practice.

### Key Capabilities

- **Input Reduction Computation**: Deterministic metric for chord library efficiency
- **Optimal Text Segmentation**: Dynamic programming algorithm using trie structures
- **Library Generation**: Greedy iterative construction with refinement (token sets S1, S2, S3)
- **Multi-Corpus Evaluation**: Evaluation on Brown Corpus, Art of War, scientific papers, and Reddit text
- **Statistical Analysis**: Mean reduction, confidence intervals, coefficient of variation
- **Visualization**: Publication-quality plots (violin distributions, token spectra, efficiency curves)

Pipeline configuration is managed through `input/config.yaml`

## Reproducing Paper Results

This tool was used to generate all experimental results, visualizations, and tables in the paper. The repository includes all necessary input corpora and configuration files.

### Prerequisites

- Python 3.7 or higher

### Setup

1. Navigate to the experiment directory:

```bash
cd experiment
```

2. Set up the Python virtual environment:

```bash
python -m venv ~/pythonvenvs/ME-library-analyzer
echo '#!/bin/bash' > activate_venv.sh
echo "source ~/pythonvenvs/ME-library-analyzer/bin/activate" >> activate_venv.sh
chmod +x activate_venv.sh
source activate_venv.sh
```

This creates and activates a virtual environment at
`~/pythonvenvs/ME-library-analyzer/`

3. Install Python dependencies:

```bash
pip install praw matplotlib pyyaml
```

### Quick Start: Reproduce Paper Results

Run the complete pipeline to reproduce all results from the paper:

```bash
python main.py
```

This executes all five stages and generates:

- `output/experiment_results.json` - Raw metrics (Tables 1 & 2 in paper)
- `output/experiment_report.html` - Interactive HTML report
- `output/visualizations/*.pdf` - All figures from the paper (Figs. 1-5)

## Usage

### Running the Full Pipeline

Execute the complete 5-stage pipeline:

```bash
python main.py
```

### Running Specific Stages

The pipeline consists of five stages:

1. **max_length**: Determine maximum viable token length
2. **token_sets**: Extract and classify tokens from training corpus
3. **libraries**: Build chord libraries using greedy algorithm
4. **evaluate**: Test libraries on multiple corpora
5. **report**: Generate visualizations and HTML report

Run specific stages:

```bash
python main.py --stages max_length token_sets
```

Skip stages:

```bash
python main.py --skip-stage max_length
```

Resume from a specific stage:

```bash
python main.py --resume-from evaluate
```

### Configuration

Edit `input/config.yaml` to customize:

- **Corpora paths**: Training and test corpus files
- **Token set parameters**: Frequency thresholds (tau), maximum lengths
- **Library sizes**: Target library sizes (e.g., N=300)
- **Evaluation settings**: Chunking for variance analysis
- **Output options**: Visualization formats, report preferences

## Pipeline Stages

The pipeline implements the methodology described in Section 4 of the paper and generates the libraries detailed in Appendix A.

### Stage 1: Maximum Token Length (`max_length`)

Determines the safe maximum token length (m_safe = 38) based on frequency analysis and viability scores on the Brown Corpus.

**Output**: `interim/max_length/max_token_length_report.json`

### Stage 2: Token Set Extraction (`token_sets`)

Extracts candidate tokens from the Brown Corpus using different type restrictions (see Fig. 5 in paper):

- **S1**: Complete words only (e.g., "the", "word")
- **S2**: Words with boundary characters as prefix/suffix (e.g., " the ", "ing ")
- **S3**: Arbitrary n-grams without restrictions (e.g., "the ", " th")
- **SC**: CharaChorder Starter Library (300 tokens)

**Output**: `interim/token_sets/S1.json`, `S2.json`, `S3.json`, `SC.json`

### Stage 3: Library Construction (`libraries`)

Builds chord libraries L₁, L₂, L₃ (N=300) using the greedy iterative algorithm with refinement described in Appendix A.1.

**Output**: `interim/chord_libraries/L_S1_N300.json`, `L_S2_N300.json`, `L_S3_N300.json`

### Stage 4: Evaluation (`evaluate`)

Computes input reduction R(L, C) on four test corpora (Section 4, Methodology):

- C₁: Reddit (r/AskReddit top threads with comments)
- C₂: Art of War (Sun Tzu)
- C₃: Scientific papers (4 papers)
- C₄: Brown Corpus (training corpus)

**Output**: `output/experiment_results.json` (data for Tables 1-2)

### Stage 5: Report Generation (`report`)

Generates all visualizations from the paper:

- Fig. 2: Distribution of relative input reduction (violin plots)
- Fig. 3: Coefficient of variation comparison
- Fig. 6: Token composition analysis
- Fig. 7-8: Token value spectra (semi-log and log-log)

**Output**: `output/experiment_report.html`, `output/visualizations/*.pdf`

## Output Files

### Experiment Results (`output/experiment_results.json`)

Raw data for all tables in the paper. Contains metrics for each library/corpus pair:

```json
{
  "L_S1_N300": {
    "training": {
      "relative_input_reduction": 0.350,
      "reduction_per_chord": 58.7,
      "std_dev": 0.008
    },
    "artofwar": { ... },
    "scientific": { ... },
    "reddit": { ... }
  }
}
```

Corresponds to:

- Table 1: Mean input reduction by library and corpus
- Table 2: Token utilization rates

### Visualizations (`output/visualizations/`)

PDF files corresponding to paper figures:

- `graph1_reduction_violin.pdf` - Fig. 2: Distribution of relative input reduction
- `graph2_cv_comparison.pdf` - Fig. 3: Coefficient of variation
- `graph3_token_usage.pdf` - Fig. 6: Token composition
- `graph4_token_value_spectrum_semilog.pdf` - Fig. 7: Token value spectrum (semi-log)
- `graph5_token_value_spectrum_loglog.pdf` - Fig. 8: Token value spectrum (log-log)

### Interactive Report (`output/experiment_report.html`)

Comprehensive HTML report with embedded visualizations, performance tables, and cross-library comparisons.

## Utilities

### Reddit Corpus Collector

Collect Reddit data for testing:

```bash
python reddit.py --subreddit python --limit 1000
```

### Classification Tester

Interactive tool for testing token classification rules:

```bash
python classification-tester.py
```

## Using This Tool for Your Own Libraries

Beyond reproducing the paper's results, this tool can evaluate any chord library:

1. Create a library JSON file in the CharaChorder format with your tokens
2. Add your library to `interim/chord_libraries/`
3. Configure evaluation in `input/config.yaml` to include your library and test corpora
4. Run evaluation:

```bash
python main.py --stages evaluate report
```

This enables evidence-based comparison of different library designs using the input reduction metric.

## Key Findings from the Paper

- **CharaChorder Starter Library (L_C)**: 18.6-30% input reduction across corpora
- **Generated libraries (L₁, L₂, L₃)**: 31.7-54.5% input reduction
- **Performance gap**: Algorithmic optimization achieves 1.7-2.6× improvement
- **Domain adaptation**: Generated libraries show superior stability (CV: 2.8-15.1% vs 10.3-26.4%)
- **Token utilization**: L_C underutilizes 23-27% of tokens on specialized corpora

See the paper (Section 5) for detailed analysis and discussion.

## Citation

If you use this tool or reference the input reduction metric in your research, please cite:

```bibtex
@article{rienks2025inputreduction,
  title={Input Reduction: An Objective Metric for Evaluating Mixed Entry Chord Libraries},
  author={Rienks, Leonard},
  journal={Seminar Scientific Writing 2025},
  year={2025},
  institution={University of Basel}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This code is released as companion material for the academic paper. See the paper's appendix for AI usage disclosure and declaration of independent authorship.

## Contact

**Leonard Rienks**
Department of Mathematics and Computer Science
University of Basel
l.rienks@stud.unibas.ch
