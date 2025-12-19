"""
Interactive Token Classification Tester

This script allows you to interactively test token classification by entering
any text. It will classify the input and all its subsequences, showing you
what token set (S1, S2, S3) each would belong to.

Loads the word set from your actual training corpus for realistic classification.
"""

import argparse
import sys
from pathlib import Path
from typing import List

from src.corpus_analysis import TokenType, classify_token_type, extract_word_set


def get_all_subsequences(text: str, max_length: int = None) -> List[str]:
    """Get all contiguous subsequences of the text.

    Args:
        text: Input text
        max_length: Maximum subsequence length (None = no limit)

    Returns:
        List of all subsequences, sorted by length then position
    """
    subsequences = []
    text_len = len(text)

    if max_length is None:
        max_length = text_len

    for length in range(1, min(max_length + 1, text_len + 1)):
        for start in range(text_len - length + 1):
            subseq = text[start : start + length]
            subsequences.append((subseq, start, start + length))

    return subsequences


def classify_and_display(
    text: str, word_set: frozenset, max_length: int = None
) -> None:
    """Classify the input text and all its subsequences.

    Args:
        text: Input text to classify
        word_set: Frozen set of valid words
        max_length: Maximum subsequence length to show (None = show all)
    """
    print("\n" + "=" * 80)
    print(f"INPUT: '{text}'")
    print("=" * 80)

    # Classify the full input
    full_type = classify_token_type(text, word_set)
    print(f"\nFull text classification: {full_type.name}")

    # Token set membership
    s1_allowed = {TokenType.FULL_WORD}
    s2_allowed = {
        TokenType.FULL_WORD,
        TokenType.WORD_FOLLOWED_OR_PRECEDED_BY_BOUNDARY_CHARACTERS,
    }
    s3_allowed = {
        TokenType.FULL_WORD,
        TokenType.WORD_FOLLOWED_OR_PRECEDED_BY_BOUNDARY_CHARACTERS,
        TokenType.OTHER,
    }

    in_s1 = full_type in s1_allowed
    in_s2 = full_type in s2_allowed
    in_s3 = full_type in s3_allowed

    print(f"Token Set Membership: S1={in_s1}, S2={in_s2}, S3={in_s3}")

    # Get all subsequences
    subsequences = get_all_subsequences(text, max_length)

    if len(subsequences) > 1:
        print(f"\n{len(subsequences)} subsequences:")
        print("-" * 80)
        print(
            f"{'Position':12} {'Length':8} {'Subsequence':30} {'Type':15} {'S1':5} {'S2':5} {'S3':5}"
        )
        print("-" * 80)

        for subseq, start, end in subsequences:
            subseq_type = classify_token_type(subseq, word_set)
            s1 = "✓" if subseq_type in s1_allowed else "✗"
            s2 = "✓" if subseq_type in s2_allowed else "✗"
            s3 = "✓" if subseq_type in s3_allowed else "✗"

            # Format subsequence for display (show spaces and special chars)
            display_subseq = (
                subseq.replace(" ", "·").replace("\n", "↵").replace("\t", "→")
            )
            if len(display_subseq) > 28:
                display_subseq = display_subseq[:25] + "..."

            type_abbrev = {
                TokenType.SINGLE_CHARACTER: "SINGLE",
                TokenType.FULL_WORD: "WORD",
                TokenType.WORD_FOLLOWED_OR_PRECEDED_BY_BOUNDARY_CHARACTERS: "WORD+BOUND",
                TokenType.OTHER: "OTHER",
            }[subseq_type]

            print(
                f"[{start:3d}:{end:3d}]    {len(subseq):4d}     '{display_subseq:28s}' {type_abbrev:15s} {s1:5s} {s2:5s} {s3:5s}"
            )

    print()


def show_help():
    """Display help information."""
    print("\n" + "=" * 80)
    print("INTERACTIVE TOKEN CLASSIFICATION TESTER")
    print("=" * 80)
    print(
        """
This tool classifies text tokens according to the paper's S1/S2/S3 definitions:

TOKEN TYPES:
  • SINGLE_CHARACTER: Single character tokens (baseline S0)
  • FULL_WORD: Complete words without boundaries (S1)
  • WORD+BOUND: Words with boundary characters at edges only (S2)
  • OTHER: Arbitrary n-grams (S3)

TOKEN SETS:
  • S1: Only FULL_WORD
  • S2: FULL_WORD + WORD+BOUND
  • S3: FULL_WORD + WORD+BOUND + OTHER (everything except SINGLE_CHARACTER)

COMMANDS:
  • Enter any text to classify it and all its subsequences
  • 'corpus:<text>' - Add text to the word corpus
  • 'show corpus' - Display current word corpus (first 100 words)
  • 'corpus stats' - Show corpus statistics
  • 'reset corpus' - Reset to training corpus
  • 'max:<n>' - Set maximum subsequence length to show (e.g., 'max:10')
  • 'max:all' - Show all subsequences
  • 'help' - Show this help
  • 'quit' or 'exit' - Exit the program

TIPS:
  • Use · to represent spaces in output
  • Longer texts will generate many subsequences
  • Use 'max:<n>' to limit output for long texts
  
EXAMPLES:
  > the word
  > the 
  >  the
  > (hello)
  > corpus:python java rust
  > the
    """
    )


def load_training_corpus(corpus_path: Path) -> str:
    """Load the training corpus from file.

    Args:
        corpus_path: Path to the training corpus file

    Returns:
        Corpus text
    """
    if not corpus_path.exists():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")

    print(f"Loading training corpus from {corpus_path}...")
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    print(f"Loaded {len(corpus):,} characters")
    return corpus


def main():
    """Main interactive loop."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Interactive Token Classification Tester",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("input/brown_corpus.txt"),
        help="Path to training corpus file (default: input/corpora/brown_corpus.txt)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum subsequence length to display (default: show all)",
    )

    args = parser.parse_args()

    # Load training corpus
    try:
        corpus = load_training_corpus(args.corpus)
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nUsage: python interactive_token_tester.py --corpus <path_to_corpus>")
        print(
            "\nAlternatively, you can use a default corpus by creating one at input/corpora/brown_corpus.txt"
        )
        sys.exit(1)

    # Extract word set from corpus
    print("Extracting word set from corpus...")
    word_set = extract_word_set(corpus)
    frozen_word_set = frozenset(word_set)
    original_corpus = corpus
    original_word_set = word_set
    max_length = args.max_length

    print("\n" + "=" * 80)
    print("INTERACTIVE TOKEN CLASSIFICATION TESTER")
    print("=" * 80)
    print(f"\nTraining corpus: {args.corpus}")
    print(f"Corpus size: {len(corpus):,} characters")
    print(f"Word set size: {len(word_set):,} unique words")
    if max_length:
        print(f"Max subsequence length: {max_length}")
    else:
        print("Max subsequence length: unlimited")
    print("\nType 'help' for usage instructions, 'quit' to exit.")

    while True:
        try:
            user_input = input("\n> ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.lower() in ["quit", "exit", "q"]:
                print("\nGoodbye!")
                break

            elif user_input.lower() == "help":
                show_help()

            elif user_input.lower() == "show corpus":
                print(f"\nCurrent word corpus ({len(word_set):,} words):")
                print("-" * 80)
                words_list = sorted(word_set)
                # Show first 100 words
                display_count = min(100, len(words_list))
                for i in range(0, display_count, 10):
                    print(" ".join(words_list[i : i + 10]))
                if len(words_list) > 100:
                    print(f"\n... and {len(words_list) - 100:,} more words")
                    print("(Use 'corpus stats' to see full statistics)")

            elif user_input.lower() == "corpus stats":
                print(f"\nCorpus Statistics:")
                print("-" * 80)
                print(f"Total characters: {len(corpus):,}")
                print(f"Total words: {len(word_set):,}")
                print(
                    f"Average word length: {sum(len(w) for w in word_set) / len(word_set):.2f}"
                )
                print(
                    f"Shortest word: '{min(word_set, key=len)}' ({len(min(word_set, key=len))} chars)"
                )
                print(
                    f"Longest word: '{max(word_set, key=len)}' ({len(max(word_set, key=len))} chars)"
                )

            elif user_input.lower() == "reset corpus":
                corpus = original_corpus
                word_set = original_word_set
                frozen_word_set = frozenset(word_set)
                classify_token_type.cache_clear()  # Clear cache
                print(f"\nCorpus reset to training corpus ({len(word_set):,} words).")

            elif user_input.lower().startswith("corpus:"):
                # Add to corpus
                new_text = user_input[7:].strip()
                corpus += " " + new_text
                new_word_set = extract_word_set(corpus)
                added_words = new_word_set - word_set
                word_set = new_word_set
                frozen_word_set = frozenset(word_set)
                classify_token_type.cache_clear()  # Clear cache
                print(f"\nAdded to corpus. Now {len(word_set):,} words total.")
                if added_words:
                    print(f"New words added: {', '.join(sorted(added_words))}")

            elif user_input.lower().startswith("max:"):
                # Set max length
                max_str = user_input[4:].strip().lower()
                if max_str == "all":
                    max_length = None
                    print("\nShowing all subsequences (no limit).")
                else:
                    try:
                        max_length = int(max_str)
                        print(f"\nMaximum subsequence length set to {max_length}.")
                    except ValueError:
                        print("\nInvalid max length. Use 'max:<number>' or 'max:all'.")

            else:
                # Classify the input
                classify_and_display(user_input, frozen_word_set, max_length)

        except KeyboardInterrupt:
            print("\n\nInterrupted. Type 'quit' to exit.")
        except EOFError:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            import traceback

            traceback.print_exc()


if __name__ == "__main__":
    main()
