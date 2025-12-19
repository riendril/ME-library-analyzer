"""
Corpus analysis module for extracting and classifying tokens.

This module provides functionality to:
1. Determine maximum useful token length based on frequency
2. Extract words from text for classification
3. Classify tokens by type
4. Build token sets with specified restrictions
5. Build external token sets from pre-defined token lists
"""

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import List, Set, Union

from src.shared_types import TokenInfo, TokenSet, TokenType


def determine_max_token_length(
    corpus: str,
    tau: int,
    min_viable_score: int,
    max_tries: int = 2000,
    verbose: bool = False,
) -> tuple[int, int]:
    """Determine maximum useful token length using conservative lower bound strategy.

    APPROACH:
    1. Find m_τ: largest length where ANY token appears ≥ τ times in corpus
    2. Find safe_max_length: shortest length where all longer tokens have
       max_score_bound = max(f(t)) × (length - 1) < min_viable_score

    This provides a conservative lower bound on the maximum useful token length.
    We can safely construct libraries using safe_max_length, then validate
    post-hoc by verifying all selected tokens have σ(t) > min_viable_score.

    Args:
        corpus: Training corpus text
        tau: Minimum frequency threshold (τ)
        min_viable_score: Minimum score threshold for token viability
            Tokens with max_score_bound < min_viable_score cannot be selected
        max_tries: Maximum length to search up to
        verbose: If True, print progress information

    Returns:
        Tuple of (m_tau, safe_max_length) where:
            m_tau: Largest length with any token appearing ≥ τ times
            safe_max_length: Conservative lower bound - all longer tokens
                have max_score_bound < min_viable_score
    """
    if verbose:
        print(
            f"Determining max token length with tau={tau}, min_viable_score={min_viable_score}"
        )
        print(f"Text length: {len(corpus):,} characters")
        print(f"Max search length: {max_tries}")
        print()

    # Cache all max frequencies for efficiency
    max_frequencies = {}
    m_tau = 0

    for length in range(2, max_tries + 1):
        if verbose:
            print(f"Checking length {length}...", end=" ", flush=True)

        # Count all n-grams of this length
        ngram_counts = Counter()
        for i in range(len(corpus) - length + 1):
            ngram = corpus[i : i + length]
            ngram_counts[ngram] += 1

        # Store max frequency for this length
        max_freq = max(ngram_counts.values()) if ngram_counts else 0
        if max_freq < tau:
            m_tau = length - 1
            break
        max_frequencies[length] = max_freq

        if verbose:
            print(f"max frequency = {max_freq}")

    if m_tau == 0:
        if verbose:
            print()
            print(f"=" * 70)
            print(f"WARNING: Reached max_tries={max_tries} without finding cutoff.")
            print(f"Using {max_tries} as max token length.")
            print(f"=" * 70)
        m_tau = max_tries
    else:
        if verbose:
            print()
            print(f"=" * 70)
            print(f"m_τ (largest length with freq ≥ {tau}): {m_tau}")
            print(f"=" * 70)

    # Find safe max_length: shortest length where all longer tokens
    # have max_score_bound < min_viable_score
    safe_max_length = m_tau
    for length in range(m_tau, 1, -1):
        max_freq = max_frequencies[length]
        if max_freq * (length - 1) >= min_viable_score:
            safe_max_length = length + 1
            break

    if verbose:
        print(
            f"Safe max_length (tokens beyond this can't reach min_viable_score): {safe_max_length}"
        )
        print(f"=" * 70)

    return m_tau, safe_max_length


def extract_word_set(corpus: str) -> Set[str]:
    """Extract real words from corpus, excluding fragments from contractions/hyphenation.

    Only matches letter sequences that appear as complete whitespace-delimited tokens,
    optionally followed by punctuation. This prevents matching fragments like:
    - "ve" from "I've"
    - "Co" from "Co-operate"
    - "Fu" from "Fu's"
    - "st" from "21st"
    - "un" from "un-American"

    Args:
        corpus: Text to extract words from

    Returns:
        Set of words found in the corpus (case-sensitive)

    >>> "ve" in extract_word_set("I've been there")
    False
    >>> "been" in extract_word_set("I've been there")
    True
    >>> "Co" in extract_word_set("Co-operate with them")
    False
    >>> "operate" in extract_word_set("Co-operate with them")
    False
    >>> "with" in extract_word_set("Co-operate with them")
    True
    """
    # Pattern: word preceded by whitespace/start AND followed by whitespace/punctuation/end
    # This ensures we only match complete tokens, not fragments within tokens
    pattern = r'(?:^|\s)([a-zA-Z]{2,})(?=\s|[.,!?;:\'"\)\]\}]|$)'
    words = re.findall(pattern, corpus, re.MULTILINE)

    # Store in a set for efficient lookup
    return set(words)


@lru_cache(maxsize=100000)
def classify_token_type(token: str, word_set: frozenset) -> TokenType:
    """Classify a token into its type category using word context.

    This function is cached to improve performance for repeated tokens.
    Note: word_set must be a frozenset for caching to work.

    Args:
        token: The token string to classify
        word_set: Frozen set of valid words for classification

    Returns:
        TokenType enumeration value
    """
    # Single character
    if len(token) == 1:
        return TokenType.SINGLE_CHARACTER

    # Full word (found in set)
    if token in word_set:
        return TokenType.FULL_WORD

    # Word surrounded by boundary characters (e.g., punctuation, quotes, etc.)
    stripped = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", token)
    if stripped in word_set:
        return TokenType.WORD_FOLLOWED_OR_PRECEDED_BY_BOUNDARY_CHARACTERS

    # Default case
    return TokenType.OTHER


def extract_token_sets(
    corpus: str,
    restrictions_list: List[List[bool]],
    max_length: int,
    token_set_names: List[str],
    extraction_corpus_name: str,
    restriction_descriptions: List[str],
    tau: int,
    min_viable_score: int,
) -> List[TokenSet]:
    """Build multiple token sets from corpus with different restrictions.

    Extracts all n-grams up to max_length once, then filters them according
    to each set of restrictions to produce multiple TokenSets efficiently.
    Tokens with max_score_bound < min_viable_score are excluded.

    Args:
        corpus: Training corpus text
        restrictions_list: List of restriction masks, where each mask is a list
            of booleans corresponding to TokenType values (True = include type)
        max_length: Maximum token length to extract
        token_set_names: Names for each token set (e.g., "S1", "S2", "S3")
        extraction_corpus_name: Name of corpus used for extraction
        restriction_descriptions: Human-readable descriptions of restrictions
        tau: Minimum frequency threshold used for m_tau determination
        min_viable_score: Minimum score threshold for token viability

    Returns:
        List of TokenSet objects, one for each set of restrictions

    Example:
        >>> restrictions = [
        ...     [False, True, False, False],  # S1: only FULL_WORD
        ...     [False, True, True, False],   # S2: FULL_WORD + WORD_WITH_BOUNDARIES
        ...     [False, True, True, True],    # S3: all except SINGLE_CHARACTER
        ... ]
        >>> sets = build_token_sets(
        ...     corpus="the word",
        ...     restrictions_list=restrictions,
        ...     max_length=10,
        ...     token_set_names=["S1", "S2", "S3"],
        ...     extraction_corpus_name="brown",
        ...     restriction_descriptions=["full words", "words+boundaries", "arbitrary"],
        ...     tau=2,
        ...     min_viable_score=100,
        ... )
    """
    assert len(restrictions_list) == len(token_set_names), (
        f"Mismatch: {len(restrictions_list)} restriction sets but "
        f"{len(token_set_names)} names"
    )
    assert len(restrictions_list) == len(restriction_descriptions), (
        f"Mismatch: {len(restrictions_list)} restriction sets but "
        f"{len(restriction_descriptions)} descriptions"
    )

    # Extract word set for classification
    word_set = extract_word_set(corpus)
    frozen_word_set = frozenset(word_set)  # For caching

    # Count all n-grams from length 1 to max_length
    print(f"Extracting n-grams up to length {max_length}...")
    ngram_counts: Counter = Counter()

    corpus_length = len(corpus)
    for length in range(1, max_length + 1):
        if length % 10 == 0:
            print(f"  Processing length {length}...")

        for i in range(corpus_length - length + 1):
            ngram = corpus[i : i + length]
            ngram_counts[ngram] += 1

    print(f"Extracted {len(ngram_counts):,} unique n-grams")

    # Classify all unique n-grams
    print("Classifying n-grams by type...")
    token_infos: List[TokenInfo] = []

    for ngram, frequency in ngram_counts.items():
        token_type = classify_token_type(ngram, frozen_word_set)

        token_info = TokenInfo(
            string=ngram,
            character_length=len(ngram),
            token_type=token_type,
            corpus_frequency=frequency,
        )
        token_infos.append(token_info)

    print(f"Classified {len(token_infos):,} tokens")

    # Build each TokenSet by filtering according to restrictions
    token_sets: List[TokenSet] = []

    for restrictions, name, description in zip(
        restrictions_list, token_set_names, restriction_descriptions
    ):
        assert len(restrictions) == len(TokenType), (
            f"Restrictions must have {len(TokenType)} booleans "
            f"(one per TokenType), got {len(restrictions)}"
        )

        # Filter tokens based on restrictions and min_viable_score
        filtered_tokens = [
            token
            for token in token_infos
            if restrictions[token.token_type]
            and token.max_score_bound >= min_viable_score
        ]

        # Sort by max_score_bound (descending) for efficient streaming later
        filtered_tokens.sort(key=lambda t: t.max_score_bound, reverse=True)

        print(
            f"Token set '{name}': {len(filtered_tokens):,} tokens "
            f"({description}, min_viable_score={min_viable_score})"
        )

        token_set = TokenSet(
            name=name,
            tokens=filtered_tokens,
            extraction_corpus=extraction_corpus_name,
            restrictions=description,
            tau=tau,
            min_viable_score=min_viable_score,
        )
        token_sets.append(token_set)

    return token_sets


def build_external_token_sets(
    corpus: str,
    file_paths: List[Union[str, Path]],
    set_names: List[str],
    descriptions: List[str],
) -> List[TokenSet]:
    """Build token sets from external JSON files containing pre-defined token lists.

    Loads tokens from JSON files and enriches them with corpus statistics.

    Args:
        corpus: Training corpus for frequency counting and classification
        file_paths: List of paths to JSON files, each containing a list of token strings
        set_names: Names for each token set (e.g., "SC")
        descriptions: Human-readable descriptions (used for both extraction_corpus
            and restrictions attributes)

    Returns:
        List of TokenSet objects, one for each external file

    Example:
        >>> token_sets = build_external_token_sets(
        ...     corpus="the word is here",
        ...     file_paths=["chords.json"],
        ...     set_names=["SC"],
        ...     descriptions=["CharaChorder starter library"],
        ...     tau=2,
        ...     min_viable_score=100,
        ... )
    """
    assert len(file_paths) == len(
        set_names
    ), f"Mismatch: {len(file_paths)} file paths but {len(set_names)} names"
    assert len(file_paths) == len(
        descriptions
    ), f"Mismatch: {len(file_paths)} file paths but {len(descriptions)} descriptions"

    # Extract word set for classification
    word_set = extract_word_set(corpus)
    frozen_word_set = frozenset(word_set)

    token_sets: List[TokenSet] = []

    for file_path, name, description in zip(file_paths, set_names, descriptions):
        print(f"Loading external token set '{name}' from {file_path}...")

        # Load token strings from JSON
        with open(file_path, "r", encoding="utf-8") as f:
            token_strings = json.load(f)

        if not isinstance(token_strings, list):
            raise ValueError(
                f"Expected JSON file to contain a list of strings, "
                f"got {type(token_strings).__name__}"
            )

        # Determine max token length from longest token in file
        max_token_length = max(len(token) for token in token_strings)
        print(f"  Loaded {len(token_strings)} tokens")
        print(f"  Max token length: {max_token_length}")

        # Build TokenInfo objects with corpus statistics
        token_infos: List[TokenInfo] = []

        for token_string in token_strings:
            # Count frequency in corpus
            corpus_frequency = corpus.count(token_string)

            # Classify token type
            token_type = classify_token_type(token_string, frozen_word_set)

            token_info = TokenInfo(
                string=token_string,
                character_length=len(token_string),
                token_type=token_type,
                corpus_frequency=corpus_frequency,
            )
            token_infos.append(token_info)

        print(f"  Enriched {len(token_infos)} tokens with corpus statistics")

        # Sort by max_score_bound (descending) for efficient streaming later
        token_infos.sort(key=lambda t: t.max_score_bound, reverse=True)

        # Create TokenSet
        token_set = TokenSet(
            name=name,
            tokens=token_infos,
            extraction_corpus=description,  # Use description as extraction_corpus
            restrictions=description,
            tau=0,
            min_viable_score=0,
        )
        token_sets.append(token_set)

    return token_sets
