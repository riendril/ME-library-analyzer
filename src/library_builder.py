"""
Library construction module for building chord libraries iteratively.

This module implements the greedy iterative algorithm described in the paper
(§3.2.2) for constructing chord libraries of a target size from token sets.
"""

import logging
from collections import Counter
from typing import List, Tuple

from src.shared_types import (
    ChordLibrary,
    LibraryToken,
    ScoredCandidate,
    TokenInfo,
    TokenSet,
)
from src.text_segmentation import (
    Segmentation,
    build_token_trie,
    find_optimal_text_segmentation,
)

logger = logging.getLogger(__name__)


def extract_candidate_concatenations(
    segmentation: Segmentation,
    token_set: TokenSet,
    safe_max_length: int,
) -> List[Tuple[str, int, TokenInfo]]:
    """Extract all possible candidate tokens by concatenating consecutive segments.

    This implements the candidate extraction step from §3.2.2: "Extract all token
    candidates by concatenating consecutive segments from O*(L^(k), C_train)".

    Args:
        segmentation: Current optimal segmentation
        token_set: Token set with restrictions (S_y) - used to filter candidates
        safe_max_length: Maximum token length (m)

    Returns:
        List of tuples (token_string, num_segments, token_info)
        where num_segments is how many segments this candidate would replace and
        token_info is the TokenInfo object from the token set. Only includes
        candidates that exist in token_set.

    """

    # Build trie from token set for efficient filtering (critical for large token sets)
    token_trie = build_token_trie(token_set.tokens)

    candidates = []
    num_segments = len(segmentation.segments)

    # Try all possible consecutive segment concatenations
    for start_idx in range(num_segments):
        # Start trie traversal from root for this starting position
        node = token_trie.root
        current_token = ""

        for end_idx in range(start_idx + 1, num_segments + 1):
            # Concatenate next segment
            segment_text = segmentation.segments[end_idx - 1].token_text

            # Traverse trie character by character for this segment
            valid_path = True
            for char in segment_text:
                if char not in node.children:
                    valid_path = False
                    break
                node = node.children[char]

            # If we fell off the trie, no point continuing from this start_idx
            if not valid_path:
                break

            current_token += segment_text

            # Check if this concatenation meets length requirements
            token_length = len(current_token)
            if token_length < 2:
                continue
            if token_length > safe_max_length:
                break

            # Check if this candidate is in our token set (we're at a valid end node)
            if not node.is_end_token:
                continue  # Not a complete token in S_y, skip it

            # Calculate how many segments this would replace
            num_segments_replaced = end_idx - start_idx

            # Include TokenInfo directly from the trie node
            candidates.append(
                (
                    current_token,
                    num_segments_replaced,
                    node.token_info,
                )
            )

    return candidates


def extract_and_score_candidates_from_segmentation(
    segmentation: Segmentation,
    token_set: TokenSet,
    iteration: int,
    safe_max_length: int,
) -> List[ScoredCandidate]:
    """Extract and score candidate tokens from current segmentation.

    Implements the scoring function σ(t) = f*(t) · (n_s(t) - 1) from Eq. 5.
    """
    logger.debug(f"Extracting candidate concatenations for iteration {iteration}")
    # Extract all candidate concatenations (now includes TokenInfo)
    candidate_tuples = extract_candidate_concatenations(
        segmentation, token_set, safe_max_length
    )

    logger.debug(f"Building candidate frequency counter")
    # Count frequency of each candidate in the segmentation (f*)
    candidate_frequencies = Counter(
        token_string for token_string, _, _ in candidate_tuples
    )

    # Score each unique candidate
    scored_candidates = []
    seen_tokens = set()

    logger.debug(f"Starting calculations")
    for token_string, num_segments, token_info in candidate_tuples:
        # Skip if we've already processed this token
        if token_string in seen_tokens:
            continue
        seen_tokens.add(token_string)

        # Get segmentation frequency f*(t)
        segmentation_frequency = candidate_frequencies[token_string]

        # Calculate score: σ(t) = f*(t) · (n_s(t) - 1)
        replacement_score = segmentation_frequency * (num_segments - 1)

        scored_candidate = ScoredCandidate(
            token_info=token_info,
            subsegment_count=num_segments,
            segmentation_frequency=segmentation_frequency,
            replacement_score=replacement_score,
        )
        scored_candidates.append(scored_candidate)

    logger.debug(f"Finished calculations, sorting...")
    # Sort by score descending
    scored_candidates.sort(key=lambda c: c.replacement_score, reverse=True)
    logger.debug(f"Finished sorting")

    return scored_candidates


def build_chord_library_iterative(
    train_corpus: str,
    token_set: TokenSet,
    target_size: int,
    safe_max_length: int,
    num_tokens_to_test: int,
    max_refinement_swaps: int,
    top_excluded_count: int,
    initial_library: ChordLibrary,
    verbose: bool,
) -> ChordLibrary:
    """Build a chord library iteratively using greedy selection.

    Implements the algorithm from §3.2.2:
    1. Start with L^(0) = ∅ (or optionally from an existing library)
    2. For k = 0 to N_x:
       - Compute optimal segmentation O*(L^(k), C_train)
       - Extract and score candidates
       - Add highest-scoring token to library
    3. Perform refinement step

    Args:
        train_corpus: Training corpus text
        token_set: Token set with restrictions (S_y)
        target_size: Target library size (N_x)
        safe_max_length: Maximum token length (m)
        num_tokens_to_test: Number of best/worst tokens to test during refinement
        max_refinement_swaps: Maximum swaps during refinement (None = unlimited)
        top_excluded_count: Number of top excluded candidates to save
        verbose: Whether to print progress
        initial_library: Optional starting library (enables incremental building)

    Returns:
        ChordLibrary with selected tokens and metadata
    """
    if verbose:
        logger.info(
            f"Building library '{token_set.name}' with target size {target_size}"
        )
        logger.info(f"Max token length: {safe_max_length}")
        logger.info(f"Training corpus length: {len(train_corpus):,} characters")

    # Start with empty library or use provided initial library
    if initial_library is not None:
        if initial_library.target_size >= target_size:
            raise ValueError(
                f"Initial library size ({initial_library.target_size}) must be "
                f"smaller than target size ({target_size})"
            )
        if initial_library.token_set_name != token_set.name:
            logger.warning(
                f"Initial library is from token set '{initial_library.token_set_name}' "
                f"but building for '{token_set.name}'"
            )

        current_library = [token.token_info for token in initial_library.tokens]
        selection_metadata = [
            (token.subsegment_count, token.selection_iteration)
            for token in initial_library.tokens
        ]
        start_iteration = len(current_library) + 1

        if verbose:
            logger.info(
                f"Starting from existing library with {start_iteration - 1} tokens "
                f"(need {target_size + 1 - start_iteration} more)"
            )
    else:
        current_library: List[TokenInfo] = []
        selection_metadata: List[Tuple[int, int]] = []
        start_iteration = 1

    # Iterative construction
    for iteration in range(start_iteration, target_size + 1):
        if verbose and iteration % 10 == 0:
            logger.info(f"Iteration {iteration}/{target_size}...")

        logger.debug(f"Finding optimal segmentation for iteration {iteration}")
        # Segment corpus with current library
        segmentation = find_optimal_text_segmentation(train_corpus, current_library)

        # Extract and score candidates
        candidates = extract_and_score_candidates_from_segmentation(
            segmentation=segmentation,
            token_set=token_set,
            iteration=iteration,
            safe_max_length=safe_max_length,
        )

        # Check if we have any valid candidates
        if not candidates:
            logger.warning(
                f"No valid candidates found at iteration {iteration}. "
                f"Stopping with library size {len(current_library)}"
            )
            break

        # Select highest-scoring candidate
        best_candidate = candidates[0]

        # Add to library
        current_library.append(best_candidate.token_info)
        selection_metadata.append((best_candidate.subsegment_count, iteration))

        if verbose:
            logger.info(
                f"  Added '{best_candidate.token_info.string}' "
                f"(score: {best_candidate.replacement_score:.1f}, "
                f"f*: {best_candidate.segmentation_frequency}, "
                f"n_s: {best_candidate.subsegment_count})"
            )

    if verbose:
        logger.info(f"✓ Iterative construction complete: {len(current_library)} tokens")

    # Convert to LibraryToken objects with initial metadata
    library_tokens = []
    for token_info, (_, iteration) in zip(current_library, selection_metadata):
        library_tokens.append(
            LibraryToken(
                token_info=token_info,
                subsegment_count=0,  # Will be calculated in refinement
                reduction_score=0.0,  # Will be calculated in refinement
                selection_iteration=iteration,
                usage_count=0,  # Will be calculated in refinement
            )
        )

    # Create initial library (before refinement)
    library = ChordLibrary(
        token_set_name=token_set.name,
        target_size=target_size,
        tokens=library_tokens,
        training_corpus="",  # Will be set by caller
        tau=token_set.tau,
        min_viable_score=token_set.min_viable_score,
        construction_iterations=len(current_library),
        refinement_swaps=0,
    )

    # Perform refinement
    refined_library = refine_library(
        library=library,
        train_corpus=train_corpus,
        token_set=token_set,
        safe_max_length=safe_max_length,
        max_swaps=max_refinement_swaps,
        top_excluded_count=top_excluded_count,
        verbose=verbose,
        num_tokens_to_test=num_tokens_to_test,
    )

    return refined_library


def refine_library(
    library: ChordLibrary,
    train_corpus: str,
    token_set: TokenSet,
    safe_max_length: int,
    num_tokens_to_test: int,
    max_swaps: int,
    top_excluded_count: int,
    verbose: bool,
) -> ChordLibrary:
    """Refine library by testing multiple tokens for swap to find optimal single-step improvement.

    New refinement approach that tests the actual impact on total segmentation length:
    1. Test removing each of the N worst-scoring tokens to find which gives shortest corpus segmentation
    2. With the best removal identified, extract candidates from that reduced segmentation
    3. Test adding each of the N best candidates to find which reduces segmentation most
    4. Perform the swap that gives the best total segmentation length improvement

    This approach directly optimizes for segmentation length rather than relying on
    individual token scores, avoiding local optima where scores don't reflect true contribution.

    Args:
        library: Library to refine
        train_corpus: Training corpus text
        token_set: Token set with restrictions
        safe_max_length:
        num_tokens_to_test: Number of best/worst tokens to test during refinement
        max_swaps: Maximum number of swaps to perform (None = unlimited)
        top_excluded_count: Number of top excluded candidates to save
        verbose: Whether to print progress

    Returns:
        Refined ChordLibrary with updated tokens and swap count
    """
    if verbose:
        logger.info(f"Refining library '{library.token_set_name}'...")

    swap_count = 0
    current_library_tokens = list(library.tokens)  # Start with LibraryToken objects
    swapped_out_tokens = []
    last_swap_candidates = []

    while True:
        # Extract TokenInfo for segmentation (handles both TokenInfo and LibraryToken)
        current_token_infos = [token.token_info for token in current_library_tokens]

        # Segment with current library
        current_segmentation = find_optimal_text_segmentation(
            train_corpus, current_token_infos
        )

        # Count usage of each token in current segmentation
        usage_counts = {}
        for segment in current_segmentation.segments:
            token_text = segment.token_text
            usage_counts[token_text] = usage_counts.get(token_text, 0) + 1

        # Recalculate subsegment_count for each library token
        # by segmenting the token's text with the library excluding that token
        token_subsegment_counts = {}
        for lib_token in current_library_tokens:
            # Create library excluding this token
            library_without_token = [
                t.token_info
                for t in current_library_tokens
                if t.token_info.string != lib_token.token_info.string
            ]
            # Segment the token's text with the reduced library
            token_segmentation = find_optimal_text_segmentation(
                lib_token.token_info.string, library_without_token
            )
            # Subsegment count is the number of segments
            token_subsegment_counts[lib_token.token_info.string] = len(
                token_segmentation.segments
            )

            # TODO: The refinement should not search for the best
            # individual replacement score of a candidate, but for the candidate
            # that reduces the total segmentation length (on the corpus) the
            # most. Is that the same?

            # TODO: If not, it should not be the candidate with the
            # worst individual score here that gets swapped out but the
            # candidate with the best performing library_without_token on the
            # corpus, right?

        # Update all LibraryToken objects with current stats (subsegment_count,
        # usage_count and reduction_score)
        updated_library_tokens = []
        for lib_token in current_library_tokens:
            token_string = lib_token.token_info.string
            subsegment_count = token_subsegment_counts[token_string]
            frequency = usage_counts.get(token_string, 0)
            reduction_score = (subsegment_count - 1) * frequency

            updated_token = LibraryToken(
                token_info=lib_token.token_info,
                subsegment_count=subsegment_count,
                reduction_score=reduction_score,
                selection_iteration=lib_token.selection_iteration,
                usage_count=frequency,
            )
            updated_library_tokens.append(updated_token)

        # Sort library tokens by reduction_score (descending)
        updated_library_tokens.sort(key=lambda t: t.reduction_score, reverse=True)
        current_library_tokens = updated_library_tokens

        # NEW REFINEMENT APPROACH: Test worst N tokens for removal based on
        # total segmentation length, then test best N candidates for addition

        # Step 1: Test removing each of the worst N tokens to find which gives shortest segmentation
        worst_tokens_to_test = current_library_tokens[-num_tokens_to_test:]

        logger.debug(f"=== Testing removal of worst {num_tokens_to_test} tokens ===")

        best_removal_length = float("inf")
        best_token_to_remove = None
        best_token_to_remove_rank = None
        removal_test_results = []

        for rank_idx, test_token in enumerate(worst_tokens_to_test, start=1):
            # Create library without this token
            library_without = [
                t.token_info
                for t in current_library_tokens
                if t.token_info.string != test_token.token_info.string
            ]

            # Segment corpus without this token
            test_segmentation = find_optimal_text_segmentation(
                train_corpus, library_without
            )
            test_length = len(test_segmentation.segments)

            removal_test_results.append(
                {
                    "token": test_token,
                    "segmentation_length": test_length,
                    "reduction_score": test_token.reduction_score,
                    "rank": rank_idx,
                }
            )

            if test_length < best_removal_length:
                best_removal_length = test_length
                best_token_to_remove = test_token
                best_token_to_remove_rank = rank_idx

        # Log removal test results
        logger.debug("Removal test results (sorted by segmentation length):")
        removal_test_results.sort(key=lambda x: x["segmentation_length"])
        for result in removal_test_results:
            logger.debug(
                f"  '{result['token'].token_info.string}': "
                f"seg_len={result['segmentation_length']}, "
                f"reduction_score={result['reduction_score']:.1f}, "
                f"rank={result['rank']}"
            )
        logger.debug(
            f"Best token to remove: '{best_token_to_remove.token_info.string}' "
            f"(rank {best_token_to_remove_rank} of {num_tokens_to_test}, "
            f"gives segmentation length {best_removal_length})"
        )

        # Step 2: With the best removal identified, create that reduced library
        # and extract candidates from its segmentation
        reduced_library = [
            t.token_info
            for t in current_library_tokens
            if t.token_info.string != best_token_to_remove.token_info.string
        ]

        # Segment with the reduced library
        reduced_segmentation = find_optimal_text_segmentation(
            train_corpus, reduced_library
        )

        # Extract candidates from this reduced segmentation
        all_swap_candidates = extract_and_score_candidates_from_segmentation(
            segmentation=reduced_segmentation,
            token_set=token_set,
            iteration=library.construction_iterations + swap_count,
            safe_max_length=safe_max_length,
        )

        # Filter out the token that was just removed
        current_library_strings = {t.token_info.string for t in current_library_tokens}
        swap_candidates = [
            cand
            for cand in all_swap_candidates
            if cand.token_info.string not in current_library_strings
        ]

        logger.debug(
            f"Filtered candidates: {len(all_swap_candidates)} total, "
            f"{len(swap_candidates)} excluded (removed {len(all_swap_candidates) - len(swap_candidates)} already in library)"
        )

        # Store for final output
        last_swap_candidates = swap_candidates

        # Check if we've reached max swaps
        if max_swaps is not None and swap_count >= max_swaps:
            if verbose:
                logger.info(f"Reached max swaps limit: {max_swaps}")
            break

        # Check if we have any candidates to consider
        if not swap_candidates:
            if verbose:
                logger.info(
                    f"No excluded candidates available. Refinement complete after {swap_count} swaps."
                )
            break

        # Step 3: Test adding each of the best N candidates to see which reduces segmentation most
        best_candidates_to_test = swap_candidates[:num_tokens_to_test]

        logger.debug(
            f"=== Testing addition of best {num_tokens_to_test} candidates ==="
        )

        best_addition_length = float("inf")
        best_candidate_to_add = None
        best_candidate_to_add_rank = None
        addition_test_results = []

        for rank_idx, test_candidate in enumerate(best_candidates_to_test, start=1):
            # Create library with reduced library + this candidate
            library_with_candidate = reduced_library + [test_candidate.token_info]

            # Segment corpus with this library
            test_segmentation = find_optimal_text_segmentation(
                train_corpus, library_with_candidate
            )
            test_length = len(test_segmentation.segments)

            addition_test_results.append(
                {
                    "candidate": test_candidate,
                    "segmentation_length": test_length,
                    "replacement_score": test_candidate.replacement_score,
                    "rank": rank_idx,
                }
            )

            if test_length < best_addition_length:
                best_addition_length = test_length
                best_candidate_to_add = test_candidate
                best_candidate_to_add_rank = rank_idx

        # Log addition test results
        logger.debug("Addition test results (sorted by segmentation length):")
        addition_test_results.sort(key=lambda x: x["segmentation_length"])
        for result in addition_test_results:
            logger.debug(
                f"  '{result['candidate'].token_info.string}': "
                f"seg_len={result['segmentation_length']}, "
                f"replacement_score={result['replacement_score']:.1f}, "
                f"rank={result['rank']}"
            )
        logger.debug(
            f"Best candidate to add: '{best_candidate_to_add.token_info.string}' "
            f"(rank {best_candidate_to_add_rank} of {num_tokens_to_test}, "
            f"gives segmentation length {best_addition_length})"
        )

        # Step 4: Check if the swap actually improves segmentation
        current_length = len(current_segmentation.segments)

        if best_addition_length >= current_length:
            if verbose:
                logger.info(
                    f"No beneficial swaps found. Current length: {current_length}, "
                    f"best swap would give: {best_addition_length}. "
                    f"Refinement complete after {swap_count} swaps."
                )
            break

        # Perform swap
        improvement = current_length - best_addition_length
        if verbose:
            logger.info(
                f"Swap {swap_count + 1}: "
                f"Removing '{best_token_to_remove.token_info.string}' "
                f"(reduction_score: {best_token_to_remove.reduction_score:.1f}, "
                f"rank: {best_token_to_remove_rank}/{num_tokens_to_test} worst) "
                f"Adding '{best_candidate_to_add.token_info.string}' "
                f"(replacement_score: {best_candidate_to_add.replacement_score:.1f}, "
                f"rank: {best_candidate_to_add_rank}/{num_tokens_to_test} best) "
                f"Segmentation: {current_length} -> {best_addition_length} "
                f"(improvement: {improvement})"
            )

        # Store the removed token
        removed_token = LibraryToken(
            token_info=best_token_to_remove.token_info,
            subsegment_count=best_token_to_remove.subsegment_count,
            reduction_score=best_token_to_remove.reduction_score,
            selection_iteration=best_token_to_remove.selection_iteration,
            usage_count=best_token_to_remove.usage_count,
        )
        swapped_out_tokens.append(removed_token)

        # Convert ScoredCandidate to LibraryToken for the new addition
        new_token = LibraryToken(
            token_info=best_candidate_to_add.token_info,
            subsegment_count=best_candidate_to_add.subsegment_count,
            reduction_score=best_candidate_to_add.replacement_score,  # Initial score
            selection_iteration=library.construction_iterations + swap_count,
            usage_count=best_candidate_to_add.segmentation_frequency,
        )

        # Update library: remove worst performer, add best candidate
        current_library_tokens = [
            t
            for t in current_library_tokens
            if t.token_info.string != best_token_to_remove.token_info.string
        ]
        current_library_tokens.append(new_token)

        swap_count += 1

    # Retain top N excluded candidates for analysis
    top_excluded_candidates = last_swap_candidates[:top_excluded_count]

    if verbose:
        logger.info(
            f"Refinement complete: {swap_count} swaps, "
            f"{len(swapped_out_tokens)} tokens removed"
        )

    # Create refined library
    refined_library = ChordLibrary(
        token_set_name=library.token_set_name,
        target_size=library.target_size,
        tokens=current_library_tokens,
        training_corpus=library.training_corpus,
        tau=library.tau,
        min_viable_score=library.min_viable_score,
        construction_iterations=library.construction_iterations,
        refinement_swaps=swap_count,
        swapped_out_tokens=swapped_out_tokens,
        top_excluded_candidates=top_excluded_candidates,
    )

    return refined_library
