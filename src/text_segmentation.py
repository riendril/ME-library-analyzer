"""
Text segmentation module with dynamic programming optimization.

This module provides functionality to segment text optimally using
currently selected tokens via dynamic programming with trie-based search
and persistent caching for improved performance.
"""

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.shared_types import LibraryToken, TokenInfo, TokenType

logger = logging.getLogger(__name__)


@dataclass
class TextSegment:
    """Represents a segment of text in the optimal segmentation"""

    token_text: str  # The token text
    start_pos: int  # Start position in the original text
    end_pos: int  # End position in the original text
    token_info: TokenInfo  # Associated token information

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "token_text": self.token_text,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "token_info": self.token_info.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TextSegment":
        """Create from dictionary after JSON deserialization."""
        return cls(
            token_text=data["token_text"],
            start_pos=data["start_pos"],
            end_pos=data["end_pos"],
            token_info=TokenInfo.from_dict(data["token_info"]),
        )


@dataclass
class Segmentation:
    """Stores the optimal segmentation of a corpus with a library.

    Represents O*(L_xy, C_z) from the paper.
    """

    library_name: str  # e.g., "L_S1_N100"
    corpus_name: str  # e.g., "reddit"
    segments: List[TextSegment]  # List of TextSegment objects in segmentation order

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "library_name": self.library_name,
            "corpus_name": self.corpus_name,
            "segments": [seg.to_dict() for seg in self.segments],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Segmentation":
        """Create from dictionary after JSON deserialization."""
        return cls(
            library_name=data["library_name"],
            corpus_name=data["corpus_name"],
            segments=[TextSegment.from_dict(seg_data) for seg_data in data["segments"]],
        )

    def save_to_file(self, file_path: Union[str, Path]) -> None:
        """Save segmentation to JSON file."""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_from_file(cls, file_path: Union[str, Path]) -> "Segmentation":
        """Load segmentation from JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class TrieNode:
    """Node in the token trie structure"""

    children: Dict[str, "TrieNode"]
    is_end_token: bool
    token_info: Optional[TokenInfo]

    def __init__(self):
        self.children = {}
        self.is_end_token = False
        self.token_info = None


class TokenTrie:
    """Trie data structure for efficient token lookup"""

    def __init__(self):
        self.root = TrieNode()

    def insert(self, token_info: TokenInfo):
        """Insert a token into the trie

        Args:
            token_info: TokenInfo object to insert
        """
        node = self.root
        for char in token_info.string:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]

        node.is_end_token = True
        node.token_info = token_info


def extract_single_character_tokens(text: str) -> List[TokenInfo]:
    """Extract all unique single characters from text as tokens.

    Args:
        text: Input text to extract characters from

    Returns:
        List of TokenInfo objects for each unique character
    """
    unique_chars = set(text)
    char_tokens = []

    for char in sorted(unique_chars):
        token_info = TokenInfo(
            string=char,
            character_length=1,
            token_type=TokenType.SINGLE_CHARACTER,
            corpus_frequency=text.count(char),
        )
        char_tokens.append(token_info)

    return char_tokens


def find_optimal_text_segmentation(
    text: str, library_tokens: List[Union[TokenInfo, LibraryToken]]
) -> Segmentation:
    """Find optimal segmentation that minimizes total usage cost.
    Uses dynamic programming with trie-based search.

    Args:
        text: Input text to segment
        library_tokens: List of available tokens (can be TokenInfo or LibraryToken)

    Returns:
        Segmentation object representing the minimum cost segmentation
    """
    # Extract single character tokens from text
    char_tokens = extract_single_character_tokens(text)

    # Extract TokenInfo from library_tokens (handles both TokenInfo and LibraryToken)
    token_infos = []
    for token in library_tokens:
        if isinstance(token, LibraryToken):
            token_infos.append(token.token_info)
        else:
            token_infos.append(token)

    all_tokens = char_tokens + token_infos

    # Build token trie for efficient lookups
    token_trie = build_token_trie(all_tokens)

    # Create a dictionary for token data lookup during reconstruction
    token_dict = {token.string: token for token in all_tokens}

    # Find the maximum token length for optimization
    max_token_length = max(len(token.string) for token in all_tokens)

    # Initialize DP array: dp[i] = (min_cost, previous_position)
    text_length = len(text)
    dp = [(float("inf"), -1) for _ in range(text_length + 1)]
    dp[0] = (0, -1)  # Base case: empty string has cost 0

    # Fill DP array using trie-based lookups
    for i in range(1, text_length + 1):
        optimal_segmentation_dp_step(text, i, max_token_length, token_trie, dp)

    # Check if segmentation is possible
    if dp[text_length][0] == float("inf"):
        raise ValueError("Cannot segment text: no valid tokenization found")

    # Reconstruct the segmentation
    segmentation = reconstruct_segmentation(text, dp, token_dict, text_length)

    # Return as Segmentation object with generic names
    # Caller should update library_name and corpus_name as needed
    return Segmentation(
        library_name="unknown",
        corpus_name="unknown",
        segments=segmentation,
    )


def build_token_trie(tokens: List[TokenInfo]) -> TokenTrie:
    """Build a trie from the provided tokens for efficient lookup.

    Args:
        tokens: List of TokenInfo objects to build the trie from

    Returns:
        TokenTrie with all tokens inserted
    """
    trie = TokenTrie()
    for token in tokens:
        trie.insert(token)
    return trie


def optimal_segmentation_dp_step(
    text: str,
    pos: int,
    max_token_length: int,
    token_trie: TokenTrie,
    dp: List[tuple[float, int]],
) -> None:
    """Execute a single DP step for the optimal segmentation algorithm using trie.

    Args:
        text: Input text to segment
        pos: Current position in the text
        max_token_length: Maximum token length to consider
        token_trie: Trie containing all valid tokens
        dp: Dynamic programming array to update
    """
    # Only look back up to max_token_length positions for efficiency
    start_pos = max(0, pos - max_token_length)

    # Traverse backwards from current position to find valid tokens using trie
    for j in range(start_pos, pos):
        # Skip unreachable positions
        if dp[j][0] == float("inf"):
            continue

        # Use trie to find if text[j:pos] is a valid token
        node = token_trie.root
        found_token = True

        for k in range(j, pos):
            char = text[k]
            if char not in node.children:
                found_token = False
                break
            node = node.children[char]

        # If we found a valid token
        if found_token and node.is_end_token:
            cost = 1

            # Calculate total cost if we use this token
            total_cost = dp[j][0] + cost

            # Update if this gives a better solution
            if total_cost < dp[pos][0]:
                dp[pos] = (total_cost, j)


def reconstruct_segmentation(
    text: str,
    dp: List[tuple[float, int]],
    token_dict: Dict[str, TokenInfo],
    text_length: int,
) -> List[TextSegment]:
    """Reconstruct the segmentation by backtracking through the DP array.

    Args:
        text: Input text
        dp: Dynamic programming array
        token_dict: Dictionary for TokenInfo lookup
        text_length: Length of the input text

    Returns:
        List of TextSegment objects in the correct order
    """
    result = []
    pos = text_length

    while pos > 0:
        start_pos = dp[pos][1]
        token_text = text[start_pos:pos]
        token_info = token_dict[token_text]

        # Create TextSegment for this token
        segment = TextSegment(
            token_text=token_text,
            start_pos=start_pos,
            end_pos=pos,
            token_info=token_info,
        )
        result.append(segment)
        pos = start_pos

    # Reverse to get correct order (we built it backwards)
    return result[::-1]


def count_token_usage_in_segmentation(
    segmentation: Segmentation,
) -> Dict[str, int]:
    """Count how many times each token appears in the segmentation.

    Args:
        segmentation: Segmentation object

    Returns:
        Dictionary mapping token strings to their usage counts
    """
    usage_counts = {}
    for segment in segmentation.segments:
        token_text = segment.token_text
        usage_counts[token_text] = usage_counts.get(token_text, 0) + 1
    return usage_counts


def visualize_text_segmentation(
    segmentation: Segmentation,
    segment_length: int,
    segments_to_show: int,
) -> str:
    """Visualize segments of the text segmentation using | as separators.

    Args:
        segmentation: Segmentation object
        segment_length: Number of segments to show in each view (not character length)
        segments_to_show: Number of different views to show

    Returns:
        String with visualization showing token text separated by pipes
    """
    if not segmentation.segments:
        return "No segmentation available to visualize"

    total_segments = len(segmentation.segments)
    visualizations = []

    # Calculate segment boundaries for each view
    for view_idx in range(segments_to_show):
        # Calculate the range of segments for this view
        if segments_to_show == 1:
            # For single view, use entire segmentation
            view_start = 0
            view_end = total_segments
        else:
            # Distribute views evenly across total segments
            view_start = view_idx * total_segments // segments_to_show
            view_end = (view_idx + 1) * total_segments // segments_to_show

        # Pick a random starting position within this view's range
        # Ensure we can fit segment_length segments
        max_start = max(view_start, view_end - segment_length)
        start_segment = (
            random.randint(view_start, max_start)
            if max_start >= view_start
            else view_start
        )

        # Calculate ending segment index (exclusive)
        end_segment = min(start_segment + segment_length, total_segments)

        # Get segments for this view
        view_segments = segmentation.segments[start_segment:end_segment]

        # Build visualization for this view
        view_text = f"Segmentation view {view_idx + 1} [segments {start_segment}:{end_segment}]:\n"

        # Extract token texts and join with pipes
        token_texts = [segment.token_text for segment in view_segments]
        segmented_text = "|".join(token_texts)
        view_text += segmented_text + "\n\n"

        # List the segments with their details
        view_text += "Tokens in this segment:\n"
        for segment in view_segments:
            token_type = segment.token_info.token_type.name
            corpus_freq = segment.token_info.corpus_frequency

            view_text += (
                f"[{segment.start_pos}:{segment.end_pos}] '{segment.token_text}' "
                f"(corpus_frequency: {corpus_freq}, "
                f"type: {token_type})\n"
            )

        visualizations.append(view_text)

    return "\n".join(visualizations)
