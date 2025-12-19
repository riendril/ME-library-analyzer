"""
Shared type definitions for chord library analysis.

This module defines the type system for tokens at different stages:
1. TokenInfo: Immutable token extracted from corpus
2. ScoredCandidate: Token scored for library addition (transient during construction)
3. LibraryToken: Token currently in library (updated each iteration during construction/refinement)
4. ChordLibrary: Complete library with finalized LibraryToken states (persistent storage)
"""

import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Union


class TokenType(IntEnum):
    """Types of tokens with increasing unfamiliarity"""

    SINGLE_CHARACTER = 0
    FULL_WORD = 1
    WORD_FOLLOWED_OR_PRECEDED_BY_BOUNDARY_CHARACTERS = 2
    OTHER = 3


# ============================================================================
# STAGE 1: Token Extraction
# ============================================================================


@dataclass
class TokenInfo:
    """Immutable token information extracted from corpus.

    This represents a token candidate with only corpus-level statistics.
    No segmentation-dependent data.
    """

    string: str
    character_length: int
    token_type: TokenType
    corpus_frequency: int  # f(t) - raw count in extraction corpus

    @property
    def max_possible_reduction(self) -> int:
        """Maximum segments this token could replace (n_s(t))"""
        return self.character_length - 1

    @property
    def max_score_bound(self) -> int:
        """Maximum possible score: σ_max(t) = f(t) × (|t| - 1)"""
        return self.corpus_frequency * (self.character_length - 1)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "string": self.string,
            "character_length": self.character_length,
            "token_type": self.token_type.name,
            "corpus_frequency": self.corpus_frequency,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TokenInfo":
        """Create from dictionary after JSON deserialization"""
        return cls(
            string=data["string"],
            character_length=data["character_length"],
            token_type=TokenType[data["token_type"]],
            corpus_frequency=data["corpus_frequency"],
        )


@dataclass
class TokenSet:
    """Collection of extracted tokens from a corpus.

    Represents S_y in the paper (e.g., S1, S2, S3).
    """

    name: str  # "S1_full_words", "S2_words_with_boundaries", etc.
    tokens: List[TokenInfo]
    extraction_corpus: str  # Which corpus these came from
    restrictions: str  # Description of token type restrictions
    tau: int  # Minimum frequency threshold used for m_tau determination
    min_viable_score: int  # Minimum score threshold for token viability

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "name": self.name,
            "tokens": [token.to_dict() for token in self.tokens],
            "extraction_corpus": self.extraction_corpus,
            "restrictions": self.restrictions,
            "tau": self.tau,
            "min_viable_score": self.min_viable_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TokenSet":
        """Create from dictionary after JSON deserialization"""
        return cls(
            name=data["name"],
            tokens=[TokenInfo.from_dict(token_data) for token_data in data["tokens"]],
            extraction_corpus=data["extraction_corpus"],
            restrictions=data["restrictions"],
            tau=data["tau"],
            min_viable_score=data["min_viable_score"],
        )

    def save_to_file(self, file_path: Union[str, Path]) -> None:
        """Save token set to JSON file"""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_from_file(cls, file_path: Union[str, Path]) -> "TokenSet":
        """Load token set from JSON file"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def stream_load_from_file(
        cls,
        file_path: Union[str, Path],
        configured_min_viable_score: int,
    ) -> "TokenSet":
        """Load token set from JSON file, filtering by configured_min_viable_score during load.

        Assumes tokens are sorted by max_score_bound in descending order.
        Stops loading once max_score_bound drops below threshold.

        Args:
            file_path: Path to JSON file
            configured_min_viable_score: Minimum max_score_bound threshold for loading tokens

        Returns:
            TokenSet with only tokens meeting the threshold

        Raises:
            ValueError: If token set's min_viable_score is higher than configured value
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Load metadata
        name = data["name"]
        extraction_corpus = data["extraction_corpus"]
        restrictions = data["restrictions"]
        tau = data["tau"]
        set_min_viable_score = data["min_viable_score"]

        # Validate that the saved token set has a compatible min_viable_score
        if set_min_viable_score > configured_min_viable_score:
            raise ValueError(
                f"Token set '{name}' was built with min_viable_score={set_min_viable_score}, "
                f"which is higher than configured min_viable_score={configured_min_viable_score}. "
                f"This means the token set may be incomplete for the current configuration. "
                f"Please rebuild the token set with the lower min_viable_score threshold."
            )

        # Stream through tokens, stop when below threshold
        filtered_tokens = []
        for token_data in data["tokens"]:
            token = TokenInfo.from_dict(token_data)
            if token.max_score_bound < configured_min_viable_score:
                break  # Tokens are sorted, so we can stop here
            filtered_tokens.append(token)

        return cls(
            name=name,
            tokens=filtered_tokens,
            extraction_corpus=extraction_corpus,
            restrictions=restrictions,
            tau=tau,
            min_viable_score=configured_min_viable_score,
        )


# ============================================================================
# STAGE 2: Candidate Scoring (during library construction)
# ============================================================================


@dataclass
class ScoredCandidate:
    """A token candidate scored for potential library addition.

    This represents the score σ(t) = f*(t) · (n_s(t) - 1) from Eq. 5.
    This is a transient type used only during library construction.
    """

    token_info: TokenInfo  # Reference to the base token
    subsegment_count: int  # n_s(t) - how many segments this replaces
    segmentation_frequency: int  # f*(t) - count in CURRENT segmentation
    replacement_score: float  # σ(t) from Eq. 5

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "token_info": self.token_info.to_dict(),
            "subsegment_count": self.subsegment_count,
            "segmentation_frequency": self.segmentation_frequency,
            "replacement_score": self.replacement_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScoredCandidate":
        """Create from dictionary after JSON deserialization"""
        return cls(
            token_info=TokenInfo.from_dict(data["token_info"]),
            subsegment_count=data["subsegment_count"],
            segmentation_frequency=data["segmentation_frequency"],
            replacement_score=data["replacement_score"],
        )


# ============================================================================
# STAGE 3: Iterative Library Construction (updated each iteration)
# ============================================================================


@dataclass
class LibraryToken:
    """A token in a chord library with dynamic usage statistics.

    This is NOT a finalized product - LibraryToken is recalculated and updated
    during each iteration of library construction and refinement. The
    reduction_score and usage_count are recalculated based on
    the current segmentation state.

    After all iterations complete (construction + refinement), the final state
    of LibraryToken objects is persisted in a ChordLibrary for storage.

    Similar to ScoredCandidate (transient during construction), but represents
    tokens that are currently IN the library being built/refined.
    """

    token_info: TokenInfo  # Reference to the base token
    subsegment_count: int  # n_s(t) - how many segments this token replaces
    usage_count: int  # f*(t) in current segmentation (updated each iteration)
    reduction_score: float  # (n_s(t) - 1) * f*(t) - recalculated each segmentation
    selection_iteration: int  # When it was added to library (1-indexed)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "token_info": self.token_info.to_dict(),
            "subsegment_count": self.subsegment_count,
            "usage_count": self.usage_count,
            "reduction_score": self.reduction_score,
            "selection_iteration": self.selection_iteration,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LibraryToken":
        """Create from dictionary after JSON deserialization"""
        return cls(
            token_info=TokenInfo.from_dict(data["token_info"]),
            subsegment_count=data["subsegment_count"],
            usage_count=data["usage_count"],
            reduction_score=data["reduction_score"],
            selection_iteration=data["selection_iteration"],
        )


# ============================================================================
# STAGE 4: Persistent Library Storage
# ============================================================================


@dataclass
class ChordLibrary:
    """A constructed chord library of specific size from a token set.

    Represents L_xy in the paper (token set y, size x).

    This is the persistent storage format - it contains the final state of
    all LibraryToken objects after construction and refinement are complete.
    """

    token_set_name: str  # "S1", "S2", etc.
    target_size: int  # N_x from the paper
    tokens: List[LibraryToken]

    # Construction metadata
    training_corpus: str
    tau: int  # Minimum frequency threshold used for m_tau determination
    min_viable_score: int  # Minimum score threshold for token viability
    construction_iterations: int
    refinement_swaps: int  # How many swaps during refinement

    # Optional fields for analysis and visualization
    swapped_out_tokens: List[LibraryToken] = None  # Tokens removed during refinement
    top_excluded_candidates: List[ScoredCandidate] = (
        None  # Highest-scoring excluded tokens
    )

    def __post_init__(self):
        """Validate that library has correct size and initialize optional fields"""
        assert (
            len(self.tokens) == self.target_size
        ), f"Library has {len(self.tokens)} tokens but target_size is {self.target_size}"

        # Initialize optional fields as empty lists if None
        if self.swapped_out_tokens is None:
            self.swapped_out_tokens = []
        if self.top_excluded_candidates is None:
            self.top_excluded_candidates = []

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "token_set_name": self.token_set_name,
            "target_size": self.target_size,
            "tokens": [token.to_dict() for token in self.tokens],
            "training_corpus": self.training_corpus,
            "tau": self.tau,
            "min_viable_score": self.min_viable_score,
            "construction_iterations": self.construction_iterations,
            "refinement_swaps": self.refinement_swaps,
            "swapped_out_tokens": [
                token.to_dict() for token in self.swapped_out_tokens
            ],
            "top_excluded_candidates": [
                cand.to_dict() for cand in self.top_excluded_candidates
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChordLibrary":
        """Create from dictionary after JSON deserialization"""
        return cls(
            token_set_name=data["token_set_name"],
            target_size=data["target_size"],
            tokens=[
                LibraryToken.from_dict(token_data) for token_data in data["tokens"]
            ],
            training_corpus=data["training_corpus"],
            tau=data["tau"],
            min_viable_score=data["min_viable_score"],
            construction_iterations=data["construction_iterations"],
            refinement_swaps=data["refinement_swaps"],
            swapped_out_tokens=[
                LibraryToken.from_dict(token_data)
                for token_data in data.get("swapped_out_tokens", [])
            ],
            top_excluded_candidates=[
                ScoredCandidate.from_dict(cand_data)
                for cand_data in data.get("top_excluded_candidates", [])
            ],
        )

    def save_to_file(self, file_path: Union[str, Path]) -> None:
        """Save chord library to JSON file"""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_from_file(cls, file_path: Union[str, Path]) -> "ChordLibrary":
        """Load chord library from JSON file"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
