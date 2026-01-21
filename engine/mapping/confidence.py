"""
Confidence scoring for market-to-sector mappings.

Provides detailed confidence assessment with multiple factors
and human-readable explanations.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class MappingConfidence:
    """Detailed confidence assessment for a mapping."""

    overall_score: float
    component_scores: Dict[str, float]
    factors: Dict[str, Any]
    explanation: str
    warnings: List[str]

    @property
    def is_high_confidence(self) -> bool:
        """Check if mapping is high confidence (>0.7)."""
        return self.overall_score >= 0.7

    @property
    def is_low_confidence(self) -> bool:
        """Check if mapping is low confidence (<0.5)."""
        return self.overall_score < 0.5


class ConfidenceScorer:
    """Scores confidence of market-to-sector mappings."""

    def __init__(
        self,
        embedding_weight: float = 0.6,
        keyword_weight: float = 0.3,
        specificity_weight: float = 0.1,
    ):
        """Initialize confidence scorer.

        Args:
            embedding_weight: Weight for embedding similarity
            keyword_weight: Weight for keyword matching
            specificity_weight: Weight for specificity score
        """
        self.embedding_weight = embedding_weight
        self.keyword_weight = keyword_weight
        self.specificity_weight = specificity_weight

    def score(
        self,
        embedding_similarity: float,
        keyword_matches: List[str],
        total_keywords: int,
        specificity: float,
        second_best_score: Optional[float] = None,
    ) -> MappingConfidence:
        """Compute confidence score for a mapping.

        Args:
            embedding_similarity: Cosine similarity from embeddings (0-1)
            keyword_matches: List of matched keywords
            total_keywords: Total keywords for sector
            specificity: Specificity score (0-1)
            second_best_score: Score of second-best sector (for comparison)

        Returns:
            MappingConfidence with detailed assessment
        """
        # Component scores
        keyword_score = len(keyword_matches) / max(total_keywords, 1)
        keyword_score = min(1.0, keyword_score * 2)  # Scale up, cap at 1

        # Weighted combination
        overall = (
            self.embedding_weight * embedding_similarity +
            self.keyword_weight * keyword_score +
            self.specificity_weight * specificity
        )

        # Normalize
        overall = overall / (self.embedding_weight + self.keyword_weight + self.specificity_weight)

        # Apply penalties/bonuses
        warnings = []
        factors = {
            "keyword_matches": keyword_matches,
            "embedding_similarity": embedding_similarity,
            "specificity": specificity,
        }

        # Margin over second best
        if second_best_score is not None:
            margin = overall - second_best_score
            factors["margin_over_second"] = margin

            if margin < 0.1:
                warnings.append("Close to second-best sector")
                overall *= 0.9  # Penalty for ambiguity

        # Low embedding similarity
        if embedding_similarity < 0.5:
            warnings.append("Low semantic similarity")
            overall *= 0.95

        # No keyword matches
        if not keyword_matches:
            warnings.append("No keyword matches")
            overall *= 0.9

        # Very high confidence - verify
        if overall > 0.9 and not keyword_matches:
            warnings.append("High confidence without keyword support")
            overall = min(overall, 0.85)

        # Generate explanation
        explanation = self._generate_explanation(
            overall,
            embedding_similarity,
            keyword_matches,
            specificity,
            warnings,
        )

        return MappingConfidence(
            overall_score=min(1.0, max(0.0, overall)),
            component_scores={
                "embedding": embedding_similarity,
                "keyword": keyword_score,
                "specificity": specificity,
            },
            factors=factors,
            explanation=explanation,
            warnings=warnings,
        )

    def _generate_explanation(
        self,
        overall: float,
        embedding: float,
        keywords: List[str],
        specificity: float,
        warnings: List[str],
    ) -> str:
        """Generate human-readable explanation."""
        parts = []

        # Confidence level
        if overall >= 0.8:
            parts.append("High confidence mapping")
        elif overall >= 0.6:
            parts.append("Moderate confidence mapping")
        elif overall >= 0.4:
            parts.append("Low confidence mapping")
        else:
            parts.append("Very low confidence - review manually")

        # Key factors
        if keywords:
            parts.append(f"Matched {len(keywords)} keywords: {', '.join(keywords[:3])}")

        if embedding >= 0.7:
            parts.append("Strong semantic similarity")
        elif embedding < 0.4:
            parts.append("Weak semantic similarity")

        if specificity >= 0.7:
            parts.append("Highly specific to sector")
        elif specificity < 0.4:
            parts.append("May relate to multiple sectors")

        # Warnings
        if warnings:
            parts.append(f"Note: {'; '.join(warnings)}")

        return ". ".join(parts)

    def aggregate_confidence(
        self,
        confidences: List[MappingConfidence],
    ) -> Dict[str, Any]:
        """Compute aggregate statistics for multiple mappings.

        Args:
            confidences: List of MappingConfidence objects

        Returns:
            Dictionary with aggregate statistics
        """
        if not confidences:
            return {}

        scores = [c.overall_score for c in confidences]

        return {
            "mean_confidence": sum(scores) / len(scores),
            "min_confidence": min(scores),
            "max_confidence": max(scores),
            "high_confidence_count": sum(1 for c in confidences if c.is_high_confidence),
            "low_confidence_count": sum(1 for c in confidences if c.is_low_confidence),
            "total_count": len(confidences),
            "all_warnings": list(set(w for c in confidences for w in c.warnings)),
        }


def calibrate_confidence(
    predictions: List[float],
    actuals: List[float],
) -> Dict[str, float]:
    """Calibrate confidence scores against actual accuracy.

    Args:
        predictions: Predicted confidence scores
        actuals: Actual accuracy (0 or 1 for correct/incorrect)

    Returns:
        Dictionary with calibration metrics
    """
    import numpy as np

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    # Group by confidence buckets
    buckets = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]

    calibration = {}
    for low, high in buckets:
        mask = (predictions >= low) & (predictions < high)
        if mask.sum() > 0:
            mean_confidence = predictions[mask].mean()
            mean_accuracy = actuals[mask].mean()
            calibration[f"{low:.1f}-{high:.1f}"] = {
                "mean_confidence": float(mean_confidence),
                "mean_accuracy": float(mean_accuracy),
                "count": int(mask.sum()),
            }

    # Overall calibration error
    errors = []
    for bucket_data in calibration.values():
        error = abs(bucket_data["mean_confidence"] - bucket_data["mean_accuracy"])
        errors.append(error)

    calibration["mean_calibration_error"] = float(np.mean(errors)) if errors else 0

    return calibration
