"""
NLP mapping module for Portfolio Predict.

Provides automatic mapping between Polymarket prediction markets
and portfolio sectors using sentence transformers.
"""

from engine.mapping.nlp_mapper import NLPMapper, MappingResult
from engine.mapping.embeddings import EmbeddingCache, get_embeddings
from engine.mapping.confidence import ConfidenceScorer, MappingConfidence

__all__ = [
    "NLPMapper",
    "MappingResult",
    "EmbeddingCache",
    "get_embeddings",
    "ConfidenceScorer",
    "MappingConfidence",
]
