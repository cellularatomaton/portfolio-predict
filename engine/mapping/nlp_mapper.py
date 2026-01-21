"""
NLP-based mapping from Polymarket markets to sectors.

Uses sentence transformers for semantic similarity matching
with keyword boosting for financial terms.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MappingResult:
    """Result of market-to-sector mapping."""

    market_id: str
    market_title: str
    mapped_sector: str
    confidence: float
    similarity_scores: Dict[str, float]
    keyword_matches: List[str]
    explanation: str


class NLPMapper:
    """Maps Polymarket markets to portfolio sectors using NLP."""

    # Default sector keywords for boosting
    SECTOR_KEYWORDS = {
        "energy": [
            "oil", "gas", "energy", "petroleum", "opec", "drilling",
            "crude", "fuel", "solar", "wind", "renewable", "coal",
        ],
        "financials": [
            "bank", "banking", "fed", "federal reserve", "interest rate",
            "inflation", "gdp", "treasury", "bonds", "credit", "lending",
            "financial", "economy", "recession", "monetary",
        ],
        "technology": [
            "tech", "technology", "ai", "artificial intelligence", "software",
            "semiconductor", "chip", "computing", "internet", "digital",
            "crypto", "bitcoin", "blockchain",
        ],
        "healthcare": [
            "health", "healthcare", "drug", "pharmaceutical", "fda",
            "vaccine", "medical", "biotech", "hospital", "insurance",
        ],
        "consumer_discretionary": [
            "retail", "consumer", "shopping", "travel", "leisure",
            "entertainment", "automotive", "housing", "real estate",
        ],
        "industrials": [
            "manufacturing", "industrial", "infrastructure", "construction",
            "transport", "logistics", "aerospace", "defense",
        ],
        "utilities": [
            "utility", "utilities", "electric", "power", "water", "grid",
        ],
        "materials": [
            "materials", "mining", "metals", "steel", "copper", "gold",
            "silver", "commodities", "chemicals",
        ],
        "communication_services": [
            "media", "telecom", "communication", "streaming", "social",
            "advertising",
        ],
        "equity_us": [
            "stock market", "s&p", "dow", "nasdaq", "equities", "stocks",
            "market crash", "bull market", "bear market",
        ],
        "fixed_income": [
            "bonds", "treasury", "yield", "debt", "credit", "fixed income",
        ],
    }

    # Sector descriptions for embedding
    SECTOR_DESCRIPTIONS = {
        "energy": "Energy sector including oil, gas, renewable energy companies",
        "financials": "Financial services including banks, insurance, investment management",
        "technology": "Technology sector including software, hardware, semiconductors, AI",
        "healthcare": "Healthcare including pharmaceuticals, biotech, medical devices, hospitals",
        "consumer_discretionary": "Consumer discretionary goods and services, retail, travel",
        "industrials": "Industrial companies, manufacturing, aerospace, defense",
        "utilities": "Utility companies providing electricity, gas, water services",
        "materials": "Materials sector including mining, chemicals, metals",
        "communication_services": "Media, entertainment, telecommunications companies",
        "equity_us": "US equity markets, stock indices, overall market direction",
        "fixed_income": "Bonds, treasuries, credit markets, interest rate sensitive",
        "equity_intl": "International equity markets, emerging markets",
        "alternatives": "Alternative investments including commodities, real estate",
    }

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        keyword_weight: float = 0.3,
        embedding_weight: float = 0.6,
        specificity_weight: float = 0.1,
    ):
        """Initialize NLP mapper.

        Args:
            model_name: Sentence transformer model name
            keyword_weight: Weight for keyword matching
            embedding_weight: Weight for embedding similarity
            specificity_weight: Weight for specificity score
        """
        self.model_name = model_name
        self.keyword_weight = keyword_weight
        self.embedding_weight = embedding_weight
        self.specificity_weight = specificity_weight

        self._model = None
        self._sector_embeddings: Optional[Dict[str, np.ndarray]] = None

    def _load_model(self):
        """Load sentence transformer model lazily."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

    def _compute_sector_embeddings(self) -> Dict[str, np.ndarray]:
        """Compute embeddings for sector descriptions."""
        if self._sector_embeddings is not None:
            return self._sector_embeddings

        self._load_model()

        self._sector_embeddings = {}
        for sector, description in self.SECTOR_DESCRIPTIONS.items():
            embedding = self._model.encode(description, convert_to_numpy=True)
            self._sector_embeddings[sector] = embedding

        return self._sector_embeddings

    def map_market(
        self,
        market_id: str,
        title: str,
        description: Optional[str] = None,
        sectors: Optional[List[str]] = None,
    ) -> MappingResult:
        """Map a market to the most relevant sector.

        Args:
            market_id: Market identifier
            title: Market title/question
            description: Optional market description
            sectors: Optional list of sectors to consider

        Returns:
            MappingResult with mapping and confidence
        """
        # Text to analyze
        text = title
        if description:
            text = f"{title}. {description}"

        text_lower = text.lower()

        # Sectors to consider
        if sectors is None:
            sectors = list(self.SECTOR_DESCRIPTIONS.keys())

        # Compute scores for each sector
        scores = {}
        keyword_matches_by_sector = {}

        for sector in sectors:
            # Keyword matching
            keywords = self.SECTOR_KEYWORDS.get(sector, [])
            matches = [kw for kw in keywords if kw in text_lower]
            keyword_score = len(matches) / max(len(keywords), 1)
            keyword_matches_by_sector[sector] = matches

            # Embedding similarity
            embedding_score = self._compute_embedding_similarity(text, sector)

            # Specificity score (how specific is the text to this sector)
            specificity_score = self._compute_specificity(text_lower, sector, sectors)

            # Combine scores
            total_score = (
                self.keyword_weight * keyword_score +
                self.embedding_weight * embedding_score +
                self.specificity_weight * specificity_score
            )

            scores[sector] = {
                "total": total_score,
                "keyword": keyword_score,
                "embedding": embedding_score,
                "specificity": specificity_score,
            }

        # Find best sector
        best_sector = max(scores.keys(), key=lambda s: scores[s]["total"])
        confidence = scores[best_sector]["total"]

        # Normalize confidence to 0-1
        max_possible = self.keyword_weight + self.embedding_weight + self.specificity_weight
        confidence = min(1.0, confidence / max_possible)

        # Generate explanation
        explanation = self._generate_explanation(
            best_sector,
            scores[best_sector],
            keyword_matches_by_sector[best_sector],
        )

        return MappingResult(
            market_id=market_id,
            market_title=title,
            mapped_sector=best_sector,
            confidence=confidence,
            similarity_scores={s: scores[s]["total"] for s in scores},
            keyword_matches=keyword_matches_by_sector[best_sector],
            explanation=explanation,
        )

    def _compute_embedding_similarity(self, text: str, sector: str) -> float:
        """Compute embedding similarity between text and sector."""
        self._load_model()
        sector_embeddings = self._compute_sector_embeddings()

        if sector not in sector_embeddings:
            return 0.0

        text_embedding = self._model.encode(text, convert_to_numpy=True)
        sector_embedding = sector_embeddings[sector]

        # Cosine similarity
        similarity = np.dot(text_embedding, sector_embedding) / (
            np.linalg.norm(text_embedding) * np.linalg.norm(sector_embedding)
        )

        # Scale to 0-1
        return float((similarity + 1) / 2)

    def _compute_specificity(
        self, text: str, sector: str, all_sectors: List[str]
    ) -> float:
        """Compute how specific the text is to this sector vs others."""
        sector_keywords = set(self.SECTOR_KEYWORDS.get(sector, []))
        other_keywords = set()

        for other in all_sectors:
            if other != sector:
                other_keywords.update(self.SECTOR_KEYWORDS.get(other, []))

        # Count matches
        sector_matches = sum(1 for kw in sector_keywords if kw in text)
        other_matches = sum(1 for kw in other_keywords if kw in text)

        if sector_matches + other_matches == 0:
            return 0.5  # Neutral

        # Ratio of sector matches to total
        return sector_matches / (sector_matches + other_matches)

    def _generate_explanation(
        self, sector: str, scores: Dict[str, float], keywords: List[str]
    ) -> str:
        """Generate human-readable explanation for mapping."""
        parts = []

        if keywords:
            parts.append(f"Keywords matched: {', '.join(keywords[:5])}")

        parts.append(f"Embedding similarity: {scores['embedding']:.2f}")

        if scores["specificity"] > 0.6:
            parts.append("High specificity to sector")
        elif scores["specificity"] < 0.4:
            parts.append("May relate to multiple sectors")

        return "; ".join(parts)

    def map_markets_batch(
        self,
        markets: List[Dict[str, Any]],
        min_confidence: float = 0.5,
    ) -> List[MappingResult]:
        """Map multiple markets to sectors.

        Args:
            markets: List of market dicts with 'market_id', 'title', 'description'
            min_confidence: Minimum confidence threshold

        Returns:
            List of MappingResults (only those above threshold)
        """
        results = []

        for market in markets:
            result = self.map_market(
                market_id=market.get("market_id", ""),
                title=market.get("title", ""),
                description=market.get("description"),
            )

            if result.confidence >= min_confidence:
                results.append(result)

        return results

    def get_sector_relevance(
        self, text: str
    ) -> Dict[str, float]:
        """Get relevance scores for all sectors.

        Args:
            text: Text to analyze

        Returns:
            Dictionary mapping sector to relevance score
        """
        sectors = list(self.SECTOR_DESCRIPTIONS.keys())
        result = self.map_market("_temp", text, sectors=sectors)
        return result.similarity_scores
