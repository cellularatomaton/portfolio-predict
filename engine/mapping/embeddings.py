"""
Embedding utilities and caching for Portfolio Predict.

Provides efficient caching and batch processing for sentence embeddings.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np


class EmbeddingCache:
    """Disk-based cache for sentence embeddings."""

    def __init__(
        self,
        cache_dir: Union[str, Path],
        model_name: str = "all-MiniLM-L6-v2",
    ):
        """Initialize embedding cache.

        Args:
            cache_dir: Directory for cache files
            model_name: Model name (used in cache key)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self._model = None
        self._memory_cache: Dict[str, np.ndarray] = {}

    def _load_model(self):
        """Load sentence transformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        content = f"{self.model_name}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for key."""
        return self.cache_dir / f"{key}.npy"

    def get(self, text: str) -> Optional[np.ndarray]:
        """Get embedding from cache.

        Args:
            text: Text to look up

        Returns:
            Cached embedding or None
        """
        key = self._get_cache_key(text)

        # Check memory cache
        if key in self._memory_cache:
            return self._memory_cache[key]

        # Check disk cache
        cache_path = self._get_cache_path(key)
        if cache_path.exists():
            embedding = np.load(cache_path)
            self._memory_cache[key] = embedding
            return embedding

        return None

    def set(self, text: str, embedding: np.ndarray) -> None:
        """Store embedding in cache.

        Args:
            text: Text key
            embedding: Embedding vector
        """
        key = self._get_cache_key(text)

        # Store in memory
        self._memory_cache[key] = embedding

        # Store on disk
        cache_path = self._get_cache_path(key)
        np.save(cache_path, embedding)

    def get_or_compute(self, text: str) -> np.ndarray:
        """Get embedding from cache or compute it.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        cached = self.get(text)
        if cached is not None:
            return cached

        self._load_model()
        embedding = self._model.encode(text, convert_to_numpy=True)
        self.set(text, embedding)

        return embedding

    def get_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Get embeddings for multiple texts.

        Uses cache where available, computes missing embeddings in batch.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        results = [None] * len(texts)
        to_compute = []
        to_compute_indices = []

        # Check cache for each text
        for i, text in enumerate(texts):
            cached = self.get(text)
            if cached is not None:
                results[i] = cached
            else:
                to_compute.append(text)
                to_compute_indices.append(i)

        # Batch compute missing embeddings
        if to_compute:
            self._load_model()
            computed = self._model.encode(to_compute, convert_to_numpy=True)

            for j, (idx, text) in enumerate(zip(to_compute_indices, to_compute)):
                embedding = computed[j]
                self.set(text, embedding)
                results[idx] = embedding

        return results

    def clear(self) -> int:
        """Clear all cached embeddings.

        Returns:
            Number of entries cleared
        """
        count = 0

        # Clear memory cache
        count += len(self._memory_cache)
        self._memory_cache.clear()

        # Clear disk cache
        for cache_file in self.cache_dir.glob("*.npy"):
            cache_file.unlink()
            count += 1

        return count

    def get_stats(self) -> Dict[str, int]:
        """Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        disk_files = list(self.cache_dir.glob("*.npy"))

        return {
            "memory_entries": len(self._memory_cache),
            "disk_entries": len(disk_files),
            "disk_size_mb": sum(f.stat().st_size for f in disk_files) / (1024 * 1024),
        }


def get_embeddings(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    cache_dir: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Convenience function to get embeddings.

    Args:
        texts: List of texts to embed
        model_name: Sentence transformer model name
        cache_dir: Optional cache directory

    Returns:
        2D array of embeddings (n_texts x embedding_dim)
    """
    if cache_dir:
        cache = EmbeddingCache(cache_dir, model_name)
        embeddings = cache.get_batch(texts)
        return np.array(embeddings)
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        return model.encode(texts, convert_to_numpy=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First vector
        b: Second vector

    Returns:
        Cosine similarity (-1 to 1)
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix.

    Args:
        embeddings: 2D array of embeddings (n_samples x embedding_dim)

    Returns:
        n_samples x n_samples similarity matrix
    """
    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms

    # Compute similarity
    return np.dot(normalized, normalized.T)
