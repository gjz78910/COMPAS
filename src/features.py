"""Problem features: embeddings + scalar features for the router."""

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ProblemFeatures:
    """Features extracted from a code generation problem."""
    problem_id: str
    embedding: np.ndarray       # dense vector from embedding model
    scalar_features: dict       # named scalar features
    combined: np.ndarray = None # embedding + scalars concatenated

    def __post_init__(self):
        scalars = np.array(list(self.scalar_features.values()), dtype=np.float32)
        self.combined = np.concatenate([self.embedding, scalars])


def extract_scalar_features(prompt: str, signature: str) -> dict:
    """Extract cheap scalar features from a problem."""
    return {
        "num_chars": len(prompt),
        "num_lines_prompt": prompt.count("\n") + 1,
        "num_lines_signature": signature.count("\n") + 1,
        "num_words": len(prompt.split()),
        "has_recursion_keyword": int(bool(re.search(
            r"\b(recurs|tree|travers|dfs|bfs)\b", prompt, re.IGNORECASE
        ))),
        "has_sort_keyword": int(bool(re.search(
            r"\b(sort|order|rank|arrang)\b", prompt, re.IGNORECASE
        ))),
        "has_string_keyword": int(bool(re.search(
            r"\b(string|strings|substr|regex|pattern|char)\b", prompt, re.IGNORECASE
        ))),
        "has_list_keyword": int(bool(re.search(
            r"\b(list|array|sequence|element)\b", prompt, re.IGNORECASE
        ))),
        "has_math_keyword": int(bool(re.search(
            r"\b(math|prime|factorial|fibonacci|sum|product|gcd|lcm)\b", prompt, re.IGNORECASE
        ))),
        "num_params": signature.count(",") + 1 if "(" in signature else 0,
    }


_EMBED_CACHE_DIR = Path(os.environ.get("COMPAS_EMBED_CACHE_DIR", "results/embedding_cache"))


def _embed_cache_path(model_name: str, text: str) -> Path:
    """Return the .npy path for a given model + text, keyed by SHA-256."""
    key = hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()
    safe_model = model_name.replace("/", "_")
    return _EMBED_CACHE_DIR / safe_model / f"{key}.npy"


class EmbeddingModel:
    """Wrapper for computing problem embeddings.

    Results are cached to disk (results/embedding_cache/ by default) so that
    multiple concurrent processes share the computed vectors without each loading
    the 0.6B model into RAM.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: str | None = None):
        self.model_name = model_name
        self.device = device or os.environ.get("COMPAS_EMBED_DEVICE", "").strip() or None
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            kwargs = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
            if self.device:
                print(f"[INFO] Embedding model device: {self.device}")

    def embed(self, text: str) -> np.ndarray:
        cache_path = _embed_cache_path(self.model_name, text)
        if cache_path.exists():
            return np.load(cache_path)
        # Use a lock file so concurrent processes don't all compute the same embedding.
        lock_path = cache_path.with_suffix(".lock")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import fcntl
            with open(lock_path, "w") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                # Re-check after acquiring lock — another process may have written it.
                if cache_path.exists():
                    return np.load(cache_path)
                self._load()
                vec = self._model.encode(text, normalize_embeddings=True)
                np.save(cache_path, vec)
        except ImportError:
            # fcntl unavailable (Windows) — fall back to no-lock path
            self._load()
            vec = self._model.encode(text, normalize_embeddings=True)
            np.save(cache_path, vec)
        finally:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        return np.load(cache_path)

    def embed_problem(self, prompt: str, signature: str, dataset: str = "MBPP") -> np.ndarray:
        """Embed a problem using the format from the protocol."""
        text = f"[DATASET]={dataset}\n[SIGNATURE]={signature}\n[PROBLEM]={prompt}"
        return self.embed(text)


def extract_features(
    problem_id: str,
    prompt: str,
    signature: str,
    dataset: str = "MBPP",
    embedding_model: EmbeddingModel = None,
) -> ProblemFeatures:
    """Extract all features for a problem."""
    if embedding_model is None:
        embedding_model = EmbeddingModel()

    embedding = embedding_model.embed_problem(prompt, signature, dataset)
    scalars = extract_scalar_features(prompt, signature)

    return ProblemFeatures(
        problem_id=problem_id,
        embedding=embedding,
        scalar_features=scalars,
    )
