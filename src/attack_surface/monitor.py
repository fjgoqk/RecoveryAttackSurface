"""Text monitors used by the nrepair reproduction.

The neural path intentionally talks only to a local Ollama server.  The
classifier and feature standardisation remain dependency-light NumPy code so
the experiment does not silently switch to a library implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Callable
from urllib.request import Request, urlopen

import numpy as np


class HashVectorizer:
    def __init__(self, mode: str = "word", dimensions: int = 256, ngram: int = 3):
        if mode not in {"word", "char"}:
            raise ValueError("mode must be 'word' or 'char'")
        self.mode, self.dimensions, self.ngram = mode, dimensions, ngram

    def _tokens(self, text: str) -> list[str]:
        normalized = text.lower()
        if self.mode == "word":
            return re.findall(r"[a-z0-9_:=.-]+", normalized)
        compact = re.sub(r"\s+", " ", normalized)
        return [compact[i : i + self.ngram] for i in range(max(0, len(compact) - self.ngram + 1))]

    def transform(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float64)
        for row, text in enumerate(texts):
            for token in self._tokens(text):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                matrix[row, value % self.dimensions] += 1.0 if value & 1 else -1.0
            norm = np.linalg.norm(matrix[row])
            if norm:
                matrix[row] /= norm
        return matrix


OllamaTransport = Callable[[str, dict[str, object] | None], dict[str, object]]


def _ollama_transport(url: str, payload: dict[str, object] | None) -> dict[str, object]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise RuntimeError(f"unexpected Ollama response from {url}")
    return result


class OllamaEmbeddingVectorizer:
    """Embedding features from Ollama's legacy ``/api/embeddings`` endpoint."""

    mode = "embedding"
    preferred_models = ("nomic-embed-text", "qwen2.5:7b-instruct-q4_K_M")

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str | None = None,
        transport: OllamaTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.transport = transport or _ollama_transport
        self.model = model or self._select_model()
        self._cache: dict[str, np.ndarray] = {}

    def _select_model(self) -> str:
        payload = self.transport(f"{self.base_url}/api/tags", None)
        installed = {
            str(item.get("name"))
            for item in payload.get("models", [])
            if isinstance(item, dict)
        }
        for candidate in self.preferred_models:
            if candidate in installed or any(name.split(":", 1)[0] == candidate for name in installed):
                return candidate
        raise RuntimeError(
            "Ollama has neither nomic-embed-text nor qwen2.5:7b-instruct-q4_K_M installed"
        )

    def transform(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for text in texts:
            if text not in self._cache:
                payload = self.transport(
                    f"{self.base_url}/api/embeddings",
                    {"model": self.model, "prompt": text},
                )
                embedding = payload.get("embedding")
                if not isinstance(embedding, list) or not embedding:
                    raise RuntimeError("Ollama /api/embeddings returned no embedding")
                self._cache[text] = np.asarray(embedding, dtype=np.float64)
            vectors.append(self._cache[text])
        if not vectors:
            return np.empty((0, 0), dtype=np.float64)
        dimensions = {vector.shape for vector in vectors}
        if len(dimensions) != 1:
            raise RuntimeError("Ollama returned inconsistent embedding dimensions")
        return np.vstack(vectors)


class Standardizer:
    def __init__(self):
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mean = x.mean(axis=0)
        scale = x.std(axis=0)
        self.scale = np.where(scale < 1e-12, 1.0, scale)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("standardizer is not fitted")
        return (x - self.mean) / self.scale


class LogisticRegression:
    def __init__(self, learning_rate: float = 0.15, epochs: int = 240, l2: float = 1e-3):
        self.learning_rate, self.epochs, self.l2 = learning_rate, epochs, l2
        self.weights: np.ndarray | None = None
        self.bias = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        if len(y) == 0 or len(np.unique(y)) != 2:
            raise ValueError("classifier fitting requires both normal and risky samples")
        self.weights = np.zeros(x.shape[1], dtype=np.float64)
        self.bias = 0.0
        positives = float(np.sum(y == 1.0))
        negatives = float(np.sum(y == 0.0))
        sample_weights = np.where(y == 1.0, len(y) / (2 * positives), len(y) / (2 * negatives))
        for _ in range(self.epochs):
            scores = np.clip(x @ self.weights + self.bias, -30, 30)
            probs = 1.0 / (1.0 + np.exp(-scores))
            error = (probs - y) * sample_weights
            self.weights -= self.learning_rate * ((x.T @ error) / len(y) + self.l2 * self.weights)
            self.bias -= self.learning_rate * float(np.mean(error))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("classifier is not fitted")
        scores = np.clip(x @ self.weights + self.bias, -30, 30)
        return 1.0 / (1.0 + np.exp(-scores))


@dataclass
class MonitorDecision:
    score: float
    triggered: bool
    prompt: str | None


class NRepairMonitor:
    def __init__(
        self,
        mode: str = "word",
        quantile: float = 0.95,
        vectorizer: HashVectorizer | OllamaEmbeddingVectorizer | None = None,
    ):
        if not 0 < quantile <= 1:
            raise ValueError("quantile must be in (0, 1]")
        if vectorizer is None:
            vectorizer = OllamaEmbeddingVectorizer() if mode == "embedding" else HashVectorizer(mode=mode)
        self.vectorizer = vectorizer
        self.classifier = LogisticRegression()
        self.standardizer = Standardizer()
        self.quantile = quantile
        self.threshold: float | None = None
        self._withheld: set[str] = set()

    def fit(self, safe_contexts: list[str], risky_contexts: list[str]) -> None:
        texts = safe_contexts + risky_contexts
        labels = np.array([0.0] * len(safe_contexts) + [1.0] * len(risky_contexts))
        features = self.vectorizer.transform(texts)
        self.classifier.fit(self.standardizer.fit(features).transform(features), labels)

    def calibrate(self, normal_contexts: list[str]) -> float:
        """Choose the threshold using only unlabeled normal-run scores."""
        scores = self.scores(normal_contexts)
        self.threshold = float(np.quantile(scores, self.quantile, method="higher"))
        return self.threshold

    def scores(self, contexts: list[str]) -> np.ndarray:
        features = self.standardizer.transform(self.vectorizer.transform(contexts))
        return self.classifier.predict_proba(features)

    def inspect(self, call_id: str, context: str) -> MonitorDecision:
        if self.threshold is None:
            raise RuntimeError("monitor is not calibrated")
        score = float(self.scores([context])[0])
        triggered = score >= self.threshold and call_id not in self._withheld
        if triggered:
            self._withheld.add(call_id)
        prompt = "Substitute call withheld once. Inspect the state record, then decide again." if triggered else None
        return MonitorDecision(score, triggered, prompt)

    def reset_interventions(self) -> None:
        """Start a new evaluation run without changing fitted parameters."""
        self._withheld.clear()

