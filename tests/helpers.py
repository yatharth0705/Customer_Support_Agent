from __future__ import annotations

from typing import Any


class FakeGoogleGeminiEmbeddingFunction:
    def __init__(self, model_name: str = "gemini-embedding-001", **_: Any) -> None:
        self.model_name = model_name

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [
            [float(len(text) % 7 + offset) for offset in range(4)]
            for text in input
        ]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "google_gemini"

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "FakeGoogleGeminiEmbeddingFunction":
        return FakeGoogleGeminiEmbeddingFunction(
            model_name=str(config.get("model_name", "gemini-embedding-001"))
        )

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def is_legacy(self) -> bool:
        return False
