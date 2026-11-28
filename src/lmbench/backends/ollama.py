from __future__ import annotations

import json
import time

import httpx

from .base import NS, GenerationResult, ModelInfo, BackendError

DEFAULT_URL = "http://localhost:11434"


class OllamaBackend:
    def __init__(self, base_url: str = DEFAULT_URL, *, timeout: float = 600.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        # `transport` lets tests inject httpx.MockTransport (no real server needed).
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    # ---- discovery -------------------------------------------------------
    def list_models(self) -> list[ModelInfo]:
        data = self._get("/api/tags")
        out = []
        for m in data.get("models", []):
            d = m.get("details") or {}
            out.append(ModelInfo(
                name=m["name"],
                size_bytes=m.get("size"),
                parameter_size=d.get("parameter_size"),
                quantization=d.get("quantization_level"),
                family=d.get("family"),
            ))
        return out

    def version(self) -> str | None:
        try:
            return self._get("/api/version").get("version")
        except BackendError:
            return None

    def running(self) -> list[dict]:
        """Models currently loaded (includes size and size_vram). Used on Day 2."""
        return self._get("/api/ps").get("models", [])

    # ---- generation ------------------------------------------------------
    def generate(self, model: str, prompt: str, *, num_ctx: int | None = None,
                num_predict: int = 128, seed: int = 42,
                temperature: float = 0.0, think: bool | None = None) -> GenerationResult:
        options: dict = {"temperature": temperature, "seed": seed, "num_predict": num_predict}
        if num_ctx:
            options["num_ctx"] = num_ctx
        payload = {"model": model, "prompt": prompt, "stream": True, "options": options}
        if think is not None:
            payload["think"]=think 
            
        text_parts: list[str] = []
        final: dict = {}
        ttft: float | None = None
        start = time.perf_counter()
        try:
            with self._client.stream("POST", "/api/generate", json=payload) as r:
                if r.status_code != 200:
                    r.read()
                    raise BackendError(f"Ollama returned {r.status_code}: {r.text[:200]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise BackendError(chunk["error"])
                    piece = chunk.get("response") or chunk.get("thinking") or ""
                    if piece and ttft is None:
                        ttft = time.perf_counter() - start
                    if chunk.get("response"):
                        text_parts.append(chunk["response"])
                    if chunk.get("done"):
                        final = chunk
        except httpx.ConnectError as e:
            raise BackendError("Cannot reach Ollama. Is it running? (try: ollama serve)") from e
        except httpx.HTTPError as e:
            raise BackendError(f"HTTP error talking to Ollama: {e}") from e

        if not final:
            raise BackendError("Stream ended without a final 'done' message.")
        return GenerationResult(
            model=model,
            text="".join(text_parts),
            prompt_tokens=final.get("prompt_eval_count", 0),
            output_tokens=final.get("eval_count", 0),
            total_s=final.get("total_duration", 0) / NS,
            load_s=final.get("load_duration", 0) / NS,
            prompt_eval_s=final.get("prompt_eval_duration", 0) / NS,
            eval_s=final.get("eval_duration", 0) / NS,
            ttft_s=ttft,
            done_reason=final.get("done_reason"),
        )

    def unload(self, model: str) -> None:
        """Ask Ollama to evict the model from memory (keep_alive = 0)."""
        self._post("/api/generate", {"model": model, "keep_alive": 0})

    # ---- helpers ---------------------------------------------------------
    def _get(self, path: str) -> dict:
        try:
            r = self._client.get(path)
            r.raise_for_status()
            return r.json()
        except httpx.ConnectError as e:
            raise BackendError("Cannot reach Ollama. Is it running? (try: ollama serve)") from e
        except httpx.HTTPError as e:
            raise BackendError(f"HTTP error talking to Ollama: {e}") from e

    def _post(self, path: str, payload: dict) -> dict:
        try:
            r = self._client.post(path, json=payload)
            r.raise_for_status()
            return r.json()
        except httpx.ConnectError as e:
            raise BackendError("Cannot reach Ollama. Is it running? (try: ollama serve)") from e
        except httpx.HTTPError as e:
            raise BackendError(f"HTTP error talking to Ollama: {e}") from e