from __future__ import annotations

import json
import time

import httpx

from .base import NS, BackendError, GenerationResult, ModelInfo

DEFAULT_URL = "http://localhost:11434"

def _norm(name: str) -> str:
    """'qwen2.5' and 'qwen2.5:latest' are the same model."""
    return name if ":" in name else f"{name}:latest"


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

    def unload(self, model: str, *, wait_s: float = 15.0) -> None:
        """Evict the model from memory (keep_alive = 0) and wait until Ollama reports it gone.

        Ollama unloads asynchronously. Without waiting, the next measurement would take its
        VRAM baseline while the old model still occupies the GPU, and report about 0 GB.
        """
        self._post("/api/generate", {"model": model, "keep_alive": 0})
        target = _norm(model)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            still_loaded = any(target in {_norm(m[k]) for k in ("name", "model") if m.get(k)}
                               for m in self.running())
            if not still_loaded:
                time.sleep(0.3)          # give the driver a moment to release the memory
                return
            time.sleep(0.2)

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
