"""lmbench: benchmark local LLMs on your own hardware."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lmbench-llm")   # the name on PyPI; single source of truth is pyproject.toml
except PackageNotFoundError:               # running from a source tree that was never installed
    __version__ = "0.0.0+unknown"
