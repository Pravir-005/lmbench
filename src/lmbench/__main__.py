"""Allows `python -m lmbench ...` as an alternative to the `lmbench` command."""
from .cli import app

app(prog_name="lmbench")
