"""Find the shared tooling package for commands invoked from scripts/."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[2] / "tools" / "janus_tools")]
