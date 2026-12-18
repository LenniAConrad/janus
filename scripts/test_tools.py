"""Keep the documented scripts-directory unittest discovery command working."""

from pathlib import Path
from unittest import TestLoader


def load_tests(loader, standard_tests, pattern):
    """Discover the relocated suite under its own root."""
    tests = Path(__file__).resolve().parents[1] / "tools" / "tests"
    return TestLoader().discover(str(tests), pattern or "test_*.py")
