"""Resolve old result paths after archiving, without cluttering results with symlinks."""
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def resolve_result(path):
    path = Path(path)
    if path.exists():
        return path.resolve()
    for category in ('runs', 'suites_and_diagnostics'):
        candidate = RESULTS / 'archive' / category / path.name
        if candidate.exists():
            return candidate.resolve()
    return path.resolve()
