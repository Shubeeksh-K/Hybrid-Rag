"""Where the project keeps its files, so no other module builds a path by hand."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"                     # the downloaded lecture notes (never committed)
PROCESSED = ROOT / "data/processed"         # everything we derive from the notes (never committed)
BENCHMARK = ROOT / "data/benchmark"         # questions, reference answers and derivations
PARSED_NOTES = PROCESSED / "date_qft.json"  # the notes after parsing


def chunk_file(strategy: str) -> Path:
    """The saved chunks of one chunking method, for example `chunks_recursive.jsonl`."""
    return PROCESSED / f"chunks_{strategy}.jsonl"


def description_file(strategy: str) -> Path:
    """The saved plain-language chunk descriptions for one chunking method."""
    return PROCESSED / f"enrich_{strategy}.json"
