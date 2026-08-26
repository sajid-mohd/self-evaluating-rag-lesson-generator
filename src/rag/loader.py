"""
Document loader module.

Reads knowledge reference documents from the reference/ directory
and prepares them for chunking and vector storage.
"""

from pathlib import Path
from typing import List, Dict, Optional

DEFAULT_REFERENCE_DIR = Path(__file__).parent.parent.parent / "reference"


def load_document(file_path: Path | str) -> Dict[str, str]:
    """Load a single text/markdown document from disk."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Reference file not found: {path}")

    text = path.read_text(encoding="utf-8")
    return {
        "source": str(path),
        "filename": path.name,
        "text": text,
    }


def load_all_reference_documents(
    reference_dir: Optional[Path | str] = None,
) -> List[Dict[str, str]]:
    """
    Load all markdown (.md) and text (.txt) files from the reference directory.
    """
    ref_dir = Path(reference_dir) if reference_dir else DEFAULT_REFERENCE_DIR
    if not ref_dir.exists():
        return []

    documents = []
    for ext in ("*.md", "*.txt"):
        for path in sorted(ref_dir.glob(ext)):
            documents.append(load_document(path))

    return documents
