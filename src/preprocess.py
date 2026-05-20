"""Vietnamese specific preprocessing for PhoBERT.

The corpus README documents that acronyms such as `:)`, `<3`, `c#` and so on have already
been substituted with letter strings, so we do not run an acronym pass here.
What PhoBERT still needs is Vietnamese word segmentation, where compound words are
joined with underscore, because PhoBERT's vocabulary was learned on segmented
text. Skipping this step typically costs one to three F1 points.
"""

from __future__ import annotations

import re
import warnings
from typing import Iterable

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, trim, collapse internal whitespace."""
    return _WS.sub(" ", text.strip().lower())


def _load_segmenter():
    """Return a callable from string to string that performs Vietnamese word segmentation.

    The default is ``pyvi.ViTokenizer.tokenize``, which is pure Python. If pyvi is
    unavailable, return an identity function and emit a one time warning. PhoBERT
    still runs in that case, just less accurately.
    """
    try:
        from pyvi import ViTokenizer  # type: ignore
        return ViTokenizer.tokenize
    except ImportError:  # pragma: no cover
        warnings.warn(
            "pyvi not installed, falling back to no word segmentation. "
            "PhoBERT scores will be lower. Run `pip install pyvi==0.1.1`.",
            stacklevel=2,
        )
        return lambda x: x


_segment = None


def segment(text: str) -> str:
    """Apply Vietnamese word segmentation. Lazy loaded."""
    global _segment
    if _segment is None:
        _segment = _load_segmenter()
    return _segment(text)


def preprocess_texts(texts: Iterable[str]) -> list[str]:
    """Run normalize and segment over an iterable of raw sentences."""
    return [segment(normalize(t)) for t in texts]
