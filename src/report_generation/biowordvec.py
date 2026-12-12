"""BioWordVec embeddings -> embedding matrix for the report decoder.

BioWordVec (200-d, fastText-based, trained on PubMed + MIMIC-III) is downloaded
separately (file: BioWordVec_PubMed_MIMICIII_d200.vec.bin). Without the file this
module falls back to random init so the pipeline still runs, but the fallback
should not be described as BioWordVec in any results.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .vocab import Vocab


def build_embedding_matrix(vocab: Vocab, bin_path: Optional[str | Path] = None, dim: int = 200,
                           seed: int = 42) -> tuple[np.ndarray, float]:
    """Returns (matrix [V x dim], fraction of vocab found in BioWordVec)."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(0, 0.1, size=(len(vocab), dim)).astype(np.float32)
    mat[0] = 0.0  # <pad>
    if bin_path is None or not Path(bin_path).exists():
        print("[biowordvec] file not found -> using RANDOM embeddings (not BioWordVec)")
        return mat, 0.0
    from gensim.models import KeyedVectors
    kv = KeyedVectors.load_word2vec_format(str(bin_path), binary=True)
    dim = kv.vector_size
    if mat.shape[1] != dim:
        mat = rng.normal(0, 0.1, size=(len(vocab), dim)).astype(np.float32)
        mat[0] = 0.0
    hit = 0
    for tok, i in vocab.stoi.items():
        if tok in kv:
            mat[i] = kv[tok]
            hit += 1
    return mat, hit / len(vocab)
