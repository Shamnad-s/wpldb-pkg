"""Dataset discovery, image loading and subject-disjoint folds for finger-vein PAD.

Expected layout (you create it):

    data/
      PLUS/   real/  real_attack/  synthetic/
      IDIAP/  real/  real_attack/  synthetic/
      SCUT/   real/  real_attack/  synthetic/

* real          - bona fide finger-vein scans
* real_attack   - genuine presentation attacks (physical artefacts presented to the sensor)
* synthetic     - GAN / diffusion generated attacks

Any common image type is accepted. Subject identity is parsed from the file name (so folds can
be split by subject, never leaking a person across train and test); set the regex to match your
naming with --subject-regex.
"""
import os
import re
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image

CATEGORIES = ('real', 'real_attack', 'synthetic')
IMAGE_EXT = ('.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff', '.pgm')
DEFAULT_SUBJECT_REGEX = r'^(\d+)'       # leading digits of the file name = subject id


def list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    out = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in IMAGE_EXT:
                out.append(os.path.join(root, f))
    return out


def discover(data_root: str, datasets: Sequence[str]) -> Dict[str, Dict[str, List[str]]]:
    """{dataset: {category: [paths]}} for the requested datasets."""
    found = {}
    for ds in datasets:
        base = os.path.join(data_root, ds)
        cats = {c: list_images(os.path.join(base, c)) for c in CATEGORIES}
        if not any(cats.values()):
            raise SystemExit(f'no images under {base} (expected sub-folders {CATEGORIES})')
        found[ds] = cats
    return found


def subject_of(path: str, regex: str = DEFAULT_SUBJECT_REGEX) -> str:
    """Subject id parsed from the file name; falls back to the whole stem if the regex misses."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(regex, stem)
    return m.group(1) if m else stem


def load_gray(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert('L'), dtype=float)


def subject_folds(subjects: Sequence[str], n_folds: int, seed: int = 0) -> List[np.ndarray]:
    """Split the UNIQUE subjects into n_folds groups (so a subject stays within one fold)."""
    uniq = sorted(set(subjects))
    if len(uniq) < n_folds:
        raise SystemExit(f'only {len(uniq)} subjects found but n_folds={n_folds}; '
                         'add more subjects or lower --folds (check --subject-regex)')
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq)
    return [np.array(sorted(g)) for g in np.array_split(order, n_folds)]
