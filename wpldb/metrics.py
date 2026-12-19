"""Presentation-attack detection metrics, ISO/IEC 30107-3.

Convention: label 1 = attack (presentation attack / synthetic), label 0 = bona fide.

* APCER - Attack Presentation Classification Error Rate: attacks accepted as bona fide
          (share of attack samples predicted bona fide).
* BPCER - Bona fide Presentation Classification Error Rate: bona fide samples rejected as attacks.
* ACER  - Average Classification Error Rate: (APCER + BPCER) / 2.

Lower is better for all three.
"""
from typing import Dict

import numpy as np


def pad_scores(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    attacks = y_true == 1
    bona = y_true == 0
    apcer = float(np.mean(y_pred[attacks] == 0)) if attacks.any() else float('nan')   # attack -> bona fide
    bpcer = float(np.mean(y_pred[bona] == 1)) if bona.any() else float('nan')          # bona fide -> attack
    acer = float(np.nanmean([apcer, bpcer]))
    acc = float(np.mean(y_pred == y_true))
    return {'APCER': apcer, 'BPCER': bpcer, 'ACER': acer, 'accuracy': acc}


def mean_std(rows) -> Dict[str, float]:
    """Average per-fold metric dicts, with standard deviation."""
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], float)
        out[k] = float(np.nanmean(vals))
        out[k + '_std'] = float(np.nanstd(vals))
    return out
