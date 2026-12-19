# Finger-Vein PAD with WP-LDB

Finger-vein presentation-attack detection (PAD) using **Wavelet Packet Local Discriminant Basis
(WP-LDB)** features. One pipeline runs on all three datasets — **IDIAP, PLUS, SCUT** — with
identical steps.

## 1. Data layout (same for every dataset)

Each dataset lives in its own folder with three image classes:

```
data/
├── IDIAP/
│   ├── real/          # bona-fide finger-vein images        (type 1)
│   ├── real_attack/   # genuine presentation attacks        (type 2)
│   └── synthetic/     # GAN / diffusion generated images    (type 3)
├── PLUS/
│   ├── real/  real_attack/  synthetic/
└── SCUT/
    ├── real/  real_attack/  synthetic/
```

The pipeline reads the same three sub-folders from each dataset, so adding or removing a dataset is
just adding or removing a folder.

## 2. How the data moves through the steps

Every run follows the same stages, per dataset:

1. **Discover images.** All files under `real/`, `real_attack/`, `synthetic/` are found
   (searched recursively, any common image format).
2. **Parse subject IDs.** A subject id is read from each filename with a regex, so images of the
   *same person* stay together. Filenames differ by dataset, so one combined regex covers all three:
   `(?:^|PALMAR_|DORSAL_)(\d+)` — matches `070_L_1.png` (IDIAP/SCUT) and
   `PLUS-FV3-Laser_PALMAR_056_...png` (PLUS).
3. **Split into 5 subject-disjoint folds.** The 5 folds are built from subjects, never from single
   images, so a subject never appears in both training and testing. This is the "fifths" the step
   curriculum uses.
4. **For each held-out test fold**, the other 4 folds are the training pool. Features are extracted
   with WP-LDB (**fit on the training images only**), standardised, and classified with k-NN.
5. **Score with ISO/IEC 30107-3 metrics** — APCER, BPCER, ACER — then **average over the 5 folds**.

The test set is **always bona fide vs. real attack** (type 1 vs type 2); only what the model is
*trained* on changes between steps.

## 3. The step curriculum (Task 1)

Using the 5 folds, each experiment trains on a different slice of the data and reports
APCER / BPCER / ACER (%). "Real" = bona fide, "Fake" = real attack, "SynGAN" = synthetic.

| Experiment | Training set | Test set |
|---|---|---|
| **baseline** (Step 0) | 4/5 Real + Fake | 1/5 Real + Fake |
| **step1** | 2/5 Real + Fake | 1/5 Real + Fake |
| **step2** | 1/5 Real + Fake | 1/5 Real + Fake |
| **step3** | 1/5 Real + Fake  +  1/5 Real + SynGAN | 1/5 Real + Fake |
| **step4** | 1/5 Real + Fake  +  3/5 Real + SynGAN | 1/5 Real + Fake |
| **step5** | 4/5 Real + SynGAN (synthetic only) | 1/5 Real + Fake |

The curriculum answers: *as real training data shrinks (step0→step2) and is replaced by synthetic
(step3→step5), how well does the detector still catch real attacks?* Because every step is tested on
real attacks, rising ACER in step3–5 means the synthetic data is a weaker substitute for real
attacks (or, after Task 2 cleaning, that the synthetic has lost its attack-like fingerprint).

## 4. Feature extractor — WP-LDB

This project uses **WP-LDB** (`wpldb`), the Wavelet Packet Local Discriminant Basis extractor. For
each image it runs a wavelet-packet transform, then keeps the sub-bands whose energy best separates
the classes, producing a short fixed-length feature vector of discriminative sub-band log-energies.
It is **supervised** (the basis is fit on the training fold only, never the test fold) and pure
NumPy. Select it with `--extractors wpldb` (the default).

The extractor is the only part that changes per experiment; the rest of the pipeline — folds,
scaling, k-NN, metrics — is identical regardless of extractor.

## 5. Running it

```bash
# install (pure NumPy / scikit-learn / Pillow — nothing dataset-specific)
pip install -e .

# Task 1 step curriculum, all three datasets
python -m fvpad steps \
    --data-root data --datasets PLUS IDIAP SCUT \
    --extractors wpldb \
    --subject-regex "(?:^|PALMAR_|DORSAL_)(\d+)" \
    --output results.csv              # optional: any filename you like; omit to just print

# one dataset at a time (faster to watch)
python -m fvpad steps --data-root data --datasets IDIAP --extractors wpldb
```

`--output` is optional — give it any filename, or leave it out and the table just prints to the
screen. Each row is `dataset, extractor, experiment, APCER_pct, BPCER_pct, ACER_pct, accuracy_pct`
— one block of baseline…step5 per dataset.

## 6. Reading and analysing the results

The metrics follow **ISO/IEC 30107-3**, all in percent:

- **APCER** — attacks wrongly accepted as genuine (a fake got through).
- **BPCER** — genuine samples wrongly rejected as attacks (a real user got blocked).
- **ACER** = (APCER + BPCER) / 2 — overall error. 0% = perfect, 50% = chance.

How to read a step run:
- **Compare every step back to `baseline`.** baseline is the best case (full real attack data).
- **step1 → step2:** ACER rising here shows how much is lost purely from *less* real training data.
- **step3 → step5:** synthetic is mixed in, then takes over. If ACER stays near baseline, synthetic
  is a good substitute for real attacks; if it climbs (especially step5, synthetic-only), the
  synthetic-trained detector cannot recognise real attacks.
- **Before vs after Task 2 cleaning:** re-run the steps on the cleaned data and compare. A large ACER
  rise in step3–5 after cleaning means the GAN fingerprint was successfully removed (the cleaned
  synthetic no longer looks attack-like); little change means the cleaning had no effect.

## 7. Also available
- `python -m fvpad evaluate …` — the simpler two-protocol test (`baseline`, `synthetic`).
- `python -m fvpad analyze …` — Task 3 fingerprint check (frequency-spectrum + autocorrelation,
  PSNR/SSIM): lower fingerprint-strength / autocorrelation-sidelobe after cleaning = traces removed;
  higher PSNR / SSIM = less quality lost.

The WP-LDB feature extractor itself is a standalone library (`wpldb/`); see its own README.
