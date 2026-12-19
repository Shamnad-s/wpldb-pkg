import numpy as np
from PIL import Image
from wpldb.pad import discover, evaluate, cross_validate, pad_scores, subject_folds


def _make_dataset(root):
    rng = np.random.default_rng(0)
    def save(folder, kind):
        d = root / "DS" / folder
        d.mkdir(parents=True)
        for s in range(1, 11):
            for r in range(3):
                img = rng.integers(60, 180, (48, 40), dtype=np.uint8)
                if kind == "attack":
                    img[::2] = np.clip(img[::2] + 40, 0, 255)
                if kind == "syn":
                    img[:, ::2] = np.clip(img[:, ::2] + 40, 0, 255)
                Image.fromarray(img).save(d / f"{s:03d}_{r}.png")
    save("real", "real"); save("real_attack", "attack"); save("synthetic", "syn")


def test_metrics_basic():
    m = pad_scores(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0]))
    assert m["BPCER"] == 0.5 and m["APCER"] == 0.5 and m["ACER"] == 0.5


def test_subject_folds_disjoint():
    folds = subject_folds([str(i) for i in range(10)], 5, seed=0)
    allsub = sorted(s for f in folds for s in f)
    assert len(folds) == 5 and len(allsub) == len(set(allsub)) == 10


def test_evaluate_runs(tmp_path):
    _make_dataset(tmp_path)
    found = discover(str(tmp_path), ["DS"])
    rows = evaluate(found, protocols=("baseline", "synthetic"), k=3, n_folds=4)
    assert len(rows) == 2
    for r in rows:
        assert 0.0 <= r["ACER"] <= 1.0 and set(r) >= {"APCER", "BPCER", "ACER", "accuracy"}


def test_cross_validate_single(tmp_path):
    _make_dataset(tmp_path)
    found = discover(str(tmp_path), ["DS"])
    m, nfolds = cross_validate(found["DS"], "baseline", k=3, n_folds=4)
    assert nfolds == 4 and np.isfinite(m["ACER"])


def test_steps_runs(tmp_path):
    _make_dataset(tmp_path)
    from wpldb.pad import discover, evaluate_steps, STEPS
    found = discover(str(tmp_path), ["DS"])
    rows = evaluate_steps(found, k=3, n_folds=5)
    seen = {r["experiment"] for r in rows}
    assert set(STEPS) <= seen
    assert all(0.0 <= r["ACER_pct"] <= 100.0 for r in rows)
