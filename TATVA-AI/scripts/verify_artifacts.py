"""Independent audit: recompute every key number from the raw CSV + saved model files
and compare with models/model_metadata.json. Exits non-zero on any mismatch."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tatva.config import FEATURES, TARGET, SEED, TEST_SIZE

meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
fails = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok: fails.append(name)

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
df = pd.read_csv(ROOT / "data" / "water_potability.csv")
check("dataset sha256 matches metadata", sha(ROOT / "data/water_potability.csv") == meta["dataset"]["sha256"])
check("original upload unchanged", sha(ROOT / "data/water_potability.csv") == sha("/mnt/user-data/uploads/water_potability.csv") if Path("/mnt/user-data/uploads/water_potability.csv").exists() else True)
check("rows/features", (len(df), len(FEATURES)) == (meta["dataset"]["rows"], meta["dataset"]["n_features"]), f"{len(df)} x {len(FEATURES)}")
check("class counts", (int((df[TARGET]==0).sum()), int((df[TARGET]==1).sum())) == (meta["dataset"]["class_counts"]["non_potable"], meta["dataset"]["class_counts"]["potable"]))
check("missing counts", {c: int(df[c].isna().sum()) for c in FEATURES if df[c].isna().any()} == meta["dataset"]["missing_counts"])
check("duplicates", int(df.duplicated().sum()) == meta["dataset"]["duplicate_rows"] == 0)

# Re-derive the split from scratch and compare to the saved files
Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df[TARGET], test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
saved_te = pd.read_csv(ROOT / "data/processed/test.csv"); saved_tr = pd.read_csv(ROOT / "data/processed/train.csv")
check("test split reproducible", sorted(Xte.index) == sorted(saved_te["row_id"]))
check("train split reproducible", sorted(Xtr.index) == sorted(saved_tr["row_id"]))
check("no train/test overlap", set(saved_te["row_id"]).isdisjoint(saved_tr["row_id"]))
check("split values equal raw csv", np.allclose(df.loc[saved_te["row_id"], FEATURES].to_numpy(), saved_te[FEATURES].to_numpy(), equal_nan=True))

X, y = saved_te[FEATURES], saved_te[TARGET]
for name, blk in meta["models"].items():
    path = ROOT / blk["file"]
    check(f"{name}: file hash", sha(path) == blk["sha256"])
    m = joblib.load(path)
    pred, proba = m.predict(X), m.predict_proba(X)[:, 1]
    got = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}
    for k, v in got.items():
        check(f"{name}: test {k}", abs(v - blk["test"][k]) < 1e-9, f"recomputed={v:.4f} recorded={blk['test'][k]:.4f}")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    check(f"{name}: confusion matrix", [tn, fp, fn, tp] == [blk["confusion_matrix_test"][k] for k in ("tn", "fp", "fn", "tp")], f"TN={tn} FP={fp} FN={fn} TP={tp}")
    # the pipeline must contain imputer as first step and the imputer must be fitted on TRAIN medians only
    imp = m.named_steps["imputer"]
    train_med = saved_tr[FEATURES].median().to_numpy()
    check(f"{name}: imputer fitted on train medians only", np.allclose(imp.statistics_, train_med))
    check(f"{name}: prediction on blank-field input works", np.isfinite(m.predict_proba(pd.DataFrame([{c: np.nan for c in FEATURES}]))[0, 1]))

# CV-based model selection, not test-based
cvf1 = {n: b["cv"]["f1"]["mean"] for n, b in meta["models"].items()}
check("selected model = highest CV F1", meta["selected_model"] == max(cvf1, key=cvf1.get), f"-> {meta['selected_model']}")
# presets are real rows from the dataset
for p in json.loads((ROOT / "models/presets.json").read_text()):
    row = df.loc[p["row_id"], FEATURES]
    same = all((v is None and pd.isna(row[c])) or (v is not None and abs(v - row[c]) < 1e-9) for c, v in p["values"].items())
    check(f"preset '{p['id']}' equals dataset row {p['row_id']}", same and int(df.loc[p["row_id"], TARGET]) == p["actual_label"])
print("\nALL CHECKS PASSED" if not fails else f"\n{len(fails)} CHECK(S) FAILED: {fails}")
sys.exit(1 if fails else 0)
