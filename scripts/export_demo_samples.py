import json
from pathlib import Path

import mlflow.sklearn

from scripts.run_experiments import load_splits
from src.features.build_features import TARGET_COLUMN

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "deployment" / "model"

data = load_splits()
test = data["test_df"].copy()  # last 15%, never trained on
features = data["feature_pipeline"].feature_names

model = mlflow.sklearn.load_model(str(MODEL_DIR))
test["score"] = model.predict_proba(test)[:, 1]
threshold = model.threshold

groups = {
    "caught_fraud": test[(test[TARGET_COLUMN] == 1) & (test["score"] >= threshold)],
    "missed_fraud": test[(test[TARGET_COLUMN] == 1) & (test["score"] < threshold)],
    "false_alarm": test[(test[TARGET_COLUMN] == 0) & (test["score"] >= threshold)],
    "legitimate": test[(test[TARGET_COLUMN] == 0) & (test["score"] < 0.1)],
}

samples = []
for label, frame in groups.items():
    for _, row in frame.sample(n=min(3, len(frame)), random_state=7).iterrows():
        payload = {}
        for f in features:
            v = row[f]
            payload[f] = None if v is None or v != v else (v.item() if hasattr(v, "item") else v)
        samples.append({
            "category": label,
            "actual_is_fraud": int(row[TARGET_COLUMN]),
            "payload": payload,
        })

out = ROOT / "frontend" / "samples.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(samples, indent=2, allow_nan=False), encoding="utf-8")
print(f"Wrote {len(samples)} samples to {out}")