"""Rolling quarterly comparison of logistic regression and random forest at T0."""
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from run_quarterly_thresholds import compare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trendit_lab.data import KEY, TARGET, load_events
from trendit_lab.experiment import build_manifest, write_json
from trendit_lab.model import build_models, positive_probability
from trendit_lab.split import split_events


def main():
    path = ROOT / "configs/baseline.toml"
    config = tomllib.loads(path.read_text(encoding="utf8"))
    events = load_events(ROOT / "data")
    features = config["numeric_features"] + config["categorical_features"]
    predictions = []
    names = ("logistic", "random_forest")
    for quarter in pd.period_range("2024Q1", "2024Q4", freq="Q"):
        fold = dict(config, validation_start=str(quarter.start_time),
                    test_start=str((quarter + 1).start_time))
        splits, _ = split_events(events, fold)
        train, valid = splits["train"], splits["validation"]
        pred = valid[KEY + ["T0", TARGET]].copy()
        pred["quarter"] = str(quarter)
        pred["training_rows"] = len(train)
        models = build_models(config)
        for name in names:
            model = models[name].fit(train[features], train[TARGET])
            pred[name] = positive_probability(model, valid[features])
        predictions.append(pred)
    frame = pd.concat(predictions)
    results = compare(frame, names)
    out = ROOT / "reports/runs" / datetime.now(timezone.utc).strftime("t0_models_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    frame.to_csv(out / "predictions.csv", index=False)
    results.to_csv(out / "scores.csv", index=False)
    write_json(out / "manifest.json", build_manifest(ROOT, path, config))
    print(results.to_string(index=False), out, sep="\n")


if __name__ == "__main__":
    main()
