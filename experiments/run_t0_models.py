"""진입 시점 정보로 랜덤포레스트와 비교 모델을 분기마다 다시 학습한다."""
import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenger", choices=("logistic", "xgboost"), default="logistic",
                        help="랜덤포레스트와 같은 이벤트로 비교할 모델")
    args = parser.parse_args()
    path = ROOT / "configs/baseline.toml"
    config = tomllib.loads(path.read_text(encoding="utf8"))
    events = load_events(ROOT / "data")
    features = config["numeric_features"] + config["categorical_features"]
    predictions = []
    names = (args.challenger, "random_forest")
    if args.challenger == "xgboost":
        from xgboost import XGBClassifier
        # 분기 점수를 보기 전에 정한 설정이다. 평가 분기를 보며 트리 수를 고르지 않는다.
        config["xgboost"] = dict(n_estimators=200, max_depth=4, learning_rate=0.05,
                                 objective="binary:logistic", tree_method="hist",
                                 device="cpu", n_jobs=1, random_state=config["seed"])
    for quarter in pd.period_range("2024Q1", "2024Q4", freq="Q"):
        fold = dict(config, validation_start=str(quarter.start_time),
                    test_start=str((quarter + 1).start_time))
        # 진입 순간에 사용할 모델이므로 24시간 전에 끝난 이벤트도 포함한다.
        splits, _ = split_events(events, fold)
        train, valid = splits["train"], splits["validation"]
        pred = valid[KEY + ["T0", TARGET]].copy()
        pred["quarter"] = str(quarter)
        pred["training_rows"] = len(train)
        models = build_models(config)
        if args.challenger == "xgboost":
            # 별도의 파이프라인에서 마지막 분류기만 바꿔 두 모델에 같은 전처리 규칙을 적용한다.
            models["xgboost"] = models.pop("logistic").set_params(model=XGBClassifier(**config["xgboost"]))
        for name in names:
            model = models[name].fit(train[features], train[TARGET])
            pred[name] = positive_probability(model, valid[features])
        predictions.append(pred)
    frame = pd.concat(predictions)
    # 먼저 각 분기의 미지 데이터를 예측하고, 그 예측들을 모은 뒤 과거 분기로만 임계값을 고른다.
    results = compare(frame, names)
    prefix = "t0_xgboost" if args.challenger == "xgboost" else "t0_models"
    out = ROOT / "reports/runs" / datetime.now(timezone.utc).strftime(prefix + "_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    frame.to_csv(out / "predictions.csv", index=False)
    results.to_csv(out / "scores.csv", index=False)
    write_json(out / "manifest.json", build_manifest(ROOT, path, config))
    print(results.to_string(index=False), out, sep="\n")


if __name__ == "__main__":
    main()
