"""진입 시점 정보로 분기마다 모델을 다시 학습해 모델과 입력 특성을 비교한다."""
import argparse
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run_quarterly_thresholds import compare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trendit_lab.data import KEY, TARGET, load_events
from trendit_lab.experiment import build_manifest, write_json
from trendit_lab.model import build_models, positive_probability
from trendit_lab.split import split_events


def xgboost_params(seed):
    # 모델 비교와 특성 제거 실험에서 같은 설정을 사용한다.
    return dict(n_estimators=200, max_depth=4, learning_rate=0.05,
                objective="binary:logistic", tree_method="hist",
                device="cpu", n_jobs=1, random_state=seed)


def xgboost_pipeline(config):
    from xgboost import XGBClassifier

    classifier = XGBClassifier(**config["xgboost"])
    if not config["categorical_features"]:
        # 순위 단독 실험이나 카테고리 제거 실험에는 수치 열만 남는다.
        return make_pipeline(StandardScaler(), classifier)
    return build_models(config)["logistic"].set_params(model=classifier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenger", choices=("logistic", "xgboost", "mlp"), default="logistic",
                        help="랜덤포레스트와 같은 이벤트로 비교할 모델")
    parser.add_argument("--seed", type=int, help="설정 파일의 난수 시드만 바꿔 실험을 반복한다.")
    rank = parser.add_mutually_exclusive_group()
    rank.add_argument("--without-entry-rank", action="store_true",
                      help="XGBoost에서 진입 순위만 제외하고 다시 학습한다.")
    rank.add_argument("--entry-rank-only", action="store_true",
                      help="진입 순위 하나만 사용해 XGBoost를 학습한다.")
    args = parser.parse_args()
    rank_experiment = args.without_entry_rank or args.entry_rank_only
    if rank_experiment and args.challenger != "xgboost":
        parser.error("진입 순위 실험에는 --challenger xgboost가 필요하다.")
    path = ROOT / "configs/baseline.toml"
    config = tomllib.loads(path.read_text(encoding="utf8"))
    # 입력 열만 줄인다. 영상 선정과 분기 경계는 기존 실험과 같다.
    if args.entry_rank_only:
        config["numeric_features"] = ["entry_rank_log"]
        config["categorical_features"] = []
    elif args.without_entry_rank:
        config["numeric_features"].remove("entry_rank_log")
    if args.seed is not None:
        config["seed"] = args.seed
    events = load_events(ROOT / "data")
    features = config["numeric_features"] + config["categorical_features"]
    predictions = []
    names = (args.challenger, "random_forest")
    if rank_experiment:
        names = ("xgboost",)
    if args.challenger in ("xgboost", "mlp"):
        config["xgboost"] = xgboost_params(config["seed"])
    if args.challenger == "mlp":
        names = ("random_forest", "xgboost", "mlp")
        config["mlp"] = dict(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                             batch_size=128, learning_rate_init=0.001, random_state=config["seed"])
        config["mlp_epochs"] = 40
    for quarter in pd.period_range("2024Q1", "2024Q4", freq="Q"):
        fold = dict(config, validation_start=str(quarter.start_time),
                    test_start=str((quarter + 1).start_time))
        # 진입 순간에 사용할 모델이므로 24시간 전에 끝난 이벤트도 포함한다.
        splits, _ = split_events(events, fold)
        train, valid = splits["train"], splits["validation"]
        pred = valid[KEY + ["T0", TARGET]].copy()
        pred["quarter"] = str(quarter)
        pred["training_rows"] = len(train)
        models = {} if rank_experiment else build_models(config)
        if "xgboost" in names:
            models["xgboost"] = xgboost_pipeline(config)
        if args.challenger == "mlp":
            # 평가 분기의 정답으로 학습 횟수를 고르지 않도록 40회로 미리 고정한다.
            prep = clone(models["random_forest"].named_steps["preprocess"])
            train_x = prep.fit_transform(train[features])
            valid_x = prep.transform(valid[features])
            network = MLPClassifier(**config["mlp"])
            with threadpool_limits(limits=1, user_api="blas"):
                for _ in range(config["mlp_epochs"]):
                    network.partial_fit(train_x, train[TARGET], classes=[0, 1])
                pred["mlp"] = positive_probability(network, valid_x)
        for name in (name for name in names if name != "mlp"):
            model = models[name].fit(train[features], train[TARGET])
            pred[name] = positive_probability(model, valid[features])
        predictions.append(pred)
    frame = pd.concat(predictions)
    # 먼저 각 분기의 미지 데이터를 예측하고, 그 예측들을 모은 뒤 과거 분기로만 임계값을 고른다.
    results = compare(frame, names)
    prefix = "t0_xgboost" if args.challenger == "xgboost" else "t0_models"
    if args.challenger == "mlp":
        prefix = "t0_mlp"
    if args.without_entry_rank:
        prefix = "t0_without_entry_rank"
    elif args.entry_rank_only:
        prefix = "t0_entry_rank_only"
    out = ROOT / "reports/runs" / datetime.now(timezone.utc).strftime(prefix + "_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    frame.to_csv(out / "predictions.csv", index=False)
    results.to_csv(out / "scores.csv", index=False)
    write_json(out / "manifest.json", build_manifest(ROOT, path, config))
    print(results.to_string(index=False), out, sep="\n")


if __name__ == "__main__":
    main()
