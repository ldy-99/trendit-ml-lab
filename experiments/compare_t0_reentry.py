"""학습 대상과 재관측 여부 입력이 최초 관측 이벤트 예측에 미치는 영향을 비교한다."""

import argparse
import tomllib
from datetime import datetime, timezone

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from run_quarterly_thresholds import compare, counts
from run_t0_models import ROOT, xgboost_params, xgboost_pipeline
from trendit_lab.data import KEY, TARGET, category_rank_percentile, load_events, require
from trendit_lab.experiment import build_manifest, write_json
from trendit_lab.model import positive_probability
from trendit_lab.split import split_events

MODELS = ("baseline", "first_only", "with_reentry")
CATEGORY_RANK = "category_rank_percentile"


def predict_quarter(train, valid, config):
    pred = valid[KEY + ["T0", TARGET, "entry_rank", "is_reentry"]].copy()
    pred["quarter"] = pred.T0.dt.to_period("Q").astype(str)
    # 분할을 마친 후에 학습 행만 제한한다. 세 모델 모두 같은 평가 행에 점수를 낸다.
    first = train.loc[~train.is_reentry]
    pred["all_train_rows"] = len(train)
    pred["first_train_rows"] = len(first)
    if "with_category_rank" in config["models"]:
        pred[CATEGORY_RANK] = valid[CATEGORY_RANK]
    for name in config["models"]:
        sample = first if name == "first_only" else train
        features = config["numeric_features"] + config["categorical_features"]
        model = xgboost_pipeline(config)
        if name in ("with_reentry", "with_category_rank"):
            # 기존 입력 11개에 실험 대상 열 하나만 더한다.
            extra = "is_reentry" if name == "with_reentry" else CATEGORY_RANK
            features.append(extra)
            prep = model.named_steps["preprocess"]
            prep.set_params(transformers=[*prep.transformers, ("extra", "passthrough", [extra])])
        model.fit(sample[features], sample[TARGET])
        pred[name] = positive_probability(model, valid[features])
    return pred


def evaluate_first(frame, models=MODELS):
    first = frame.loc[~frame.is_reentry]
    require(first.video_id.is_unique, "최초 관측은 영상별 한 건이어야 합니다.")
    # 기존 실험은 과거의 모든 이벤트로 임계값을 골랐다. 최초 관측만 이용한 경우도 비교한다.
    all_scores = compare(frame, models)
    first_scores = compare(first, models)
    tuned = all_scores.loc[all_scores.rule == "tuned"]
    # 모델별로 달라지는 임계값의 영향을 살펴보려고 기존 모델의 기준도 공통 적용한다.
    baseline = tuned.loc[tuned.model == "baseline"].set_index("quarter").cutoff
    rules = {
        "past_all": tuned,
        "baseline_cutoff": tuned.assign(cutoff=tuned.quarter.map(baseline)),
        "past_first": first_scores.loc[first_scores.rule == "tuned"],
        "fixed": first_scores.loc[first_scores.rule == "fixed"],
    }
    rows = []
    for rule, scores in rules.items():
        for row in scores.itertuples():
            part = first.loc[first.quarter == row.quarter]
            prob = part[row.model]
            fp, fn = counts(part, row.model, row.cutoff)
            middle = part.loc[part.entry_rank.between(11, 20)]
            middle_fp, middle_fn = counts(middle, row.model, row.cutoff)
            rows.append(dict(
                quarter=row.quarter, model=row.model, rule=rule, cutoff=row.cutoff,
                events=len(part), positives=part[TARGET].sum(), fp=fp, fn=fn,
                balanced_accuracy=balanced_accuracy_score(part[TARGET], prob >= row.cutoff),
                roc_auc=roc_auc_score(part[TARGET], prob),
                positives_11_20=middle[TARGET].sum(), fn_11_20=middle_fn,
                events_11_20=len(middle), fp_11_20=middle_fp,
            ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category-rank", action="store_true",
                        help="기존 모델과 카테고리별 상대 진입 순위 추가 모델을 비교한다.")
    args = parser.parse_args()
    path = ROOT / "configs/baseline.toml"
    config = tomllib.loads(path.read_text(encoding="utf8"))
    config["xgboost"] = xgboost_params(config["seed"])
    events = load_events(ROOT / "data").sort_values(["T0", *KEY])
    # 각 시점보다 먼저 등장한 영상만 재관측으로 표시한다. 종료 시각과 정답은 쓰지 않는다.
    require(not events.duplicated(["video_id", "T0"]).any(), "같은 영상의 관측 시작 시각이 중복됩니다.")
    events["is_reentry"] = events.video_id.duplicated()
    config["models"] = MODELS
    prefix = "t0_training_mix"
    if args.category_rank:
        events[CATEGORY_RANK] = category_rank_percentile(events)
        config["models"] = ("baseline", "with_category_rank")
        prefix = "t0_category_rank"
    predictions = []
    for quarter in pd.period_range("2024Q1", "2024Q4", freq="Q"):
        fold = dict(config, validation_start=str(quarter.start_time),
                    test_start=str((quarter + 1).start_time))
        splits, _ = split_events(events, fold)
        predictions.append(predict_quarter(splits["train"], splits["validation"], config))

    frame = pd.concat(predictions, ignore_index=True)
    scores = evaluate_first(frame, config["models"])
    out = ROOT / "reports/runs" / datetime.now(timezone.utc).strftime(prefix + "_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    scores.to_csv(out / "scores.csv", index=False)
    frame.to_csv(out / "predictions.csv", index=False)
    write_json(out / "manifest.json", build_manifest(ROOT, path, config))
    print(scores.to_string(index=False), out, sep="\n")


if __name__ == "__main__":
    main()
