"""T0 특성 그룹 또는 경쟁 환경의 개별 특성을 빼고 XGBoost를 다시 학습한다."""

import argparse
import tomllib
from datetime import datetime, timezone

import pandas as pd

from run_quarterly_thresholds import compare
from run_t0_models import ROOT, xgboost_params, xgboost_pipeline
from trendit_lab.data import KEY, TARGET, load_events, require, validate_features
from trendit_lab.experiment import build_manifest, write_json
from trendit_lab.model import positive_probability
from trendit_lab.split import split_events


COMPETITION = {
    "category": ["category_group"],
    "saturation": ["saturation_index_30d_mean_prev"],
}

# 조회수와 댓글 수를 빼도 두 값으로 계산한 참여율은 남는다.
# 각 실험은 아래에 명시한 입력 열의 추가 기여도를 측정한다.
GROUPS = {
    "entry_rank": ["entry_rank_log"],
    "popularity": ["T0_view_log", "T0_comment_log"],
    "engagement": ["T0_engagement_ratio_log"],
    "growth": ["latency_to_trend_log", "pretrend_view_velocity_log"],
    "publish_time": ["published_weekday", "hour_sin", "hour_cos"],
    "competition": COMPETITION["category"] + COMPETITION["saturation"],
}


def predict_quarter(train, valid, config):
    # 먼저 학습·평가 행을 고정한다. 모든 모델이 같은 이벤트에 대해 점수를 낸다.
    pred = valid[KEY + ["T0", TARGET]].copy()
    # 실제 진입 순위와 순위를 제거한 모델의 예측 점수를 서로 다른 열에 저장한다.
    pred["observed_entry_rank"] = valid["entry_rank"]
    pred["quarter"] = pred.T0.dt.to_period("Q").astype(str)
    pred["training_rows"] = len(train)
    for group, removed in {"none": [], **config["feature_groups"]}.items():
        # 매번 전체 특성에서 출발해야 앞에서 제거한 그룹이 다시 포함된다.
        numeric = [c for c in config["numeric_features"] if c not in removed]
        categorical = [c for c in config["categorical_features"] if c not in removed]
        features = numeric + categorical
        variant = dict(config, numeric_features=numeric, categorical_features=categorical)
        model = xgboost_pipeline(variant)
        model.fit(train[features], train[TARGET])
        pred[group] = positive_probability(model, valid[features])
    return pred


def same_rank_scores(frame, groups):
    # 같은 분기, 같은 순위로 들어온 서로 다른 영상 중 하나는 48시간 이상,
    # 다른 하나는 48시간 미만인 모든 이벤트 쌍을 비교한다.
    keys = ["quarter", "observed_entry_rank"]
    long = frame.loc[frame[TARGET] == 1]
    short = frame.loc[frame[TARGET] == 0]
    pairs = long.merge(short, on=keys, suffixes=("_long", "_short"))
    pairs = pairs.loc[pairs.video_id_long != pairs.video_id_short]
    rows = []
    for quarter, part in pairs.groupby("quarter"):
        for group in groups:
            # 긴 이벤트에 더 높은 점수를 주면 1점, 동점이면 0.5점이다.
            diff = part[group + "_long"] - part[group + "_short"]
            score = (diff.gt(0).sum() + 0.5 * diff.eq(0).sum()) / len(part)
            rows.append(dict(quarter=quarter, removed_group=group,
                             same_rank_pairs=len(part), same_rank_score=score))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-competition", action="store_true",
                        help="카테고리와 최근 30일 포화도를 각각 뺀 경우와 함께 뺀 경우를 비교한다.")
    args = parser.parse_args()
    path = ROOT / "configs/baseline.toml"
    config = tomllib.loads(path.read_text(encoding="utf8"))
    numeric, categorical = config["numeric_features"], config["categorical_features"]
    validate_features(numeric, categorical)
    grouped = [col for columns in GROUPS.values() for col in columns]
    require(sorted(grouped) == sorted(numeric + categorical), "모든 입력 열을 한 그룹씩 지정하세요.")
    config["xgboost"] = xgboost_params(config["seed"])
    config["feature_groups"] = GROUPS
    prefix = "t0_group_ablation"
    if args.split_competition:
        # 포화도는 카테고리별로 계산한 값이다. 카테고리 열만 뺄 때도 이 값은 유지한다.
        config["feature_groups"] = {**COMPETITION, "competition": GROUPS["competition"]}
        prefix = "t0_competition_ablation"
    events = load_events(ROOT / "data")
    predictions = []
    for quarter in pd.period_range("2024Q1", "2024Q4", freq="Q"):
        fold = dict(config, validation_start=str(quarter.start_time),
                    test_start=str((quarter + 1).start_time))
        splits, _ = split_events(events, fold)
        predictions.append(predict_quarter(splits["train"], splits["validation"], config))

    frame = pd.concat(predictions, ignore_index=True)
    groups = ["none", *config["feature_groups"]]
    # 1분기는 임계값 선택에만 쓰고, 2~4분기를 두 지표의 공통 평가 기간으로 쓴다.
    scores = compare(frame, groups).rename(columns={"model": "removed_group"})
    evaluation = frame.loc[frame.quarter.isin(scores.quarter)]
    pairs = same_rank_scores(evaluation, groups)
    scores = scores.merge(pairs, on=["quarter", "removed_group"], how="left", validate="many_to_one")
    require(scores.same_rank_score.notna().all(), "같은 순위로 비교할 영상 쌍이 없는 분기가 있습니다.")

    out = ROOT / "reports/runs" / datetime.now(timezone.utc).strftime(prefix + "_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    frame.to_csv(out / "predictions.csv", index=False)
    scores.to_csv(out / "scores.csv", index=False)
    write_json(out / "manifest.json", build_manifest(ROOT, path, config))
    print(scores.loc[scores.rule == "tuned"].to_string(index=False), out, sep="\n")


if __name__ == "__main__":
    main()
