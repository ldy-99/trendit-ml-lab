"""분기별 T0 XGBoost가 48시간 지속을 예측할 때 각 입력이 기여한 정도를 계산한다."""

import tomllib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import expit
from xgboost import DMatrix

from run_quarterly_thresholds import compare
from run_t0_models import ROOT, xgboost_params, xgboost_pipeline
from trendit_lab.data import KEY, TARGET, load_events, require
from trendit_lab.experiment import build_manifest, write_json
from trendit_lab.model import positive_probability
from trendit_lab.split import split_events


def explain(model, inputs, numeric):
    """학습한 전처리를 그대로 적용하고, 변환된 열의 기여도를 원래 입력 단위로 묶는다."""
    prep = model.named_steps["preprocess"]
    booster = model.named_steps["model"].get_booster()
    matrix = DMatrix(prep.transform(inputs), nthread=1)
    # 마지막 열은 분기별 모델의 출발점이다. 나머지 열은 로그 오즈 단위의 SHAP 값이다.
    values = booster.predict(matrix, pred_contribs=True, approx_contribs=False).astype(float)
    slices = prep.output_indices_
    contributions = pd.DataFrame(values[:, slices["numeric"]], columns=numeric, index=inputs.index)
    # 한 카테고리가 여러 원핫 열로 펼쳐진다. 부호를 유지한 채 합친 뒤 중요도를 계산한다.
    contributions["category_group"] = values[:, slices["category"]].sum(axis=1)
    base = values[:, -1]
    margin = base + contributions.sum(axis=1)
    np.testing.assert_allclose(margin, booster.predict(matrix, output_margin=True), atol=1e-5)
    return base, contributions


def rank_summary(detail, events):
    # 같은 영상이라도 관측이 끊긴 뒤 다시 나타나면 별도 이벤트다.
    # 이전 관측 여부는 예측을 마친 뒤 순위 구간의 구성을 살펴볼 때만 쓴다.
    first_seen = events.groupby("video_id").T0.min()
    previous = detail.T0 > detail.video_id.map(first_seen)
    bands = pd.cut(detail.entry_rank, [0, 10, 20, 30, 50, 100, 200])
    return detail.assign(previous=previous).groupby(bands, observed=True).agg(
        events=("video_id", "size"),
        previously_seen=("previous", "sum"),
        long_rate=(TARGET, "mean"),
        mean_rank_shap=("shap_entry_rank_log", "mean"),
    )


def main():
    path = ROOT / "configs/baseline.toml"
    config = tomllib.loads(path.read_text(encoding="utf8"))
    config["xgboost"] = xgboost_params(config["seed"])
    require(config["categorical_features"] == ["category_group"], "카테고리의 원핫 열 구성을 확인하세요.")
    numeric = config["numeric_features"]
    features = numeric + config["categorical_features"]
    events = load_events(ROOT / "data")
    predictions = []
    explanations = []
    for quarter in pd.period_range("2024Q1", "2024Q4", freq="Q"):
        fold = dict(config, validation_start=str(quarter.start_time),
                    test_start=str((quarter + 1).start_time))
        splits, _ = split_events(events, fold)
        train, valid = splits["train"], splits["validation"]
        model = xgboost_pipeline(config)
        model.fit(train[features], train[TARGET])
        inputs = valid[features]
        pred = valid[KEY + ["T0", TARGET]].copy()
        pred["quarter"] = str(quarter)
        pred["training_rows"] = len(train)
        pred["xgboost"] = positive_probability(model, inputs)
        predictions.append(pred)
        # 1분기 예측은 2분기 임계값을 정할 때만 사용한다.
        if quarter.quarter == 1:
            continue
        base, contributions = explain(model, inputs, numeric)
        # 기준값과 모든 기여도의 합에 시그모이드를 적용하면 원래 예측 확률이 나와야 한다.
        np.testing.assert_allclose(expit(base + contributions.sum(axis=1)), pred.xgboost, atol=2e-6)
        detail = pred.assign(base_log_odds=base, entry_rank=valid.entry_rank)
        explanations.append(pd.concat([detail, inputs, contributions.add_prefix("shap_")], axis=1))

    scores = compare(pd.concat(predictions), ["xgboost"])
    cutoffs = scores.loc[scores.rule == "tuned"].set_index("quarter").cutoff
    detail = pd.concat(explanations, ignore_index=True)
    detail["cutoff"] = detail.quarter.map(cutoffs)
    detail["prediction"] = detail.xgboost.ge(detail.cutoff).astype(int)

    # 양수와 음수가 서로 상쇄되지 않도록 이벤트별 절댓값을 먼저 구한다.
    magnitude = detail[["shap_" + name for name in features]].abs()
    magnitude.columns = features
    summary = magnitude.groupby(detail.quarter).mean().T
    summary["mean_abs_shap"] = magnitude.mean()
    summary = summary.sort_values("mean_abs_shap", ascending=False)

    out = ROOT / "reports/runs" / datetime.now(timezone.utc).strftime("t0_shap_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    detail.to_csv(out / "event_shap.csv", index=False)
    summary.to_csv(out / "importance.csv", index_label="feature")
    rank_summary(detail, events).to_csv(out / "rank_summary.csv", index_label="rank_interval")
    scores.to_csv(out / "scores.csv", index=False)
    write_json(out / "manifest.json", build_manifest(ROOT, path, config))
    print(summary.to_string(), out, sep="\n")


if __name__ == "__main__":
    main()
