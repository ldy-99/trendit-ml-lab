"""T0 XGBoost의 예측을 최초 관측과 재관측으로 나눠 성능과 순위 기여도를 비교한다."""

import tomllib
from datetime import datetime, timezone

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from analyze_t0_shap import explain
from run_quarterly_thresholds import compare, counts
from run_t0_models import ROOT, xgboost_params, xgboost_pipeline
from trendit_lab.data import KEY, TARGET, load_events, require, validate_features
from trendit_lab.experiment import build_manifest, write_json
from trendit_lab.model import positive_probability
from trendit_lab.split import split_events


def predict_quarter(train, valid, config):
    numeric = config["numeric_features"]
    categorical = config["categorical_features"]
    variants = {
        "full": (numeric, categorical),
        "without_entry_rank": ([c for c in numeric if c != "entry_rank_log"], categorical),
        "entry_rank_only": (["entry_rank_log"], []),
    }
    pred = valid[KEY + ["T0", TARGET, "entry_rank", "previous_events"]].copy()
    pred["quarter"] = pred.T0.dt.to_period("Q").astype(str)
    # 세 모델 모두 같은 학습 행을 쓴다. 이전 관측 횟수는 집계에만 사용한다.
    for name, (numbers, categories) in variants.items():
        features = numbers + categories
        variant = dict(config, numeric_features=numbers, categorical_features=categories)
        model = xgboost_pipeline(variant)
        model.fit(train[features], train[TARGET])
        pred[name] = positive_probability(model, valid[features])
        if name == "full":
            _, contributions = explain(model, valid[features], numeric)
            pred = pred.join(contributions.add_prefix("shap_"), validate="one_to_one")
    return pred


def cohort_scores(detail, scores):
    rows = []
    for score in scores.itertuples():
        quarter = detail.loc[detail.quarter == score.quarter]
        # 2번째 이벤트만 남기는 보조 비교에서는 영상마다 재관측 한 건만 반영한다.
        # first_repeat는 repeat의 부분집합이므로 합산하지 않는다.
        for name, part in [
            ("first", quarter.loc[quarter.previous_events == 0]),
            ("repeat", quarter.loc[quarter.previous_events > 0]),
            ("first_repeat", quarter.loc[quarter.previous_events == 1]),
        ]:
            require(part[TARGET].nunique() == 2, f"{score.quarter} {name}에 두 정답이 모두 필요합니다.")
            fp, fn = counts(part, score.model, score.cutoff)
            probability = part[score.model]
            rows.append(dict(
                quarter=score.quarter, cohort=name, features=score.model, rule=score.rule,
                cutoff=score.cutoff, events=len(part), videos=part.video_id.nunique(),
                positives=part[TARGET].sum(), fp=fp, fn=fn,
                balanced_accuracy=balanced_accuracy_score(part[TARGET], probability >= score.cutoff),
                roc_auc=roc_auc_score(part[TARGET], probability),
            ))
    return pd.DataFrame(rows)


def main():
    path = ROOT / "configs/baseline.toml"
    config = tomllib.loads(path.read_text(encoding="utf8"))
    validate_features(config["numeric_features"], config["categorical_features"])
    config["xgboost"] = xgboost_params(config["seed"])
    events = load_events(ROOT / "data").sort_values(["T0", *KEY])
    # 평가 대상만 남긴 뒤 순서를 매기면 앞선 관측이 빠질 수 있다.
    # 전체 기록에서 각 T0보다 먼저 관측된 같은 영상의 이벤트 수를 센다.
    require(not events.duplicated(["video_id", "T0"]).any(), "동일 영상의 진입 시각이 중복됩니다.")
    events["previous_events"] = events.groupby("video_id").cumcount()
    predictions = []
    for quarter in pd.period_range("2024Q1", "2024Q4", freq="Q"):
        fold = dict(config, validation_start=str(quarter.start_time),
                    test_start=str((quarter + 1).start_time))
        splits, _ = split_events(events, fold)
        predictions.append(predict_quarter(splits["train"], splits["validation"], config))

    frame = pd.concat(predictions, ignore_index=True)
    # 먼저 전체 과거 분기에서 임계값을 정한다. 같은 모델과 분기라면 두 집단의 기준도 같다.
    scores = compare(frame, ["full", "without_entry_rank", "entry_rank_only"])
    detail = frame.loc[frame.quarter.isin(scores.quarter)].copy()
    detail["cohort"] = detail.previous_events.gt(0).map({False: "first", True: "repeat"})
    summary = cohort_scores(detail, scores)
    tuned = scores.loc[(scores.model == "full") & (scores.rule == "tuned")]
    detail["cutoff"] = detail.quarter.map(tuned.set_index("quarter").cutoff)
    detail["prediction"] = detail.full.ge(detail.cutoff).astype(int)
    detail["fp"] = detail.prediction.eq(1) & detail[TARGET].eq(0)
    detail["fn"] = detail.prediction.eq(0) & detail[TARGET].eq(1)
    detail["rank_band"] = pd.cut(detail.entry_rank, [0, 10, 20, 30, 50, 100, 200])
    bands = detail.groupby(["cohort", "rank_band"], observed=True).agg(
        events=("video_id", "size"), videos=("video_id", "nunique"),
        long_rate=(TARGET, "mean"), fp=("fp", "sum"), fn=("fn", "sum"),
        mean_rank_shap=("shap_entry_rank_log", "mean"),
    )
    importance = detail.filter(regex="^shap_").abs().groupby(detail.cohort).mean().T
    out = ROOT / "reports/runs" / datetime.now(timezone.utc).strftime("t0_reentry_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    summary.to_csv(out / "scores.csv", index=False)
    detail.to_csv(out / "events.csv", index=False)
    bands.to_csv(out / "rank_bands.csv")
    importance.to_csv(out / "importance.csv", index_label="feature")
    write_json(out / "manifest.json", build_manifest(ROOT, path, config))
    print(summary.loc[summary.rule == "tuned"].to_string(index=False), out, sep="\n")


if __name__ == "__main__":
    main()
