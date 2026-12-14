"""과거 T0 특징으로 군집을 학습하고 다음 기간의 공통 오답을 집계한다."""
import argparse
import sys
import tomllib
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trendit_lab.data import KEY, TARGET, load_events
from trendit_lab.split import split_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="XGBoost 비교 실행 결과 폴더")
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "configs/baseline.toml").read_text(encoding="utf8"))
    events = load_events(ROOT / "data")
    splits, _ = split_events(events, config)
    # 첫 평가 전에 군집 중심을 고정해 분기가 바뀌어도 같은 그룹을 추적한다.
    cols = ["entry_rank_log", "T0_view_log", "latency_to_trend_log", "T0_engagement_ratio_log"]
    clustering = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=20, random_state=42))
    with threadpool_limits(limits=1):
        clustering.fit(splits["train"][cols])
    predictions = pd.read_csv(args.run / "predictions.csv", parse_dates=["T0"])
    scores = pd.read_csv(args.run / "scores.csv").query("rule == 'tuned'")
    p = predictions[predictions.quarter.isin(scores.quarter)].copy()
    raw = ["entry_rank", "T0_view", "latency_to_trend_h", "T0_engagement_ratio"]
    df = p.merge(events[KEY + ["T0", TARGET] + cols + raw], on=KEY + ["T0", TARGET], validate="one_to_one")
    assert len(df) == len(p)
    df["group"] = clustering.predict(df[cols])
    for name in ("random_forest", "xgboost"):
        cutoffs = scores[scores.model.eq(name)].set_index("quarter").cutoff
        cutoff = df.quarter.map(cutoffs)
        assert cutoff.notna().all()
        pred = df[name].ge(cutoff)
        df[name + "_wrong"] = pred.ne(df[TARGET])
        for row in scores[scores.model.eq(name)].itertuples():
            mask = df.quarter.eq(row.quarter)
            assert (mask & pred & df[TARGET].eq(0)).sum() == row.fp
            assert (mask & ~pred & df[TARGET].eq(1)).sum() == row.fn
    df["both"] = df.random_forest_wrong & df.xgboost_wrong
    df["fp"] = df.both & df[TARGET].eq(0)
    df["fn"] = df.both & df[TARGET].eq(1)
    grouped = df.groupby("group")
    summary = grouped.agg(events=("both","size"), errors=("both","sum"), rate=("both","mean"),
                          fp=("fp","sum"), fn=("fn","sum"), positives=(TARGET,"sum")).join(grouped[raw].median())
    print(summary.to_string())
    print(df.groupby(["group","quarter"]).both.mean().unstack())
    print(df.groupby("both")[raw].median())
    print("오답 영상 수", df.loc[df.both,"video_id"].nunique())
    print(df.groupby(["random_forest_wrong","xgboost_wrong"]).size())
    summary.to_csv(args.run / "cluster_summary.csv")
    df[KEY + ["T0","quarter","group",TARGET,"both","fp","fn"]].to_csv(args.run / "cluster_events.csv",index=False)


if __name__ == "__main__":
    main()
