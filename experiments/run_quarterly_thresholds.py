"""과거 분기의 예측 확률로 임계값을 고르고, 바로 다음 분기에 적용해 평가한다."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd


def counts(frame, column, cutoff):
    positive = frame.long_label_48h.eq(1)
    predicted = frame[column].ge(cutoff)
    # 여기서 양성은 48시간 이상 지속했다는 뜻이다. FP는 잘못 고른 건수, FN은 놓친 건수다.
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    return fp, fn


def select_cutoff(past, column):
    n1 = int(past.long_label_48h.sum())
    n0 = len(past) - n1
    # 균형 정확도 = 1 - (FP/n0 + FN/n1)/2. 분모 n0*n1은 모든 후보에서 같으므로
    # FP*n1 + FN*n0가 가장 작은 후보를 찾으면 된다. 정수 비교라 동점도 정확히 판별한다.
    def loss(percent):
        fp, fn = counts(past, column, percent / 100)
        # 튜플은 왼쪽부터 비교한다. 동점이면 0.5에 가까운 값, 거리까지 같으면 작은 값을 고른다.
        return fp * n1 + fn * n0, abs(percent - 50), percent

    return min(range(1, 100), key=loss) / 100


def compare(frame, model_columns=("p_T0", "p_T24")):
    quarters = [f"2024Q{i}" for i in range(1, 5)]
    probabilities = frame[list(model_columns)]
    if (set(frame.quarter) != set(quarters) or frame.duplicated(["video_id", "event_id"]).any()
            or not frame.long_label_48h.isin([0, 1]).all()
            or not ((probabilities >= 0) & (probabilities <= 1)).all().all()
            or not frame.T0.dt.to_period("Q").astype(str).eq(frame.quarter).all()
            or frame.groupby("quarter").long_label_48h.nunique().min() != 2):
        raise ValueError("Invalid quarterly predictions")
    rows = []
    # 1분기는 첫 기준을 정하는 자료다. 3분기를 평가할 때는 1~2분기를 합쳐 기준을 고른다.
    for quarter in quarters[1:]:
        past = frame.loc[frame.quarter < quarter]
        future = frame.loc[frame.quarter == quarter]
        if past.T0.max() + pd.Timedelta(hours=54) >= pd.Period(quarter).start_time:
            raise ValueError("Earlier labels require more follow-up")
        n1 = int(future.long_label_48h.sum())
        n0 = len(future) - n1
        for model in model_columns:
            tuned = select_cutoff(past, model)
            for rule, cutoff in [("fixed", .5), ("tuned", tuned)]:
                fp, fn = counts(future, model, cutoff)
                rows.append(dict(quarter=quarter, model=model, rule=rule, cutoff=cutoff,
                                 calibration_rows=len(past), evaluation_rows=len(future),
                                 positives=n1, negatives=n0, fp=fp, fn=fn,
                                 balanced_accuracy=1 - (fp / n0 + fn / n1) / 2))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="predictions.csv from run_quarterly.py")
    parser.add_argument("--output", type=Path, help="New CSV path for all evaluation rows")
    args = parser.parse_args()
    results = compare(pd.read_csv(args.predictions, parse_dates=["T0"]))
    results["source_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    if args.output:
        results.to_csv(args.output, index=False, mode="x")
    print(results.drop(columns="source_sha256").to_string(index=False))
