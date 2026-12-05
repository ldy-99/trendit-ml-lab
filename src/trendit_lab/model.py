"""전처리도 train에서만 fit한다. 검증/시험에서는 transform만 한다."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import validate_features

GROWTH_24H = "view_growth_24h_log"


def _pipeline(estimator, numeric, categorical):
    # 학습할 때 수치 열의 평균·표준편차와 카테고리별 열을 정한다. 예측할 때는 같은 변환을 적용한다.
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])


def build_forest(config, *, include_24h_growth=False):
    numeric, categorical = config["numeric_features"], config["categorical_features"]
    validate_features(numeric, categorical)
    # 진입 때는 하루 뒤 조회수를 알 수 없다. 24시간 뒤에 예측하는 모델에만 성장량을 추가한다.
    if include_24h_growth:
        numeric = [*numeric, GROWTH_24H]
    forest = RandomForestClassifier(**config["forest"], random_state=config["seed"])
    return _pipeline(forest, numeric, categorical)


def build_models(config):
    numeric, categorical = config["numeric_features"], config["categorical_features"]
    validate_features(numeric, categorical)

    # 순서가 동률 처리 규칙이다. Dummy도 후보에 포함해 개선이 없으면 그대로 선택한다.
    return {
        "dummy": _pipeline(DummyClassifier(strategy="prior", random_state=config["seed"]),
                           numeric, categorical),
        "logistic": _pipeline(LogisticRegression(**config["logistic"], random_state=config["seed"]),
                              numeric, categorical),
        "random_forest": build_forest(config),
    }


def evaluate(y, probability, threshold):
    # 예측 확률이 0.43이면 임계값 0.5에서 판정은 0이다. 정확도·혼동행렬에는 이 판정을,
    # 순위를 평가하는 ROC AUC와 확률 오차를 평가하는 로그 손실에는 원래 확률을 넘긴다.
    prediction = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, probability)),
        "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
    }


def positive_probability(model, X):
    positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(X)[:, positive_index]
