import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import NUM, SEED

THRESHOLD = 0.50


def derive(x):
    out = x.copy()
    out["zero_balance"] = np.where(x.balance.isna(), np.nan, (x.balance == 0).astype(float))
    out["products"] = x.products_number.map({1: "one", 2: "two", 3: "three+", 4: "three+"})
    return out


def pipeline(model, extra=True):
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([
        ("num", num, NUM + (["zero_balance"] if extra else [])),
        ("cat", cat, ["country"] + (["products"] if extra else []))])
    make_features = FunctionTransformer(derive) if extra else "passthrough"
    return Pipeline([("derive", make_features), ("prep", prep), ("model", model)])


def candidates():
    opts = dict(class_weight="balanced", random_state=SEED)
    models = {"dummy": pipeline(DummyClassifier(strategy="most_frequent"), False)}
    for c in (0.1, 1, 10):
        models[f"logit_{c}"] = pipeline(LogisticRegression(C=c, max_iter=1000, **opts))
    for depth in (3, 5, 8):
        models[f"tree_{depth}"] = pipeline(DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=20, **opts))
    for depth in (5, 9, None):
        models[f"forest_{depth}"] = pipeline(RandomForestClassifier(
            n_estimators=100, max_depth=depth, min_samples_leaf=5, n_jobs=1, **opts))
    models["logit_1_raw"] = pipeline(LogisticRegression(C=1, max_iter=1000, **opts), False)
    return models


def metrics(y, score, threshold=THRESHOLD):
    pred = score >= threshold
    return dict(precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, score), ap=average_precision_score(y, score),
                contacts=float(pred.mean()))


def meets(m):
    return bool(m["recall"] >= .60 and m["precision"] >= .50 and m["contacts"] <= .25)


def rank(results):
    return pd.DataFrame(results).sort_values(
        ["eligible", "f1", "recall", "name"], ascending=[False, False, False, True])
