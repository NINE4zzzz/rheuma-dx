"""Debug: reproduce the OOF probability shape issue."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data.preprocessing import get_feature_target, load_splits
from src.models.evaluation import encode_target
from src.models.train_experiments import build_estimator

train, _, _ = load_splits()
X, y = get_feature_target(train)
y_enc = encode_target(y)
print("y unique:", np.unique(y_enc), "counts:", np.bincount(y_enc))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
params = {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced"}
est = build_estimator("random_forest", params)
proba = cross_val_predict(est, X, y_enc, cv=cv, method="predict_proba", n_jobs=1)
print("proba shape:", proba.shape)
