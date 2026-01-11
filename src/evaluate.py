import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_testset(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def compare_with_cv(models, X, y, cv_splits=5, random_state=42):
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    scoring = {
        "mse": "neg_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
        )

        mean_mse = -np.mean(scores["test_mse"])
        rows.append({
            "Model": name,
            "CV_RMSE": float(np.sqrt(mean_mse)),
            "CV_MAE": float(-np.mean(scores["test_mae"])),
            "CV_R2": float(np.mean(scores["test_r2"])),
        })

    df = pd.DataFrame(rows).set_index("Model").sort_values("CV_RMSE")
    return df
