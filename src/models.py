from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

def build_models(random_state: int = 42):
    models = {}

    # Linear family (scaled)
    models["LinearRegression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    models["Ridge"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0, random_state=random_state))
    ])

    models["Lasso"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=0.001, random_state=random_state, max_iter=20000))
    ])

    # Tree family (no scaling needed)
    models["RandomForest"] = RandomForestRegressor(
        n_estimators=300, random_state=random_state, n_jobs=-1
    )

    models["GradientBoosting"] = GradientBoostingRegressor(
        random_state=random_state
    )

    return models
