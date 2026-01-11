from pathlib import Path
import pandas as pd

from src.data import load_dataset
from src.models import build_models
from src.evaluate import evaluate_testset, compare_with_cv
from src.utils import project_root, ensure_dir
from src.plots import generate_all_plots


def main():
    X_train, X_test, y_train, y_test, dataset_name = load_dataset()

    print(f"\nDataset: {dataset_name}")
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    models = build_models()

    test_rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate_testset(y_test, preds)
        test_rows.append({"Model": name, **metrics})

    test_df = (
        pd.DataFrame(test_rows)
        .set_index("Model")
        .sort_values("RMSE")
    )

    X_full = pd.concat([X_train, X_test], axis=0)
    y_full = pd.concat([y_train, y_test], axis=0)

    cv_df = compare_with_cv(models, X_full, y_full, cv_splits=5)

    out_dir = project_root() / "results"
    ensure_dir(out_dir)

    test_df.to_csv(out_dir / "testset_results.csv")
    cv_df.to_csv(out_dir / "cv_results.csv")

    print("\n=== Test set results (lower RMSE is better) ===")
    print(test_df)

    print("\n=== Cross-validated results (5-fold) ===")
    print(cv_df)

    print(f"\nSaved results to: {out_dir}")

    generate_all_plots(X_full, y_full)


if __name__ == "__main__":
    main()
