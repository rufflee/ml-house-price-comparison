from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_rmse_bars(test_results_path: Path, save_dir: Path):
    df = pd.read_csv(test_results_path, index_col=0)

    plt.figure()
    df["RMSE"].sort_values().plot(kind="bar")
    plt.ylabel("RMSE")
    plt.title("Test Set RMSE by Model")
    plt.tight_layout()

    out_path = save_dir / "rmse_test_comparison.png"
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_cv_rmse_bars(cv_results_path: Path, save_dir: Path):
    df = pd.read_csv(cv_results_path, index_col=0)

    plt.figure()
    df["CV_RMSE"].sort_values().plot(kind="bar")
    plt.ylabel("CV RMSE")
    plt.title("Cross-Validated RMSE by Model (5-fold)")
    plt.tight_layout()

    out_path = save_dir / "rmse_cv_comparison.png"
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_target_distribution(X, y, save_dir: Path):
    plt.figure()
    plt.hist(y, bins=30)
    plt.xlabel("Median House Value")
    plt.ylabel("Frequency")
    plt.title("Distribution of House Prices")
    plt.tight_layout()

    out_path = save_dir / "target_distribution.png"
    plt.savefig(out_path, dpi=300)
    plt.close()


def generate_all_plots(X, y):
    base_dir = Path(__file__).resolve().parents[1]
    results_dir = base_dir / "results"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    test_results_path = results_dir / "testset_results.csv"
    cv_results_path = results_dir / "cv_results.csv"

    plot_rmse_bars(test_results_path, plots_dir)
    plot_cv_rmse_bars(cv_results_path, plots_dir)
    plot_target_distribution(X, y, plots_dir)

    print("Plots saved to:", plots_dir)
