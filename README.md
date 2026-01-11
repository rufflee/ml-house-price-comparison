# House Price Prediction: Model Comparison

## Research Question
Which regression model provides the best predictive performance for house prices:
Linear Regression, Ridge Regression, Lasso Regression, Random Forest, or Gradient Boosting?

## Setup

### Create environment

Using `pip` and `venv`:

```bash
python -m venv venv
source venv/bin/activate    # macOS / Linux
.\venv\Scripts\Activate     # Windows

Install dependencies:

pip install -r requirements.txt

Usage

Run the main entry point:

python main.py

Expected output:

    Printed comparison of model performance on the test set

    Cross-validated evaluation metrics

    Saved result files and plots in the results/ directory

Project Structure

ml-house-price-comparison/
├── main.py                  # Main entry point
├── src/                      # Source code
│   ├── __init__.py
│   ├── data.py               # Data loading and preprocessing
│   ├── models.py             # Model definitions and training
│   ├── evaluate.py           # Evaluation metrics
│   └── utils.py              # Helper functions
├── data/
│   └── raw/                  # Original data (dataset fetched programmatically)
├── results/
│   ├── testset_results.csv   # Test set evaluation metrics
│   ├── cv_results.csv        # Cross-validation results
│   └── plots/                # Generated figures
├── requirements.txt          # Pip dependencies
├── environment.yml           # Conda environment
├── README.md                 # Setup and usage instructions
└── AI_USAGE.md               # AI tools usage declaration

Results

    Random Forest achieves the lowest RMSE and highest R²

    Gradient Boosting performs competitively but slightly worse

    Linear, Ridge, and Lasso Regression show substantially higher prediction errors

    Cross-validation confirms the robustness of the model ranking

Requirements

    Python 3.10+

    scikit-learn

    pandas

    numpy

    matplotlib

