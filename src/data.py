from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def load_dataset(test_size: float = 0.2, random_state: int = 42):
    dataset = fetch_california_housing(as_frame=True)

    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test, "California Housing"
