import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import pickle


def load_data(test_size):
    df = pd.read_csv("data/housing.csv")

    # Remove empty columns
    df = df.dropna(axis=1, how="all")

    # Target column
    y = df["median_house_value"]

    # Features
    X = df.drop("median_house_value", axis=1)

    # Convert categorical column
    X = pd.get_dummies(X)

    # Handle missing values
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    with open("model/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    return X_train, X_test, y_train, y_test