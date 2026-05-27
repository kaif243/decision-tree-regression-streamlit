from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle


def train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    max_depth,
    criterion,
    splitter
):
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        criterion=criterion,
        splitter=splitter,
        random_state=42
    )

    model.fit(X_train, y_train)

    with open("model/tree_model.pkl", "wb") as f:
        pickle.dump(model, f)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, y_pred, mse, r2