import streamlit as st
import plotly.express as px
from model.utils import load_data
from model.train import train_model

st.set_page_config(
    page_title="Decision Tree Regression",
    layout="wide"
)

st.title("House Price Prediction using Decision Tree Regression")

# Sidebar
st.sidebar.header("Hyperparameters")

max_depth = st.sidebar.slider(
    "Max Depth",
    1, 20, 5
)

criterion = st.sidebar.selectbox(
    "Criterion",
    ["squared_error", "friedman_mse"]
)

splitter = st.sidebar.selectbox(
    "Splitter",
    ["best", "random"]
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1, 0.5, 0.2
)

# Load Data
X_train, X_test, y_train, y_test = load_data(test_size)

# Train
model, y_pred, mse, r2 = train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    max_depth,
    criterion,
    splitter
)

# Metrics
st.subheader("Model Performance")
st.success(f"Mean Squared Error: {mse:.2f}")
st.success(f"R² Score: {r2:.4f}")

# Actual vs Predicted
fig = px.scatter(
    x=y_test,
    y=y_pred,
    labels={
        "x": "Actual Prices",
        "y": "Predicted Prices"
    },
    title="Actual vs Predicted"
)

st.plotly_chart(fig)

# Depth vs R²
depths = range(1, 21)
scores = []

for d in depths:
    _, _, _, score = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        d,
        criterion,
        splitter
    )
    scores.append(score)

fig2 = px.line(
    x=list(depths),
    y=scores,
    title="Max Depth vs R² Score"
)

st.plotly_chart(fig2)