import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Title
st.title("📺 Advertising Sales Prediction App")
st.write("Simple Linear Regression using TV Budget")

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("advertising (2).csv")
    return data

data = load_data()

# Show dataset
st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

# Select Feature (TV only for Simple Linear Regression)
X = data[['TV']]
y = data['Sales']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
st.subheader("📈 Model Performance")
st.write("MAE:", mean_absolute_error(y_test, y_pred))
st.write("MSE:", mean_squared_error(y_test, y_pred))
st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Plot
st.subheader("📉 Regression Plot")
fig, ax = plt.subplots()
ax.scatter(X_test, y_test, color='blue')
ax.plot(X_test, y_pred, color='red')
ax.set_xlabel("TV Budget")
ax.set_ylabel("Sales")
st.pyplot(fig)

# Prediction Section
st.subheader("🔮 Predict Sales")

tv_budget = st.number_input("Enter TV Advertising Budget:", min_value=0.0)

if st.button("Predict"):
    prediction = model.predict([[tv_budget]])
    st.success(f"Predicted Sales: {prediction[0]:.2f}")