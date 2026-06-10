import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="Sales Prediction App", layout="wide")

st.title("📊 AI Sales Prediction System")
st.write("Predict sales based on advertising channels (TV, Radio, Newspaper).")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("Advertising.csv")
    return df

df = load_data()

st.subheader("📁 Dataset Preview")
st.dataframe(df)

# ---------------- SIDEBAR INPUT ----------------
st.sidebar.header("📌 Predict Sales")

tv = st.sidebar.number_input("TV Advertising", min_value=0.0, value=100.0)
radio = st.sidebar.number_input("Radio Advertising", min_value=0.0, value=20.0)
newspaper = st.sidebar.number_input("Newspaper Advertising", min_value=0.0, value=10.0)

# ---------------- MODEL TRAINING ----------------
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# ---------------- PREDICTION ----------------
input_data = np.array([[tv, radio, newspaper]])
prediction = model.predict(input_data)[0]

st.subheader("🔮 Prediction Result")
st.success(f"Estimated Sales: {prediction:.2f}")

# ---------------- VISUALIZATION ----------------
st.subheader("📈 TV Advertising vs Sales")

fig, ax = plt.subplots()
ax.scatter(df['TV'], df['Sales'], color='blue')

ax.set_xlabel("TV Advertising")
ax.set_ylabel("Sales")
st.pyplot(fig)

# ---------------- INSIGHTS ----------------
st.subheader("📌 Business Insights")

st.info("""
- TV ads have strongest impact on sales  
- Radio contributes moderate effect  
- Newspaper has weakest impact  
- Model helps optimize marketing budget  
""")