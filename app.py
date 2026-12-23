import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Restaurant Rating Predictor", page_icon="🍽️")
CATS = ["location", "main_cuisine", "main_type"]

@st.cache_resource
def train():
    data = pd.read_csv("zomato_clean.csv")
    X = pd.get_dummies(data.drop(columns="rating"), columns=CATS, dtype=int)
    name = open("model_name.txt").read().strip()
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42),
    }
    model = models[name].fit(X, data["rating"])
    return data, model, X.columns

data, model, columns = train()

st.title("🍽️ Restaurant Rating Predictor")
st.caption("Based on Bangalore Zomato data. Estimates only.")

location = st.selectbox("Location", sorted(data["location"].unique()))
cuisine = st.selectbox("Main cuisine", sorted(data["main_cuisine"].unique()))
rtype = st.selectbox("Restaurant type", sorted(data["main_type"].unique()))
cost = st.slider("Cost for two (₹)", 100, 3000, 500, step=50)
count = st.slider("Number of cuisines", 1, 8, 2)
online = st.checkbox("Online ordering")
booking = st.checkbox("Table booking")

if st.button("Predict rating", type="primary"):
    row = pd.DataFrame([{"online_order": int(online), "book_table": int(booking),
                         "cost_for_two": cost, "cuisine_count": count,
                         "location": location, "main_cuisine": cuisine, "main_type": rtype}])
    row = pd.get_dummies(row, columns=CATS, dtype=int).reindex(columns=columns, fill_value=0)
    st.metric("Predicted rating", f"{model.predict(row)[0]:.1f} / 5")
