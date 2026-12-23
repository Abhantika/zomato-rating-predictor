# Zomato Restaurant Rating Predictor

Estimates a restaurant's rating from information available before opening: location, cuisine, type, cost and services.

**Data:** Zomato Bangalore Restaurants (Kaggle, himanshupoddar)

**Method:** cleaning, EDA, feature engineering, model comparison with a baseline, Streamlit app.

**Result:** Test R2 about 0.30. Baseline MAE 0.353.

**Limitation:** Food taste and service are not in the data, so predictions are rough estimates.

**Run:** `pip install -r requirements.txt` then `streamlit run app.py`
