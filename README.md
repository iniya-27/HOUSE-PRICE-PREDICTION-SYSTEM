# 🏠 House Price Prediction System

An end-to-end machine learning application that predicts a house's price from its features, with a **Streamlit web app** for live predictions.

🔗 **Live app:** YOUR_APP_LINK

**Tools:** Python · Pandas · NumPy · Scikit-learn · Streamlit · Matplotlib · GitHub

## What I did
- Loaded a housing dataset (3,000 listings) and **cleaned** it: removed duplicates, filled missing values (median / most common), removed outliers
- **Explored** the data to find which features drive price
- Trained a **Linear Regression** model inside a Scikit-learn Pipeline (one-hot encoding + regression)
- Evaluated it with R², MAE, RMSE and 5-fold cross-validation
- **Saved the model** with joblib and built a **Streamlit UI** that loads it and predicts prices

## Results
| Metric | Value |
|---|---|
| R² score | **0.936** |
| MAE (average error) | **₹8.2 lakhs** |
| RMSE | ₹10.3 lakhs |
| 5-fold CV R² | 0.945 |
| Baseline MAE (always guess the average) | ₹32.9 lakhs |

The model's error is about **4× smaller than simply guessing the average price**.

**What the model learned:** +1 sq ft adds about ₹5,400 · each year of age lowers the price by ~₹0.9 lakh · each km from the metro lowers it by ~₹2.5 lakhs · parking adds ~₹5 lakhs.

![EDA](images/01_eda_overview.png)

| Actual vs predicted | Feature impact |
|---|---|
| ![actual vs predicted](images/02_actual_vs_predicted.png) | ![feature impact](images/03_feature_impact.png) |


## How to Run
```bash
pip install -r requirements.txt
python house_price_prediction.py     # trains the model and saves it to model/
streamlit run app.py                 # opens the web app in your browser
```

## Deployment
The app is deployed for free on **Streamlit Community Cloud** from this repository (main file: `app.py`).

## Note on the Data
The dataset is **synthetic**, generated inside the code from realistic pricing rules plus random noise, with missing values, duplicates and outliers added on purpose. To use real data, replace the generator with `pd.read_csv(...)` and keep the same column names.

## Future Improvements
- Try Random Forest / Gradient Boosting and compare with Linear Regression
- Train on a real housing dataset
- Add charts of similar houses to the Streamlit app

## Author
**Iniya** · [GitHub](https://github.com/iniya-27)
