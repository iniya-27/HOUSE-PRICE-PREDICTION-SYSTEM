# 🏠 House Price Prediction System

An end-to-end machine learning application that predicts a house's price from its features, with a **Streamlit web app** for live predictions.

**Tools:** Python · Pandas · NumPy · Scikit-learn · Streamlit · Matplotlib · Google Colab · GitHub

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

## Project Structure
```
house-price-prediction/
├── app.py                        # Streamlit web app
├── house_price_prediction.py     # data → clean → explore → train → evaluate → save model
├── house_price_prediction.ipynb  # same, explained step by step (Colab-ready)
├── data/housing.csv              # dataset
├── model/                        # saved model (.pkl) + metrics
├── images/                       # charts
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python house_price_prediction.py     # trains the model and saves it to model/
streamlit run app.py                 # opens the web app in your browser
```
To explore the steps in Colab, upload `house_price_prediction.ipynb` and click **Runtime → Run all**.

## Deploy for free (Streamlit Community Cloud)
1. Push this project to a public GitHub repo (keep the `model/` folder).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose your repo, set the main file to `app.py`, and click **Deploy**.
4. Paste the live link here: **YOUR_APP_LINK**

## Note on the Data
The dataset is **synthetic**, generated inside the code from realistic pricing rules plus random noise, with missing values, duplicates and outliers added on purpose. To use real data, replace the generator with `pd.read_csv(...)` and keep the same column names.

## Future Improvements
- Try Random Forest / Gradient Boosting and compare with Linear Regression
- Train on a real housing dataset
- Add charts of similar houses to the Streamlit app

## Author
**YOUR NAME** · [LinkedIn](https://www.linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/YOUR_USERNAME)

## License
MIT
