# %% [markdown]
# # 🏠 Week 4 — House Price Prediction System
# **Goal:** build an end-to-end ML application that predicts a house's price from its features.
#
# **Tools:** Python · Pandas · NumPy · Scikit-learn · Streamlit · Google Colab · GitHub
#
# **Pipeline:** Load data → Clean → Explore → Train Linear Regression → Evaluate → Save the model → Use it in a Streamlit app (`app.py`)

# %%
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
for folder in ("data", "model", "images"):
    Path(folder).mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Create & load the housing data
# The dataset is **synthetic**: 3,000 Chennai-style property listings, with prices in **₹ lakhs**. It is built from realistic rules
# (bigger area, better locality, newer age and a closer metro all raise the price) plus random noise.
# Some mess is added on purpose: missing values, duplicate rows and typo outliers, so there is real cleaning to do.
#
# To use a real dataset, replace this cell with `raw = pd.read_csv("your_file.csv")` and keep the same column names.

# %%
rng = np.random.default_rng(11)
n = 3000
premium = {"T Nagar": 70, "Adyar": 60, "Anna Nagar": 50, "Velachery": 25, "Porur": 15, "OMR": 10, "Tambaram": -10}
location = rng.choice(list(premium), n, p=[.10, .12, .14, .18, .12, .20, .14])
area = np.clip(rng.normal(1400, 500, n), 450, 3200).round()
bedrooms = np.clip(np.round(area / 650 + rng.normal(0, .6, n)), 1, 5).astype(int)
bathrooms = np.clip(bedrooms - rng.integers(0, 2, n) + (rng.random(n) < .2), 1, 5).astype(int)
age = rng.integers(0, 31, n)
parking = rng.integers(0, 2, n)
furnishing = rng.choice(["Unfurnished", "Semi-furnished", "Fully-furnished"], n, p=[.4, .4, .2])
metro = np.round(rng.uniform(.2, 10, n), 1)
furn_bonus = pd.Series(furnishing).map({"Unfurnished": 0, "Semi-furnished": 3, "Fully-furnished": 6}).values
price = (np.array([premium[l] for l in location]) + .055 * area + 3.5 * bedrooms + 3 * bathrooms
         - .9 * age + 5 * parking + furn_bonus - 2.5 * metro + rng.normal(0, 10, n)).clip(min=15).round(1)

raw = pd.DataFrame({"location": location, "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
                    "age_years": age.astype(float), "parking": parking, "furnishing": furnishing,
                    "metro_distance_km": metro, "price_lakhs": price})
# --- inject realistic mess ---
raw.loc[rng.choice(n, 90, replace=False), "age_years"] = np.nan
raw.loc[rng.choice(n, 60, replace=False), "bathrooms"] = np.nan
raw.loc[rng.choice(n, 45, replace=False), "furnishing"] = np.nan
raw.loc[rng.choice(n, 12, replace=False), "area_sqft"] *= 10          # typo outliers
raw = pd.concat([raw, raw.sample(40, random_state=1)], ignore_index=True)   # duplicates
raw.to_csv("data/housing.csv", index=False)

raw = pd.read_csv("data/housing.csv")
print("Shape:", raw.shape)
raw.head()

# %% [markdown]
# ## 2. Inspect data quality

# %%
print(raw.isna().sum().to_string())
print("\nDuplicate rows:", raw.duplicated().sum())
raw.describe().round(1)

# %% [markdown]
# ## 3. Clean the data
# Remove duplicates → fill missing numbers with the **median** and missing categories with the **most common value** → remove extreme **area outliers** (typos like 15,000 sq ft flats).

# %%
df = raw.drop_duplicates().copy()
for col in ["age_years", "bathrooms"]:
    df[col] = df[col].fillna(df[col].median())
df["furnishing"] = df["furnishing"].fillna(df["furnishing"].mode()[0])
df["bathrooms"] = df["bathrooms"].astype(int)

q1, q3 = df["area_sqft"].quantile([.25, .75])
iqr = q3 - q1
mask = df["area_sqft"].between(q1 - 3 * iqr, q3 + 3 * iqr)
print(f"{len(raw):,} rows -> {mask.sum():,} rows  ({len(raw) - mask.sum()} removed: duplicates + outliers)")
df = df[mask].reset_index(drop=True)
print("Missing values left:", int(df.isna().sum().sum()))

# %% [markdown]
# ## 4. Explore the data — which features matter?

# %%
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ax[0, 0].hist(df["price_lakhs"], bins=35, color="#4f8cff")
ax[0, 0].set(title="Price distribution", xlabel="Price (₹ lakhs)", ylabel="Houses")

by_loc = df.groupby("location")["price_lakhs"].mean().sort_values()
ax[0, 1].barh(by_loc.index, by_loc.values, color="#f59e0b")
ax[0, 1].set(title="Average price by location", xlabel="₹ lakhs")

ax[1, 0].scatter(df["area_sqft"], df["price_lakhs"], s=6, alpha=.4, color="#34d399")
ax[1, 0].set(title="Area vs price", xlabel="Area (sq ft)", ylabel="Price (₹ lakhs)")

num_cols = ["area_sqft", "bedrooms", "bathrooms", "age_years", "parking", "metro_distance_km", "price_lakhs"]
corr = df[num_cols].corr()
im = ax[1, 1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax[1, 1].set_xticks(range(len(num_cols)), [c.replace("_", "\n") for c in num_cols], fontsize=7)
ax[1, 1].set_yticks(range(len(num_cols)), [c.replace("_", " ") for c in num_cols], fontsize=8)
ax[1, 1].set_title("Correlation heatmap")
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax[1, 1].text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
plt.tight_layout(); plt.savefig("images/01_eda_overview.png", dpi=120); plt.show()

print("Correlation with price:")
print(corr["price_lakhs"].drop("price_lakhs").sort_values(ascending=False).round(2).to_string())

# %% [markdown]
# **Insights:** area is the strongest driver of price, followed by locality (T Nagar, Adyar and Anna Nagar are the priciest). Older houses and homes far from the metro sell for less.

# %% [markdown]
# ## 5. Train the Linear Regression model
# Text columns (`location`, `furnishing`) are converted to numbers with one-hot encoding. The encoder and the model are bundled into one **Pipeline**, so the same steps run automatically when we predict later.

# %%
features = ["location", "area_sqft", "bedrooms", "bathrooms", "age_years", "parking", "furnishing", "metro_distance_km"]
X, y = df[features], df["price_lakhs"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["location", "furnishing"])],
                         remainder="passthrough")
model = Pipeline([("prep", prep), ("reg", LinearRegression())]).fit(X_train, y_train)
print("Trained on", len(X_train), "houses, testing on", len(X_test))

# %% [markdown]
# ## 6. Evaluate the model

# %%
pred = model.predict(X_test)
r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), y_train.mean()))
cv = cross_val_score(model, X, y, cv=5, scoring="r2")

print(f"R² score          : {r2:.3f}   (1.0 = perfect)")
print(f"MAE               : ₹{mae:.1f} lakhs  (average error)")
print(f"RMSE              : ₹{rmse:.1f} lakhs")
print(f"Baseline MAE      : ₹{baseline_mae:.1f} lakhs  (if we always guessed the average price)")
print(f"5-fold CV R²      : {cv.mean():.3f} ± {cv.std():.3f}")

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, pred, s=8, alpha=.5, color="#4f8cff")
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
ax.plot(lims, lims, "r--", label="Perfect prediction")
ax.set(title=f"Actual vs predicted price (R² = {r2:.2f})", xlabel="Actual (₹ lakhs)", ylabel="Predicted (₹ lakhs)")
ax.legend(); plt.tight_layout(); plt.savefig("images/02_actual_vs_predicted.png", dpi=120); plt.show()

# %% [markdown]
# ## 7. What does the model learn?
# Each coefficient says how much the price changes when that feature goes up by one unit (others fixed).

# %%
coefs = pd.Series(model.named_steps["reg"].coef_,
                  index=[c.split("__")[1] for c in model.named_steps["prep"].get_feature_names_out()])
numeric = ["area_sqft", "bedrooms", "bathrooms", "age_years", "parking", "metro_distance_km"]
print(f"+1 sq ft        : +₹{coefs['area_sqft'] * 100000:,.0f}")
print(f"+1 year of age  : {coefs['age_years']:+.2f} lakhs")
print(f"+1 km to metro  : {coefs['metro_distance_km']:+.2f} lakhs")
print(f"Parking         : {coefs['parking']:+.2f} lakhs")

impact = (coefs[numeric] * X_train[numeric].std()).sort_values()       # effect of a 1-std-dev change
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(impact.index, impact.values, color=["#f87171" if v < 0 else "#34d399" for v in impact.values])
ax.set(title="Feature impact on price (1 std-dev change)", xlabel="Change in price (₹ lakhs)")
plt.tight_layout(); plt.savefig("images/03_feature_impact.png", dpi=120); plt.show()

# %% [markdown]
# ## 8. Save the trained model
# `joblib` stores the whole pipeline in one file, which the Streamlit app loads later. The metrics are saved too, so the app can show them.

# %%
joblib.dump(model, "model/house_price_model.pkl")
json.dump({"r2": round(r2, 3), "mae": round(mae, 1), "rmse": round(rmse, 1), "houses": len(df)},
          open("model/metrics.json", "w"))

loaded = joblib.load("model/house_price_model.pkl")       # load it back and check
print("Saved & reloaded OK:", np.allclose(loaded.predict(X_test), pred))

# %% [markdown]
# ## 9. Predict the price of a new house

# %%
new_house = pd.DataFrame([{"location": "Adyar", "area_sqft": 1500, "bedrooms": 3, "bathrooms": 2,
                           "age_years": 5, "parking": 1, "furnishing": "Semi-furnished", "metro_distance_km": 1.5}])
p = loaded.predict(new_house)[0]
print(f"Predicted price: ₹{p:.1f} lakhs  (≈ ₹{p / 100:.2f} crore)")

# %% [markdown]
# ## 10. Run the web app
# The trained model is used by the Streamlit app in **`app.py`**. Run `streamlit run app.py` in a terminal (see the README), or deploy it free on Streamlit Community Cloud.
