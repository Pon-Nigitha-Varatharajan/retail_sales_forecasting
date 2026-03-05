# Retail Sales Forecasting and Inventory Planning

A multi-store retail demand forecasting system built using Walmart historical sales data.  
The project predicts weekly store-level sales, compares classical time series forecasting with machine learning models, automatically selects the best model per store, and generates inventory recommendations for the next 12 weeks.

---

## Project Objective

Retail businesses need accurate demand forecasts to avoid:

- stockouts
- overstocking
- poor holiday planning
- inefficient inventory allocation

This project solves that by forecasting future weekly sales for each store and converting forecasts into inventory plans using safety stock logic.

---

## Dataset

Dataset used: Walmart Store Sales Forecasting Dataset

Files used:

- train.csv
- features.csv
- stores.csv

Data period:

2010-02-05 to 2012-10-26

Coverage:

- 45 stores
- 81 departments
- 421,570 records

---

## Tech Stack

### Programming
- Python

### Development Environment
- VS Code

### Libraries
- pandas
- numpy
- matplotlib
- statsmodels
- xgboost
- scikit-learn
- joblib
- streamlit

---

## Project Pipeline

### 1. Data Loading and Merging

Merged:

- sales data
- store metadata
- external features

Combined into a single cleaned dataset.

Output:

data/processed/cleaned.parquet

---

### 2. Store-Level Aggregation

Weekly sales aggregated per store.

Output:

data/processed/store_level_ts.parquet

---

### 3. Exploratory Data Analysis

Generated:

- overall sales trend
- holiday vs non-holiday comparison

Saved in:

reports/figures/

---

### 4. Time Series Decomposition

Applied STL decomposition to visualize:

- trend
- seasonality
- residual components

Performed for Store 1 as representative visualization.

---

### 5. Forecasting Models

Two forecasting approaches were trained independently for each store.

---

## Model 1: SARIMA

Used seasonal time series forecasting.

Model:

SARIMA (1,1,1)(1,1,1,52)

Used for:

- trend capture
- seasonality modeling

Outputs:

- RMSE
- MAE
- residual standard deviation

---

## Model 2: XGBoost

Used lag-based supervised learning.

Features:

- lag_1
- lag_2
- lag_4
- lag_12
- rolling_mean_4
- rolling_std_4
- month
- weekofyear

Used for nonlinear demand behavior.

---

## Automatic Model Selection

Best model selected per store using RMSE.

Result:

- XGBoost selected for 35 stores
- SARIMA selected for 10 stores

Output:

data/processed/best_model_per_store.csv

---

## Forecast Generation

Generated 12-week forecasts for all stores using the selected best model.

Output:

data/processed/bestmodel_forecast_12w_all_stores.csv

---

## Inventory Planning

Converted forecasts into inventory recommendations using:

Recommended Stock = Forecast + Safety Stock

Safety Stock formula:

Safety Stock = Z × Residual Std

Used service level:

95% (Z = 1.65)

Output:

data/processed/bestmodel_inventory_plan_12w_all_stores.csv

---

## Key Results

- Built forecasting pipeline across 45 stores
- Compared statistical vs machine learning forecasting
- Automated best-model selection
- Produced business-ready inventory plan

---

## Streamlit Dashboard

Interactive dashboard includes:

- store selector
- forecast visualization
- inventory recommendation
- model comparison

Run:

streamlit run app/app.py

---

## Project Folder Structure

retail-sales-forecasting/
│
├── data/
├── models/
├── reports/
├── src/
├── app/
├── main.py
├── requirements.txt
└── README.md

---

## How to Run

### Create environment

python3 -m venv venv

### Activate

source venv/bin/activate

### Install packages

pip install -r requirements.txt

### Run project

python main.py

### Run dashboard

streamlit run app/app.py

---

## Resume Highlights

- Built multi-store retail sales forecasting pipeline using Walmart historical sales data
- Trained SARIMA and XGBoost models across 45 stores
- Implemented automated model selection using RMSE
- Generated 12-week inventory planning system with safety stock

---

## Future Improvements

- Add holiday-aware forecasting
- Hyperparameter tuning
- Department-level forecasting
- Deep learning models (LSTM / Temporal Fusion Transformer)