# Sales Prediction using Python

## Overview
A predictive analytics project that forecasts product sales based on advertising expenditure across TV, Radio, and Newspaper channels, providing actionable insights for marketing budget allocation. Completed as part of my Data Science Internship at **CodeAlpha**.

## Tech Stack
- **Python 3.x**
- **Pandas & NumPy** (Data cleaning & statistical summary)
- **Scikit-Learn** (Linear Regression, Random Forest Regressor & feature importance)
- **Matplotlib & Seaborn** (Correlation heatmap & channel impact plots)

## Project Workflow
1. Cleaned the advertising dataset and analyzed correlations between ad spend channels and sales (`sales_correlation.png`).
2. Trained and compared **Linear Regression** and **Random Forest Regressor** models using R² and RMSE metrics.
3. Extracted marketing channel feature importances to identify which advertising medium drives the highest sales impact (`channel_importance.png`).

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python sales_prediction.py
```
