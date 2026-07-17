# Predictive Analytics Using Historical Data

## Project Overview
This project builds a Machine Learning model to predict house sale prices using historical housing data. The dataset is cleaned, preprocessed, and used to train a Linear Regression model.

## Objectives
- Clean and preprocess historical data
- Build a predictive model using Linear Regression
- Evaluate model performance
- Visualize actual vs predicted house prices

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Dataset
- HousePrices.csv
- Total Records: 1460
- Total Features: 81

## Steps Performed
1. Loaded the dataset.
2. Removed columns with excessive missing values.
3. Filled missing numeric values with the median.
4. Converted categorical data into numerical format using one-hot encoding.
5. Split the dataset into training and testing sets.
6. Trained a Linear Regression model.
7. Predicted house sale prices.
8. Evaluated the model using R² Score, MAE, and MSE.
9. Visualized Actual vs Predicted House Prices.

## Model Performance
- R² Score: 0.8773
- Mean Absolute Error (MAE): 20572.55
- Mean Squared Error (MSE): 941452175.33

## Project Structure

Predictive_Analytics/
│── HousePrices.csv
│── predictive_analytics.py
│── README.md
│── requirements.txt

## Outcome
This project demonstrates predictive analytics using historical data and provides experience in data preprocessing, regression modeling, model evaluation, and visualization.