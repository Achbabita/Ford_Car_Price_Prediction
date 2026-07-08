# Ford Prediction Project

This project explores a Ford car dataset and builds a simple linear regression model to predict car prices based on various features such as year, mileage, engine size, tax, mpg, and categorical attributes like model, transmission, and fuel type.

## Project Overview

The notebook performs:
- Data loading and initial inspection
- Exploratory Data Analysis (EDA)
- Visualization of relationships between features and price
- Data preprocessing using encoding techniques
- Model training using Linear Regression
- Evaluation using R-squared and Adjusted R-squared metrics

## Objective

The goal of this project is to understand how different car features influence price and to create a predictive model that estimates vehicle price.

## Result

The notebook compares two preprocessing approaches for predicting car prices using Linear Regression and evaluates their performance on the test set.

### Model Performance Summary

| Preprocessing Approach | Model | Adjusted R² | Observation |
| --- | --- | ---: | --- |
| One-Hot Encoding | Linear Regression | 0.8393 | Stronger predictive performance |
| Label Encoding | Linear Regression | 0.7307 | Good performance, but weaker than one-hot encoding |

From the notebook results, the one-hot encoded model achieved a better fit and produced stronger predictive performance than the label-encoded model.

## Outputs

The project produces the following outcomes:
- Exploratory data analysis visualizations such as histograms, boxplots, and scatterplots
- Correlation heatmap showing feature relationships with price
- Preprocessed datasets using one-hot encoding and label encoding
- Trained Linear Regression models
- Evaluation metrics including R-squared and Adjusted R-squared
- Predictions of vehicle prices based on the input features

## Files

- `ford.ipynb` – Main Jupyter Notebook containing the full workflow
- `ford.csv` – Dataset used for analysis and modeling

## Dataset Description

The dataset contains information about Ford vehicles, including features such as:
- `price` – Target variable
- `year`
- `mileage`
- `tax`
- `mpg`
- `engineSize`
- `model`
- `transmission`
- `fuelType`

## Technologies Used

- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## How to Run

1. Open the notebook in Jupyter Notebook or VS Code.
2. Make sure the required libraries are installed:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Run the cells in order.

> Note: The notebook currently reads the dataset using a Colab-style path (`/content/ford.csv`). If you are running it locally, update the path to the local CSV file location.


# Ford_Car_Price_Prediction
