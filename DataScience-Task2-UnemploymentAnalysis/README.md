# Unemployment Analysis with Python

## Project Overview
This project analyzes unemployment trends in India using Python. It explores unemployment rates across different regions, compares rural and urban unemployment, studies changes during the COVID-19 period, and applies machine learning regression models to estimate unemployment rates.

## Dataset
**Dataset:** Unemployment in India

The dataset contains information about:
- Region
- Date
- Frequency
- Estimated Unemployment Rate (%)
- Estimated Employed
- Estimated Labour Participation Rate (%)
- Area (Rural/Urban)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Exploratory Data Analysis
The project includes:
- Unemployment rate distribution
- Rural vs Urban unemployment comparison
- Average unemployment rate by region
- Monthly unemployment trends
- Pre-COVID vs COVID-period comparison
- Top 10 regions with highest unemployment
- Correlation heatmap
- Labour participation rate analysis

## Machine Learning Models

Two regression models were implemented:

1. Linear Regression
2. Random Forest Regression

### Model Evaluation

| Model | MAE | MSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 5.44 | 84.96 | 0.413 |
| Random Forest | 3.79 | 45.32 | 0.687 |

Random Forest performed better than Linear Regression on the test dataset.

## Key Findings
- Average unemployment rate was approximately 11.79%.
- Average unemployment during the COVID period was approximately 17.77%.
- Pre-COVID average unemployment was approximately 9.51%.
- Estimated Employed was the most important feature in the Random Forest model.
- Random Forest achieved a better R² score than Linear Regression.

## Project Structure

```text
DataScience-Task2-UnemploymentAnalysis/
│
├── Unemployment in India.csv
├── unemployment_analysis.py
├── README.md
└── screenshots/
```

## How to Run
1. Install the required Python libraries.
2. Place the dataset in the project folder.
3. Run `unemployment_analysis.py`.

## Conclusion
This project demonstrates how Python and machine learning can be used to analyze unemployment patterns in India and estimate unemployment rates using available employment and regional indicators.