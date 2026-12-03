# Sales Prediction Using Python

## Oasis Infobyte Data Science Internship – Task 5

### Project Overview
This project focuses on predicting product sales based on advertising expenditure across three marketing channels: TV, Radio, and Newspaper.

The objective is to understand the relationship between advertising budgets and sales and build machine learning regression models to predict sales.

### Dataset
- **Dataset:** Advertising.csv
- **Source:** [Advertising Dataset – ISLR](https://www.statlearning.com/s/Advertising.csv)
- **Total Records:** 200
- **Features:** TV, Radio, Newspaper
- **Target Variable:** Sales

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### Data Cleaning
The following data-cleaning operations were performed:

- Removed the unnecessary index column.
- Checked for missing values.
- Checked and removed duplicate records if present.
- Verified column data types.
- Checked for invalid negative values.
- Identified outliers in Newspaper advertising expenditure using the IQR method.
- Retained valid outliers instead of removing them.

### Exploratory Data Analysis (EDA)
The following visualizations were created:

- Pairplot to understand relationships between features.
- Scatter plots for TV, Radio, and Newspaper advertising against Sales.
- Correlation matrix heatmap.
- Boxplots to identify potential outliers.

### Machine Learning Models

Two regression algorithms were implemented:

**1. Linear Regression**
- Used as the baseline regression model.
- Learned the relationship between advertising expenditure and sales.

**2. Random Forest Regressor**
- Used an ensemble of decision trees.
- Captured more complex relationships between advertising features and sales.

### Model Evaluation

Models were evaluated using:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Coefficient of Determination

### Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 1.4608 | 1.7816 | 0.8994 |
| Random Forest | 0.6201 | 0.7686 | 0.9813 |

Random Forest performed better on the test dataset, achieving an R² score of approximately 98.13%.

### Residual Analysis
A residual plot was generated for the Random Forest model to examine the differences between actual and predicted sales values.

### Feature Importance
Random Forest feature importance was used to compare the contribution of TV, Radio, and Newspaper advertising features to the model's predictions.

### Project Structure

```text
DataScience-Task5-SalesPrediction/
│
├── Advertising.csv
├── sales_prediction.py
├── README.md
└── screenshots/
    ├── pairplot.png
    ├── scatter_plots.png
    ├── correlation_heatmap.png
    ├── boxplots.png
    ├── residual_plot.png
    └── feature_importance.png
```

### How to Run the Project

**1. Install the required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**2. Run the Python script**

```bash
python sales_prediction.py
```

### Conclusion
This project demonstrates how machine learning regression algorithms can be used to predict product sales based on advertising expenditure.

Among the two models tested, Random Forest achieved better performance than Linear Regression on the selected test split.

The project also provided practical experience in data cleaning, exploratory data analysis, regression modelling, model evaluation, residual analysis, and feature importance.

---

**Internship:** Oasis Infobyte  
**Track:** Data Science  
**Task:** Task 5 – Sales Prediction Using Python