# Car Price Prediction

## Project Overview
This project predicts the selling price of a used car using Machine Learning regression algorithms. It uses the Vehicle Dataset from CarDekho and analyzes different factors that influence car prices.

## Dataset
- Dataset: Vehicle Dataset from CarDekho
- Total Records: 301
- Total Features: 9
- Target Variable: `Selling_Price`

### Features
- Car Name
- Manufacturing Year
- Present Price
- Kilometres Driven
- Fuel Type
- Seller Type
- Transmission
- Previous Owners

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow
1. Loaded and explored the dataset.
2. Performed Exploratory Data Analysis (EDA).
3. Visualized price distributions and feature relationships.
4. Handled categorical variables using One-Hot Encoding.
5. Split the dataset into training and testing sets.
6. Trained two regression models.
7. Evaluated and compared model performance.

## Machine Learning Algorithms
- Linear Regression
- Random Forest Regression

## Model Evaluation

| Model | MAE | MSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 1.2162 | 3.4788 | 0.8490 |
| Random Forest | 0.5873 | 0.7789 | 0.9662 |

Random Forest Regression performed better on the test dataset, with lower MAE and MSE and a higher R² score.

## How to Run

1. Clone the repository.
2. Open the project folder.
3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

4. Run the Python file:

```bash
python car_price_prediction.py
```

## Conclusion
The project demonstrates how Machine Learning regression algorithms can be used to predict used car selling prices. Among the two models tested, Random Forest Regression produced better results.

## Internship
Oasis Infobyte – Data Science Internship

## Author
Essanth Sarvajith R K