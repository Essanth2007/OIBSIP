# Email Spam Detection with Machine Learning

## Project Overview

This project focuses on building a machine learning model to classify text messages as **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP).

The project uses the SMS Spam Collection dataset and compares two machine learning algorithms to identify unwanted messages.

## Internship Details

- **Organization:** Oasis Infobyte
- **Internship Track:** Data Science
- **Task:** Task 4 – Email Spam Detection with Machine Learning

## Dataset

**Dataset:** SMS Spam Collection

The dataset contains 5,572 messages with two categories:

- Ham: 4,825 legitimate messages
- Spam: 747 unwanted messages

The dataset is tab-separated and contains two columns:

- `label`: Message category
- `message`: Original text message

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Regular Expressions (re)

## Project Workflow

1. **Data Loading:** Loaded the SMS Spam Collection dataset using Pandas.
2. **Exploratory Data Analysis:** Examined the dataset and visualized the distribution of spam and ham messages.
3. **Text Preprocessing:** Converted messages to lowercase and removed punctuation, numbers, and extra spaces.
4. **Feature and Target Separation:** Separated message text and labels.
5. **Train-Test Split:** Divided the dataset into 80% training and 20% testing data.
6. **TF-IDF Vectorization:** Converted text messages into numerical features.
7. **Model Training:** Trained Multinomial Naive Bayes and Logistic Regression classifiers.
8. **Model Evaluation:** Evaluated both models using accuracy, precision, recall, F1-score, and confusion matrices.
9. **Model Comparison:** Compared the performance of both classifiers.

## Machine Learning Models

### 1. Multinomial Naive Bayes
A probabilistic classification algorithm commonly used for text classification.

### 2. Logistic Regression
A supervised learning algorithm used for binary classification.

## Model Performance

| Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 96.41% | 96.32% |
| Spam Precision | 1.00 | 1.00 |
| Spam Recall | 0.73 | 0.72 |
| Spam F1-Score | 0.84 | 0.84 |

*Precision, recall, and F1-score are rounded to two decimal places.*

## Why Recall Matters in Spam Detection

Recall measures how many actual spam messages are correctly identified.

High spam recall is important because undetected spam messages may reach users. Precision is also important because legitimate messages should not be incorrectly classified as spam.

Therefore, both metrics are important when evaluating a spam detection model.

## Conclusion

Both machine learning models achieved approximately 96% accuracy.

Multinomial Naive Bayes performed slightly better than Logistic Regression on the selected test dataset.

This project demonstrates how NLP and machine learning techniques can be used to classify text messages and identify spam.

## How to Run the Project

1. Clone or download this repository.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Keep the `SMSSpamCollection` dataset in the same directory as the Python script.
4. Run the program:

```bash
python email_spam_detection.py
```

## Project Structure

```text
DataScience-Task4-EmailSpamDetection/
│
├── email_spam_detection.py
├── SMSSpamCollection
├── README.md
└── screenshots/
```

## Author

Data Science Intern – Oasis Infobyte