
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load Dataset
df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

print("Dataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nClass Distribution:\n", df["label"].value_counts())

# 2. Visualize Class Distribution
sns.countplot(data=df, x="label")
plt.title("Spam vs Ham Message Distribution")
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.show()

label_percent = df["label"].value_counts(normalize=True) * 100
print("\nClass Percentages:\n", label_percent.round(2))

# 3. Text Preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_message"] = df["message"].apply(clean_text)

# 4. Separate Features and Target
X = df["clean_message"]
y = df["label"].map({"ham": 0, "spam": 1})

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 6. TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words="english")

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nTraining Feature Shape:", X_train_tfidf.shape)
print("Testing Feature Shape:", X_test_tfidf.shape)

# 7. Train Models
nb_model = MultinomialNB()
lr_model = LogisticRegression(max_iter=1000)

nb_model.fit(X_train_tfidf, y_train)
lr_model.fit(X_train_tfidf, y_train)

# 8. Make Predictions
y_pred_nb = nb_model.predict(X_test_tfidf)
y_pred_lr = lr_model.predict(X_test_tfidf)

# 9. Evaluate Models
print("\n========== NAIVE BAYES ==========")

print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(
    y_test,
    y_pred_nb,
    target_names=["Ham", "Spam"]
))

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_nb))

print("\n========== LOGISTIC REGRESSION ==========")

print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(
    y_test,
    y_pred_lr,
    target_names=["Ham", "Spam"]
))

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))

# 10. Compare Models
comparison = pd.DataFrame({
    "Model": ["Naive Bayes", "Logistic Regression"],
    "Accuracy": [
        accuracy_score(y_test, y_pred_nb),
        accuracy_score(y_test, y_pred_lr)
    ],
    "Spam Precision": [
        classification_report(y_test, y_pred_nb, output_dict=True)["1"]["precision"],
        classification_report(y_test, y_pred_lr, output_dict=True)["1"]["precision"]
    ],
    "Spam Recall": [
        classification_report(y_test, y_pred_nb, output_dict=True)["1"]["recall"],
        classification_report(y_test, y_pred_lr, output_dict=True)["1"]["recall"]
    ],
    "Spam F1-Score": [
        classification_report(y_test, y_pred_nb, output_dict=True)["1"]["f1-score"],
        classification_report(y_test, y_pred_lr, output_dict=True)["1"]["f1-score"]
    ]
})

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

# 11. Confusion Matrix Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.heatmap(
    confusion_matrix(y_test, y_pred_nb),
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"],
    ax=axes[0]
)
axes[0].set_title("Naive Bayes")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(
    confusion_matrix(y_test, y_pred_lr),
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"],
    ax=axes[1]
)
axes[1].set_title("Logistic Regression")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.show()
