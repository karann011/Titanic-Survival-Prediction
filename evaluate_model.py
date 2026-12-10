
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

df = pd.read_csv("dataset/titanic_cleaned.csv")

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load("models/titanic_survival_model.pkl")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("MODEL EVALUATION RESULTS")
print("------------------------")

print("\nAccuracy Score:")
print(f"{accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nModel Evaluation Completed Successfully!")
