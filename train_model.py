
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

os.makedirs("models", exist_ok=True)

df = pd.read_csv("dataset/titanic_cleaned.csv")

X = df.drop("Survived", axis=1)
y = df["Survived"]

numeric_features = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]

categorical_features = [
    "Sex",
    "Embarked"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", "passthrough", numeric_features)
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

joblib.dump(model, "models/titanic_survival_model.pkl")

print("Machine Learning Model Trained Successfully!")

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nAlgorithm: Random Forest Classifier")

print("\nModel Saved Successfully!")
print("Location: models/titanic_survival_model.pkl")
