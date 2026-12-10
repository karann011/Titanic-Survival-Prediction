
import pandas as pd
import os

os.makedirs("dataset", exist_ok=True)

df = pd.read_csv("dataset/titanic.csv")

print("Original Dataset Shape:", df.shape)

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

df = df.drop_duplicates()

df = df.dropna(subset=["Survived"])

columns = [
    "Survived",
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

df = df[columns].copy()

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Fare"] = df["Fare"].fillna(df["Fare"].median())

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

df["Sex"] = df["Sex"].str.lower().str.strip()

df["Embarked"] = df["Embarked"].str.upper().str.strip()

df = df.dropna()

df.to_csv("dataset/titanic_cleaned.csv", index=False)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)

print("\nFirst 5 Cleaned Records:")
print(df.head())

print("\nSurvival Distribution:")
print(df["Survived"].value_counts())

print("\nCleaned Dataset Saved Successfully!")
