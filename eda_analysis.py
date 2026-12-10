
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("dataset/titanic_cleaned.csv")

sns.set_theme(style="whitegrid")

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Survived")
plt.title("Titanic Passenger Survival Distribution")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.savefig("outputs/survival_distribution.png")
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.savefig("outputs/survival_by_gender.png")
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class")
plt.savefig("outputs/survival_by_class.png")
plt.close()

plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="Age", bins=25, kde=True)
plt.title("Passenger Age Distribution")
plt.savefig("outputs/age_distribution.png")
plt.close()

plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="Fare", bins=30, kde=True)
plt.title("Passenger Fare Distribution")
plt.savefig("outputs/fare_distribution.png")
plt.close()

print("EDA Analysis Completed Successfully!")
print("Total Passengers:", len(df))
print("\nSurvival Statistics:")
print(df["Survived"].value_counts())

print("\nAll 5 Graphs Saved in outputs Folder!")
