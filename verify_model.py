
import joblib
import pandas as pd
import os

model_path = "models/titanic_survival_model.pkl"

if not os.path.exists(model_path):
    print("Error: Trained model file not found!")
else:
    model = joblib.load(model_path)

    print("Model Loaded Successfully!")

    sample_passenger = pd.DataFrame([{
        "Pclass": 3,
        "Sex": "male",
        "Age": 25,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }])

    prediction = model.predict(sample_passenger)
    probability = model.predict_proba(sample_passenger)

    print("\nSample Passenger Details:")
    print(sample_passenger)

    print("\nSurvival Prediction:")

    if prediction[0] == 1:
        print("Passenger is predicted to Survive.")
    else:
        print("Passenger is predicted Not to Survive.")

    print("\nPrediction Probabilities:")
    print("Not Survived:", round(probability[0][0] * 100, 2), "%")
    print("Survived:", round(probability[0][1] * 100, 2), "%")

    print("\nModel Verification Completed Successfully!")
