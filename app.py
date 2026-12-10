
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "titanic_survival_model.pkl"

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    background-color: #eaf1fb;
    padding: 18px;
    border-radius: 12px;
}
.stButton button {
    width: 100%;
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Check your models folder.")
    st.stop()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


with st.sidebar:
    st.title("🚢 Titanic AI")
    st.write("Machine Learning Dashboard")
    st.divider()

    st.subheader("Navigation")
    st.info("🏠 Survival Prediction")

    st.divider()
    st.write("**Project Information**")
    st.write("Project: Titanic Survival Prediction")
    st.write("Technology: Python")
    st.write("Framework: Streamlit")
    st.write("Model: Machine Learning")


st.title("🚢 Titanic Survival Prediction")
st.markdown(
    "### Predict passenger survival using Machine Learning"
)

st.write(
    "Enter passenger information below to generate a prediction."
)

st.divider()

st.subheader("👤 Passenger Information")

with st.form("passenger_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3]
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        age = st.slider(
            "Age",
            0,
            100,
            25
        )

    with col2:
        sibsp = st.number_input(
            "Siblings / Spouses",
            0,
            10,
            0
        )

        parch = st.number_input(
            "Parents / Children",
            0,
            10,
            0
        )

    with col3:
        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            max_value=1000.0,
            value=32.2,
            step=1.0
        )

        embarked = st.selectbox(
            "Port of Embarkation",
            ["S", "C", "Q"]
        )

    submitted = st.form_submit_button(
        "🚀 Predict Survival",
        use_container_width=True
    )


if submitted:

    passenger = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    try:
        prediction = model.predict(passenger)[0]

        st.divider()
        st.subheader("📊 Prediction Dashboard")

        if prediction == 1:
            st.success("🎉 Passenger is predicted to have survived.")
        else:
            st.error("Passenger is predicted not to have survived.")

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(passenger)[0]

            classes = list(model.classes_)

            survival_probability = (
                probabilities[classes.index(1)]
                if 1 in classes else 0
            )

            non_survival_probability = (
                probabilities[classes.index(0)]
                if 0 in classes else 0
            )

            result1, result2 = st.columns(2)

            with result1:
                st.metric(
                    "Survival Probability",
                    f"{survival_probability * 100:.2f}%"
                )
                st.progress(float(survival_probability))

            with result2:
                st.metric(
                    "Non-Survival Probability",
                    f"{non_survival_probability * 100:.2f}%"
                )
                st.progress(float(non_survival_probability))

        st.divider()

        st.subheader("📋 Passenger Summary")

        st.dataframe(
            passenger,
            use_container_width=True,
            hide_index=True
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


st.divider()

footer1, footer2 = st.columns(2)

with footer1:
    st.caption("Titanic Survival Prediction | ML Project")

with footer2:
    st.caption("Developed using Python and Streamlit")
