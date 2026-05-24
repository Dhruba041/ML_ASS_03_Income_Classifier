import streamlit as st
import joblib
import numpy as np
import pickle
import pandas as pd

st.markdown(
    """
    <style>
    .stApp {
        background-color: #90EE90;
        color: brown;   /* default text color */
    }

    h1 {
        color: #1f77b4;  /* blue title */
    }

    label {
        color: #1f77b4 !important;
        font-weight: 600;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label span p {
        color: brown !important;
        font-weight: 600;
    }
    
    </style>
    """,
    unsafe_allow_html=True
)

oe = pickle.load(open("oe_income_class.pkl", "rb"))   # OrdinalEncoder
le = pickle.load(open("le_income_class.pkl", "rb"))   # LabelEncoder

pt = pickle.load(open("powertransformer_income_class.pkl", "rb"))
scaler = pickle.load(open("scaler_income_class.pkl", "rb"))

model = pickle.load(open("grid_search_xgb_income_class.pkl", "rb"))  # best XGB model


st.title("Income Classification")
col1, col2 = st.columns([2, 1])  # left bigger, right smaller

with col1:
    st.write("This app predicts whether an individual's income exceeds $50K/yr based on the UCI Adult dataset.")

    # Define input fields
    #age = st.number_input("Age", min_value=17, max_value=90, value=30)
    age = st.slider(
    "Age",
    min_value=17,
    max_value=90,
    value=30,
    step=1
    )
    workclass = st.selectbox("Workclass", ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov", "State-gov", "Without-pay", "Never-worked"])
    education = st.selectbox("Education", ["Bachelors", "Some-college", "11th", "HS-grad", "Prof-school", "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th", "Masters", "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool"])
    marital_status = st.selectbox("Marital Status", ["Married-civ-spouse", "Divorced", "Never-married", "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"])
    occupation = st.selectbox("Occupation", ["Tech-support", "Craft-repair", "Other-service", "Sales", "Exec-managerial", "Prof-specialty", "Handlers-cleaners", "Machine-op-inspct", "Adm-clerical", "Farming-fishing", "Transport-moving", "Priv-house-serv", "Protective-serv", "Armed-Forces"])
    relationship = st.selectbox("Relationship", ["Wife", "Own-child", "Husband", "Not-in-family", "Other-relative", "Unmarried"])       
    race = st.selectbox("Race", ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"])    
    #sex = st.selectbox("Sex", ["Female", "Male"])
    sex = st.radio(
    "Sex",
    ["Female", "Male"],
    horizontal=True
    )
    capital_gain = st.number_input("Capital Gain", min_value=0, value=0)    
    capital_loss = st.number_input("Capital Loss", min_value=0, value=0)
    hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=99, value=40)
    native_country = st.selectbox("Native Country", ["United-States", "Cambodia", "England", "Puerto-Rico", "Canada", "Germany", "Outlying-US(Guam-USVI-etc)", "India", "Japan", "Greece", "South", "China", "Cuba", "Iran", "Honduras", "Philippines", "Italy", "Poland", "Jamaica", "Vietnam", "Mexico", "Portugal", "Ireland", "France", "Dominican-Republic", "Laos", "Ecuador", "Taiwan", "Haiti", "Columbia", "Hungary", "Guatemala", "Nicaragua", "Scotland", "Thailand", "Yugoslavia"])

    if st.button("Predict Income Classification"):
        # Create a DataFrame for the input data
        input_data = pd.DataFrame({
            "age": [age],
            "workclass": [workclass],
            "education": [education],
            "marital_status": [marital_status],
            "occupation": [occupation],
            "relationship": [relationship],
            "race": [race],
            "sex": [sex],
            "capital_gain": [capital_gain],
            "capital_loss": [capital_loss],
            "hours_per_week": [hours_per_week],
            "native_country": [native_country]
        })  

        categorical_cols = ['workclass', 'education', 'marital_status', 'occupation',
        'relationship', 'race', 'sex', 'native_country']
        
        input_data[categorical_cols] = oe.transform(input_data[categorical_cols])

        skewed_cols = [
            'age',
            'workclass',
            'education',
            'relationship',
            'race',
            'sex',
            'capital_gain',
            'capital_loss',
            'native_country'
            ]
        
        input_data[skewed_cols] = pt.transform(
                input_data[skewed_cols]
            )

        feature_order = ['age', 'workclass', 'education', 'marital_status', 'occupation',
        'relationship', 'race', 'sex', 'capital_gain', 'capital_loss',
        'hours_per_week', 'native_country']

        input_data = input_data[feature_order]

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)

        original_label = le.inverse_transform(prediction)

        st.markdown(
                    f"""
                    <div style="
                        background-color:#e8f0ff;
                        padding:15px;
                        border-radius:10px;
                        border:2px solid #0B3D91;
                        color:#0B3D91;
                        font-size:18px;
                        font-weight:bold;
                        text-align:center;
                    ">
                        Predicted Income Classification: {original_label[0]}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
with col2:
    st.image("income_classify.webp", 
             #caption="Income Classifier", 
              use_container_width=True)