
# ============================================================
# 🐾 PAWFECT PET PREDICTOR
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import math
import pickle

from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    plot_tree
)

from sklearn.ensemble import (
    BaggingRegressor,
    AdaBoostRegressor,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error
)

from sklearn.datasets import make_classification


# ============================================================
# SECTION 1: STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Pawfect Pet Predictor",
    page_icon="🐾",
    layout="wide"
)


# ============================================================
# SECTION 2: DATASET
# ============================================================

@st.cache_data
def load_data():

    data = {
        "pets": [
            "Bruno", "Kitty", "Coco", "Max", "Bella",
            "Milo", "Daisy", "Oreo", "Luna", "Rocky",
            "Misty", "Teddy", "Pepper", "Mochi", "Simba",
            "Nala", "Poppy", "Charlie", "Toffee", "Cookie"
        ],

        "age": [
            2, 8, 1, 6, 3,
            5, 2, 7, 1, 4,
            9, 3, 6, 2, 5,
            8, 1, 4, 3, 7
        ],

        "weight": [
            10, 4, 7, 15, 8,
            6, 12, 9, 5, 18,
            3, 11, 7, 4, 14,
            8, 6, 16, 5, 12
        ],

        "vaccinated": [
            "Yes", "No", "Yes", "Yes", "Yes",
            "No", "Yes", "No", "Yes", "Yes",
            "No", "Yes", "No", "Yes", "Yes",
            "No", "Yes", "No", "Yes", "Yes"
        ],

        "energy": [
            "High", "Low", "High", "Low", "Medium",
            "Medium", "High", "Low", "Medium", "High",
            "Low", "Medium", "Low", "High", "Medium",
            "Low", "High", "Medium", "Medium", "Low"
        ],

        "breed": [
            "Labrador", "Persian", "Indie", "Beagle",
            "Indie", "Persian", "Golden", "Indie",
            "Persian", "Labrador", "Persian", "Beagle",
            "Indie", "Persian", "Golden", "Beagle",
            "Indie", "Labrador", "Persian", "Golden"
        ],

        "adopted": [
            "Yes", "No", "Yes", "No", "Yes",
            "No", "Yes", "No", "Yes", "Yes",
            "No", "Yes", "No", "Yes", "Yes",
            "No", "Yes", "No", "Yes", "No"
        ],

        "adoption_days": [
            5, 24, 3, 18, 6,
            20, 4, 22, 7, 8,
            28, 9, 19, 4, 10,
            25, 3, 16, 8, 17
        ]
    }

    return pd.DataFrame(data)


df = load_data()


# ============================================================
# SECTION 3: COMMON FEATURES AND PREPROCESSING
# ============================================================

def add_features(data):

    data = data.copy()

    def age_group(age):

        if age <= 2:
            return "Young"

        elif age <= 6:
            return "Adult"

        else:
            return "Senior"

    data["age_group"] = data["age"].apply(age_group)

    return data


df = add_features(df)


FEATURES = [
    "age",
    "weight",
    "vaccinated",
    "energy",
    "breed",
    "age_group"
]


NUMERIC_COLUMNS = ["age", "weight"]

CATEGORICAL_COLUMNS = [
    "vaccinated",
    "energy",
    "breed",
    "age_group"
]


def create_preprocessor():

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS)
    ])

    return preprocessor


# ============================================================
# TASK 1 STARTS BELOW
# ============================================================


def task1():

    st.title("🐶 Task 1: Meet the Pets")

    st.write(
        "In this task, we explore our pet dataset "
        "and understand Classification and Regression."
    )

    st.subheader("Our Dataset")

    st.dataframe(df, use_container_width=True)

    st.subheader("Dataset Shape")

    rows, columns = df.shape

    col1, col2 = st.columns(2)

    col1.metric("Total Rows", rows)

    col2.metric("Total Columns", columns)

    st.subheader("Dataset Information")

    st.write("Column names:")

    st.write(list(df.columns))

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().to_frame("Missing Values")
    )

    st.subheader("Classification Problem")

    st.write(
        "We predict whether a pet will be adopted or not."
    )

    st.code(
        'Target = df["adopted"]'
    )

    st.write("Unique classes:")

    st.write(df["adopted"].unique())

    st.info(
        "YES / NO prediction = Classification"
    )

    st.subheader("Regression Problem")

    st.write(
        "We predict the number of days required for adoption."
    )

    st.code(
        'Target = df["adoption_days"]'
    )

    st.info(
        "Numerical prediction = Regression"
    )

    st.subheader("Adoption Distribution")

    st.bar_chart(
        df["adopted"].value_counts()
    )

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def task2():
    st.header("🔍 Task 2: Split Detective")

    X = df[FEATURES]
    y = df["adopted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25,
        random_state=42, stratify=y
    )

    results = []

    for criterion in ["gini", "entropy"]:

        model = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", DecisionTreeClassifier(
                criterion=criterion,
                max_depth=3,
                random_state=42
            ))
        ])

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "Criterion": criterion,
            "Accuracy": round(accuracy, 2)
        })

        st.subheader(f"{criterion.upper()} Decision Tree")
        st.metric("Accuracy", f"{accuracy:.2%}")

    st.dataframe(pd.DataFrame(results))


def task3():
    st.header("🌳 Task 3: Decision Tree Classification")

    X = df[FEATURES]
    y = df["adopted"]

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.25,random_state=42, stratify=y)

    max_depth = st.slider("Maximum Depth", 1, 10, 3)

    model = Pipeline([
        ("preprocessing", create_preprocessor()),

        ("model", DecisionTreeClassifier(
            criterion="gini",
            max_depth=max_depth,
            random_state=42
        ))
    ])

    model.fit(X_train,y_train)

    predictions= model.predict(X_test)

    accuracy= accuracy_score(y_test,predictions)

    st.subheader("Classification Results")

    st.metric("Model Accuracy",f"{accuracy:.2%}")

    st.subheader("Actual vs Predicted")

    comparison = pd.DataFrame({
        "Actual":y_test.values,
        "Predicted": predictions
    })

    st.dataframe(comparison,use_container_width=True)

    st.subheader("Decision Tree Visualization")

    preprocessor = model.named_steps["preprocessing"]

    classifier = model.named_steps["model"]

    feature_names= preprocessor.get_feature_names_out()

    fig, ax= plt.subplots(figsize=(18,9))

    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=["No","Yes"],
        filled = True,
        rounded = True,
        ax=ax
    )

    st.pyplot(fig)

    plt.close(fig)

# ============================================================
# TASK 4: DECISION TREE REGRESSION AND PRUNING
# ============================================================


def task4():

    st.header("✂️ Task 4: Regression and Tree Pruning")

    X = df[FEATURES]
    y = df["adoption_days"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42
    )

    st.subheader("1. Decision Tree Regression")

    max_depth = st.slider(
        "Maximum Depth",
        min_value=1,
        max_value=10,
        value=3
    )

    
    ccp_alpha = st.slider(
       "Select Pruning Alpha",
        min_value=0.0,
        max_value=0.1,
        value=0.0,
        step=0.01
    )

    regressor = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", DecisionTreeRegressor(
            criterion="squared_error",
            max_depth=max_depth,
            ccp_alpha=ccp_alpha,
            random_state=42
        ))
    ])

    regressor.fit(X_train,y_train)

    predictions = regressor.predict(X_test)   

    mae = mean_absolute_error(y_test,predictions)

    st.subheader("2. Regression Performance")

    st.metric(
        "Mean Absolute Error (MAE)",
        round(mae, 2),
        help="Average absolute difference between actual and predicted adoption days."
    )

    comparison = pd.DataFrame({
        "Actual Adoption Days": y_test.values,
        "Predicted Adoption Days": predictions.round(2),
        "Prediction Error": np.abs(y_test.values-predictions).round(2)
    })

    st.subheader("3. Actual vs Predicted Results")
    st.dataframe(comparison,use_container_width=True)

     # 9. Display Tree Information
    st.subheader("4. Tree Pruning Information")

    st.write("Maximum Depth:", max_depth)
    st.write("Pruning Alpha:", ccp_alpha)
    st.write("Actual Tree Depth:", regressor.named_steps["model"].get_depth())
    st.write("Number of Leaf Nodes:", regressor.named_steps["model"].get_n_leaves())

    # 10. Visualize Decision Tree
    st.subheader("5. Decision Tree Visualization")

    preprocessor= regressor.named_steps["preprocessor"]
    tree= regressor.named_steps["model"]

    feature_names= preprocessor.get_feature_names_out()

    fig, ax = plt.subplots(figsize=(20,10))

    plot_tree(
        tree,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        impurity= True,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)


def task5():

    st.header("🌲 Task 5: Ensemble Learning")

    st.write("Compare Bagging, AdaBoost and Random Forest for predicting adoption days.")

    X = df[FEATURES]
    y = df["adoption_days"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    models = {
        "Bagging" : BaggingRegressor(n_estimators=50, random_state=42),
        "AdaBoost": AdaBoostRegressor(n_estimators=50, random_state=42),
        "Random Forest" : RandomForestRegressor(n_estimators=100,random_state=42)
    }

    results = []

    for name, algorithm in models.items():

        model = Pipeline([
            ("preprocessing", create_preprocessor()),

            ("model", algorithm)
        ])

        model.fit(X_train,y_train)
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test,predictions)

        results.append({"Model": name, "MAE":round(mae,2)})

    results_df = pd.DataFrame(results)

    st.subheader("Model Comparison")
    st.dataframe(results_df, use_container_width=True)

    st.subheader("MAE Comparison")
    st.bar_chart(results_df.set_index("Model"))

    best_model = results_df.loc[results_df["MAE"].idxmin()]

    st.success(
        f"Best Model: {best_model['Model']} "
        f"with MAE {best_model['MAE']}"
    )
def train_classifier():

    X = df[FEATURES]
    y = df["adopted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    classifier = Pipeline([
        ("preprocessing", create_preprocessor()),

        ("model", DecisionTreeClassifier(
            criterion="gini",
            max_depth=3,
            random_state=42
        ))
    ])

    classifier.fit(X_train, y_train)

    predictions = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return classifier, accuracy, X_test, y_test, predictions

def train_regressor():
    X = df[FEATURES]
    y = df["adoption_days"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    regressor = Pipeline([
        ("preprocessing", create_preprocessor()),
        ("model", DecisionTreeRegressor(
            max_depth=3,
            random_state=42
        ))
    ])

    regressor.fit(X_train,y_train)
    predictions = regressor.predict(X_test)

    mae = mean_absolute_error(y_test,predictions)

    return regressor,mae, X_test,y_test,predictions

def task6():

    st.header("⚙️ Task 6: Complete ML Pipeline")

    st.write("Complete Machine Learning workflow and model saving.")

    # 1. Feature Engineering
    st.subheader("1. Feature Engineering")
    st.dataframe(df[["pets", "age", "age_group"]])

    # 2. Preprocessing
    st.subheader("2. Preprocessing")
    st.write("Numeric Columns:", NUMERIC_COLUMNS)
    st.write("Categorical Columns:", CATEGORICAL_COLUMNS)
    st.write("Median Imputation for numerical data.")
    st.write("Most Frequent Imputation and OneHotEncoder for categorical data.")

    st.divider()

    # 3. Classification
    st.subheader("3. Train Classification Model")

    classifier, accuracy, X_test, y_test, predictions = train_classifier()

    st.metric("Classifier Accuracy", f"{accuracy:.2%}")

    # 4. Regression
    st.subheader("4. Train Regression Model")

    regressor, mae, X_test_r, y_test_r, reg_predictions = train_regressor()
    st.metric("Regressor MAE", round(mae, 2))

    st.divider()

    # 5. Save Models
    st.subheader("5. Save Trained Models")

    if st.button("Save Both Models"):
        with open("pet_classifier.pkl", "wb") as file:
            pickle.dump(classifier, file)

        with open("pet_regressor.pkl", "wb") as file:
            pickle.dump(regressor, file)

        st.success("Both models saved successfully!")

    st.subheader("6. Model Files")

    st.write("Classifier Saved:", Path("pet_classifier.pkl").exists())
    st.write("Regressor Saved:", Path("pet_regressor.pkl").exists())

st.sidebar.title("🐾 Pawfect Pet Predictor")

task = st.sidebar.selectbox(
    "Choose a Task",
    [
        "Task 1: Meet the Pets",
        "Task 2: Split Detective",
        "Task 3: Decision Tree Classification",
        "Task 4: Regression and Pruning",
        "Task 5: Ensemble Learning",
        "Task 6: Complete ML Pipeline"
    ]
)

if task == "Task 1: Meet the Pets":
    task1()

elif task == "Task 2: Split Detective":
    task2()

elif task == "Task 3: Decision Tree Classification":
    task3()

elif task == "Task 4: Regression and Pruning":
    task4()

elif task == "Task 5: Ensemble Learning":
    task5()

elif task == "Task 6: Complete ML Pipeline":
    task6()



