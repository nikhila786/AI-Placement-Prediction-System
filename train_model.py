# ==========================================================
# AI Student Placement Prediction System
# Train Machine Learning Model
# ==========================================================

# -------------------------------
# Import Libraries
# -------------------------------

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# -------------------------------
# Step 1 : Read Dataset
# -------------------------------

data = pd.read_csv("Placement.csv")

print("="*60)
print("Dataset Loaded Successfully")
print("="*60)

print(data.head())

# -------------------------------
# Step 2 : Dataset Information
# -------------------------------

print("\nDataset Shape")
print(data.shape)

print("\nColumns")
print(data.columns)

print("\nMissing Values")
print(data.isnull().sum())

# -------------------------------
# Step 3 : Remove Salary Column
# -------------------------------

# Salary is unavailable for students
# who are not placed.

if "salary" in data.columns:
    data.drop("salary", axis=1, inplace=True)

# -------------------------------
# Step 4 : Fill Missing Values
# -------------------------------

data.fillna(method="ffill", inplace=True)

print("\nMissing Values After Cleaning")
print(data.isnull().sum())

# -------------------------------
# Step 5 : Label Encoding
# -------------------------------

categorical_columns = data.select_dtypes(include="object").columns

for column in categorical_columns:
    data[column] = LabelEncoder().fit_transform(data[column])

print("\nCategorical Columns Encoded Successfully")

# -------------------------------
# Step 6 : Features & Target
# -------------------------------

X = data[
    [
        "gender",
        "ssc_p",
        "hsc_p",
        "degree_p",
        "workex",
        "specialisation",
        "mba_p"
    ]
]

y = data["status"]

print("\nFeatures Shape :", X.shape)
print("Target Shape :", y.shape)

# -------------------------------
# Step 7 : Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTraining Samples :", X_train.shape)

print("Testing Samples :", X_test.shape)

# -------------------------------
# Step 8 : Create Model
# -------------------------------

model = RandomForestClassifier(

    n_estimators=100,

    random_state=42

)

# -------------------------------
# Step 9 : Train Model
# -------------------------------

model.fit(X_train, y_train)

print("\nModel Training Completed")

# -------------------------------
# Step 10 : Prediction
# -------------------------------

predictions = model.predict(X_test)

# -------------------------------
# Step 11 : Accuracy
# -------------------------------

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy")

print(round(accuracy * 100,2),"%")

# -------------------------------
# Step 12 : Confusion Matrix
# -------------------------------

print("\nConfusion Matrix")

print(confusion_matrix(y_test,predictions))

# -------------------------------
# Step 13 : Classification Report
# -------------------------------

print("\nClassification Report")

print(classification_report(y_test,predictions))

# -------------------------------
# Step 14 : Save Model
# -------------------------------

joblib.dump(model,"placement_model.pkl")

print("\nModel Saved Successfully")

print("File Name : placement_model.pkl")

print("="*60)
