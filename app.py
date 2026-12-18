# ==========================================================
# AI Student Placement Prediction System
# Flask Web Application
# ==========================================================

# ------------------------------
# Import Libraries
# ------------------------------

from flask import Flask, render_template, request
import joblib
import numpy as np

# ------------------------------
# Create Flask Application
# ------------------------------

app = Flask(__name__)

# ------------------------------
# Load Trained Model
# ------------------------------

model = joblib.load("placement_model.pkl")

print("Machine Learning Model Loaded Successfully")

# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def home():
    return render_template("index.html")

# ==========================================================
# Prediction Route
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        gender = request.form["gender"]
        ssc = float(request.form["ssc"])
        hsc = float(request.form["hsc"])
        degree = float(request.form["degree"])

        workex = request.form["workex"]
        specialization = request.form["specialization"]

        mba = float(request.form["mba"])

        # ----------------------------------------
        # Convert Text to Numbers
        # ----------------------------------------

        gender = 1 if gender == "Male" else 0

        workex = 1 if workex == "Yes" else 0

        if specialization == "Mkt&HR":
            specialization = 1
        else:
            specialization = 0

        # ----------------------------------------
        # Create NumPy Array
        # ----------------------------------------

        data = np.array([[

            gender,
            ssc,
            hsc,
            degree,
            workex,
            specialization,
            mba

        ]])

        # ----------------------------------------
        # Prediction
        # ----------------------------------------

        prediction = model.predict(data)

        # ----------------------------------------
        # Result
        # ----------------------------------------

        if prediction[0] == 1:
            result = "Congratulations! You are likely to be Placed."
        else:
            result = "You are currently less likely to be Placed."

        return render_template(
            "result.html",
            prediction=result
        )

    except Exception as e:
        return f"Error : {e}"

# ==========================================================
# Run Flask
# ==========================================================

if __name__ == "__main__":
    app.run(debug=True)
