# AI-Placement-Prediction-System
A Flask web application that uses a Random Forest Classifier to predict whether a student is likely to be **Placed** or **Not Placed**, based on academic performance, work experience, and MBA specialisation.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Goal](#goal)
- [Real-World Applications](#real-world-applications)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Workflow](#workflow)
- [Dataset](#dataset)
- [Machine Learning Model](#machine-learning-model)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Concepts Covered](#concepts-covered)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)

---

## Problem Statement

Every year, colleges and universities run campus placement drives. Placement officers must evaluate hundreds or thousands of students across many factors, which makes manual analysis:

- Time-consuming
- Inconsistent between decision-makers
- Difficult to scale
- Lacking data-driven insight for improving placement rates

## Goal

Build an AI-powered system that:

- Accepts student academic and skill-related information
- Analyses the profile using a Machine Learning model
- Predicts **Placed** or **Not Placed**
- Displays the prediction on a Flask web application

## Real-World Applications

- College placement cells
- Universities and engineering colleges
- HR analytics
- Recruitment agencies
- EdTech platforms
- Career guidance systems
- Student performance analytics

---

## Tech Stack

| Technology   | Purpose                        |
|--------------|--------------------------------|
| Python       | Core language                  |
| Flask        | Web framework                  |
| Pandas       | Reading and processing dataset |
| NumPy        | Numerical operations           |
| Scikit-Learn | Machine learning               |
| Joblib       | Saving and loading the model   |
| HTML / CSS   | Frontend                       |

---

## Project Structure

```
Student_Placement_Project/
│
├── app.py                 # Flask application
├── train_model.py         # Model training script
├── placement_model.pkl    # Trained model (generated)
├── requirements.txt       # Dependencies
├── placement.csv          # Dataset
│
├── templates/
│   ├── index.html         # Input form
│   └── result.html        # Prediction result page
│
├── static/
│   └── style.css          # Styling
│
└── README.md
```

---

## Workflow

**Training pipeline**

```
placement.csv → Read Dataset → Handle Missing Values → Label Encoding
→ Separate Features & Target → Train-Test Split → Random Forest
→ Train → Evaluate → Save placement_model.pkl
```

**Prediction pipeline**

```
Student Details → Flask (app.py) → Load placement_model.pkl
→ Random Forest Prediction → Placed / Not Placed → result.html
```

---

## Dataset

**File:** `placement.csv`
**Source:** [Campus Placement Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement)

Download the CSV and rename it to match the filename used in `train_model.py`, then place it in the project folder.

### Columns

| Column           | Description                                | Example            |
|------------------|--------------------------------------------|--------------------|
| `gender`         | Student gender                             | Male / Female      |
| `ssc_p`          | 10th percentage                            | 92                 |
| `hsc_p`          | 12th percentage                            | 88                 |
| `degree_p`       | Graduation percentage                      | 78                 |
| `workex`         | Work experience                            | Yes / No           |
| `specialisation` | MBA specialisation                         | Mkt&HR / Mkt&Fin   |
| `mba_p`          | MBA percentage                             | 72                 |
| `salary`         | Annual salary offered (dropped for training) | 250000           |
| `status`         | **Target variable**                        | Placed / Not Placed |

### Target Encoding

```
Placed     = 1
Not Placed = 0
```

### Sample Data

| Gender | SSC | HSC | Degree | WorkEx | MBA | Status     |
|--------|-----|-----|--------|--------|-----|------------|
| Male   | 87  | 84  | 78     | Yes    | 72  | Placed     |
| Female | 68  | 70  | 66     | No     | 65  | Not Placed |
| Male   | 91  | 89  | 86     | Yes    | 83  | Placed     |

### Preventing Data Leakage

The `salary` column is **removed** before training. Salary only exists for placed students and is unknown before placement, so using it would leak the answer to the model.

---

## Machine Learning Model

**Algorithm:** Random Forest Classifier

**Why Random Forest?**

- High accuracy
- Fast prediction
- Handles numerical and categorical (encoded) data
- Reduces overfitting
- Widely used in HR analytics
- Well suited to classification problems

**Configuration**

```python
RandomForestClassifier(n_estimators=100, random_state=42)
```

**Train/test split:** 80% training, 20% testing, stratified on the target (`random_state=42`).

**Evaluation outputs:** Accuracy, Confusion Matrix, Classification Report (Precision, Recall, F1 Score, Support).

### Feature Encoding

| Feature          | Mapping                      |
|------------------|------------------------------|
| `gender`         | Male → 1, Female → 0         |
| `workex`         | Yes → 1, No → 0              |
| `specialisation` | Mkt&HR → 1, Mkt&Fin → 0      |
| `status`         | Placed → 1, Not Placed → 0   |

### Model Input Order

```
[gender, ssc_p, hsc_p, degree_p, workex, specialisation, mba_p]
```

---

## Installation & Setup

### 1. Clone or create the project folder

```bash
cd Student_Placement_Project
```

### 2. Create `requirements.txt`

```
Flask==3.0.3
pandas==2.2.2
numpy==2.0.1
scikit-learn==1.5.1
joblib==1.4.2
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download the CSV from Kaggle, rename it to match `train_model.py`, and place it in the project root.

### 5. Train the model

```bash
python train_model.py
```

This prints the dataset overview, accuracy, confusion matrix, and classification report, then saves `placement_model.pkl`.

### 6. Run the web app

```bash
python app.py
```

Expected output:

```
Machine Learning Model Loaded Successfully
* Running on http://127.0.0.1:5000
```

---

## Usage

1. Open **http://127.0.0.1:5000** in your browser.
2. Enter the student details:
   - Gender
   - 10th percentage (SSC)
   - 12th percentage (HSC)
   - Degree percentage
   - Work experience (Yes/No)
   - MBA specialisation (Mkt&HR / Mkt&Fin)
   - MBA percentage
3. Click **Predict**.
4. The result page shows one of:
   - ✅ *Congratulations! You are likely to be Placed.*
   - ❌ *You are currently less likely to be Placed.*

---

## How It Works

### `train_model.py`

1. Reads the dataset
2. Prints shape, columns, and missing values
3. Drops the `salary` column
4. Fills missing values
5. Label-encodes categorical columns
6. Separates features (`X`) and target (`y`)
7. Splits into train and test sets
8. Trains the Random Forest model
9. Predicts on the test set and reports metrics
10. Saves the model with `joblib.dump()`

### `app.py`

- Creates the Flask app and loads `placement_model.pkl` once at startup
- `GET /` renders `index.html` (the input form)
- `POST /predict` reads form values, converts text to numbers, builds a NumPy array, runs `model.predict()`, and renders `result.html`
- Wraps the prediction in `try/except` so invalid input shows an error instead of crashing

---

## Concepts Covered

- Machine Learning and Classification
- Random Forest
- Data Cleaning
- Label Encoding
- Feature Engineering
- Train-Test Split
- Model Training and Prediction
- Model Persistence with Joblib
- Flask Deployment
- HTML Forms and CSS Styling

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError` for the CSV | The filename in `train_model.py` must match your file exactly (`Placement.csv` vs `placement.csv` matters on Linux/macOS). |
| `FileNotFoundError: placement_model.pkl` | Run `python train_model.py` before `python app.py`. |
| `ValueError: could not convert string to float` during training | The original Kaggle CSV has extra columns (e.g. `sl_no`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `etest_p`). Keep only the 9 columns listed above before encoding, e.g. `data = data[["gender","ssc_p","hsc_p","degree_p","workex","specialisation","mba_p","status"]]`. |
| `fillna(method="ffill")` warning or error | Newer pandas versions deprecate this. Use `data.ffill(inplace=True)` instead. |
| Wrong predictions after retraining | The encoding in `app.py` must match `LabelEncoder`'s alphabetical order (Female=0/Male=1, No=0/Yes=1, Mkt&Fin=0/Mkt&HR=1). |

---

## Future Improvements

- Add more features (internships, projects, aptitude and communication scores)
- Show prediction probability alongside the label
- Compare other algorithms (Logistic Regression, XGBoost)
- Persist the fitted encoders so training and inference always match
- Deploy to a cloud platform (Render, Heroku, AWS)
- Add a dashboard for placement officers to analyse batches of students

---

## License

This project is intended for educational purposes.
