import numpy as np
from flask import Flask, request, render_template
import pickle
import json

# Load model
flask_app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

# Load averages
with open(r"C:\Suheet\Career\Git\Loan Prediction AI\VScode\average_values.json", "r") as f:
    average_values = json.load(f)

# make all keys lowercase
average_values = {k.lower(): v for k, v in average_values.items()}


# Mappings
education_map = {"High School": 0, "Bachelor's": 1, "Master's": 2, "PhD": 3}
employment_map = {"Unemployed": 0, "Part-time": 1, "Full-time": 2, "Self-employed": 3}
marital_map = {"Single": 0, "Married": 1, "Divorced": 2}
yes_no_map = {"No": 0, "Yes": 1}
loan_purpose_map = {"Other": 0, "Auto": 1, "Business": 2, "Home": 3, "Education": 4}

# Helper function for numeric inputs
def get_numeric_input(field_name):
    value = request.form.get(field_name, "").strip()
    if value == "":
        return average_values[field_name]   # use average if empty
    return float(value)

@flask_app.route("/")
def Home():
    return render_template("index.html")

@flask_app.route("/predict", methods=["POST"])
def predict():
    # Numeric inputs with average fallback
    age = get_numeric_input("age")
    income = get_numeric_input("income")
    loanamount = get_numeric_input("loanamount")
    creditscore = get_numeric_input("creditscore")
    monthsemployed = get_numeric_input("monthsemployed")
    numcreditlines = get_numeric_input("numcreditlines")
    interestrate = get_numeric_input("interestrate")
    loanterm = get_numeric_input("loanterm")
    dtiratio = get_numeric_input("dtiratio")

    # Categorical inputs (radio buttons)
    education = education_map[request.form['education']]
    employmenttype = employment_map[request.form['employmenttype']]
    maritalstatus = marital_map[request.form['maritalstatus']]
    hasmortgage = yes_no_map[request.form['hasmortgage']]
    hasdependants = yes_no_map[request.form['hasdependants']]
    loanpurpose = loan_purpose_map[request.form['loanpurpose']]
    hascosigner = yes_no_map[request.form['hascosigner']]

    # Combine all features
    features = np.array([[ 
        age, income, loanamount, creditscore, monthsemployed,
        numcreditlines, interestrate, loanterm, dtiratio,
        education, employmenttype, maritalstatus,
        hasmortgage, hasdependants, loanpurpose, hascosigner
    ]])

    # Predict
    prediction = model.predict(features)

    return render_template("index.html", prediction_text=f"The Loan Default Prediction is {prediction[0]}")

if __name__ == "__main__":
    flask_app.run(debug=True)
