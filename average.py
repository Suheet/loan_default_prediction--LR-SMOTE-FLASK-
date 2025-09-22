# generate_averages.py
import pandas as pd
import json

# Load your dataset
df = pd.read_csv("Loan_default.csv")

# Drop non-numeric columns that won't be averaged
numeric_columns = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio"
]

# Compute averages for numeric columns
averages = df[numeric_columns].mean().to_dict()

# Save averages to a JSON file
with open("average_values.json", "w") as f:
    json.dump(averages, f, indent=4)

print("✅ Average values saved to average_values.json")
print(averages)
