# Loan Default Prediction model

import pandas as pd
import pickle
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from collections import Counter
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline 



# Load dataset
df = pd.read_csv("C:\Suheet\Career\Git\Loan Prediction AI\VScode\Loan_default.csv")
print("✅ Dataset loaded")

# Drop ID column because its not needed
df = df.drop(labels="LoanID", axis=1)

# Show dataset info
print(df.describe())
print(df.head())

# Encode categorical columns from string to integer
education_map = {"High School": 0, "Bachelor's": 1, "Master's": 2, "PhD": 3}
employment_map = {"Unemployed": 0, "Part-time": 1, "Full-time": 2, "Self-employed": 3}
marital_map = {"Single": 0, "Married": 1, "Divorced": 2}
yes_no_map = {"No": 0, "Yes": 1}
loan_purpose_map = {"Other": 0, "Auto": 1, "Business": 2, "Home": 3, "Education": 4}

df["Education"] = df["Education"].map(education_map)
df["EmploymentType"] = df["EmploymentType"].map(employment_map)
df["MaritalStatus"] = df["MaritalStatus"].map(marital_map)
df["HasMortgage"] = df["HasMortgage"].map(yes_no_map)
df["HasDependents"] = df["HasDependents"].map(yes_no_map)
df["LoanPurpose"] = df["LoanPurpose"].map(loan_purpose_map)
df["HasCoSigner"] = df["HasCoSigner"].map(yes_no_map)

print("✅ Preprocessing done")

# Split dataset using train_test_split from sklearn.model_selection
X = df.drop("Default", axis=1)
y = df["Default"]

print("X shape:", X.shape)
print("y shape:", y.shape)

#Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=69, test_size=0.25, shuffle=True
)

#Applying smote to only the training class
smote = SMOTE(random_state=69)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)



# Build pipeline: Standardization -> SMOTE -> Logistic Regression
pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),             # standardize features
    ("smote", SMOTE(random_state=69)),        # oversample minority class
    ("logr", linear_model.LogisticRegression(max_iter=1000))
])


# Train pipeline (SMOTE applied only to training data inside pipeline)
pipeline.fit(X_train, y_train)
print("✅ Model training complete")


# Evaluating on untouched test set
y_pred = pipeline.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("First 10 predicted probabilities for class 1:", pipeline.predict_proba(X_test)[:10, 1])


# Saving the model
with open("model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model saved as model.pkl")