import pandas as pd
import json
import joblib
import shap

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

#Identify Numeric and Categorical Features
numeric_features = [
    "age_at_screening",
    "prior_crisis_events_12mo",
    "phq2_score",
    "days_since_last_contact"
]
categorical_features = [
    "region",
    "housing_status",
    "substance_use_flag",
    "primary_support_type"
]

#Prepare Numeric Features
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

#Prepare Categorical Features
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

#Combine Preprocessing Steps
preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

#Create the Selected Random Forest Model
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        class_weight="balanced",
        random_state=42
    ))
])

#Set Classification Threshold
classification_threshold = 0.30

#Test Classification Threshold Boundary
test_probability = 0.30

test_probability = 0.30

test_prediction = (
    "crisis"
    if test_probability >= classification_threshold
    else "no_crisis"
)

print("Threshold Boundary Test:", test_prediction)

#Load Training Dataset
data = pd.read_csv("community_risk_screening_train.csv")

#Separate Features and Target
X = data.drop(columns=["crisis_within_90_days"])
y = data["crisis_within_90_days"]

#Training Random Forest Pipeline
model_pipeline.fit(X, y)

#Generate Prediction Probabilities
probabilities = model_pipeline.predict_proba(X)

#Find the Crisis Class
crisis_index = list(model_pipeline.classes_).index("crisis")

#Get Crisis Probabilities
crisis_probabilities = probabilities[:, crisis_index]

#Apply the Classification Threshold
predictions = [
    "crisis" if probability >= classification_threshold else "no_crisis"
    for probability in crisis_probabilities
]

#Get the Trained Random Forest Model
rf_model = model_pipeline.named_steps["model"]

#Prepare Sample Data for SNAP
X_sample = X[numeric_features + categorical_features].head(5)

#Intentionally Break First Record for Testing
X_sample["substance_use_flag"] = X_sample["substance_use_flag"].astype(object)
X_sample.iloc[0, X_sample.columns.get_loc("substance_use_flag")] = "invalid"
X_sample.iloc[1, X_sample.columns.get_loc("phq2_score")] = float("nan")
X_sample.iloc[2, X_sample.columns.get_loc("housing_status")] = None

#Validate Input Features
required_features = numeric_features + categorical_features

def validate_input(input_data):
    missing_features = [
        feature for feature in required_features
        if feature not in input_data.columns
    ]

    if missing_features:
        raise ValueError(f"Missing Required Features: {missing_features}")

    #Check Numeric Feature Types
    for feature in numeric_features:
        if not pd.api.types.is_numeric_dtype(input_data[feature]):
            raise TypeError(f"{feature} must be a numeric type")

    #Check Categorical Feature Types
    for feature in categorical_features:
        if feature == "substance_use_flag":
            if not input_data[feature].dropna().isin([True, False]).all():
                raise TypeError(f"{feature} must contain True or False values")
        elif not(
            pd.api.types.is_string_dtype(input_data[feature])
            or pd.api.types.is_bool_dtype(input_data[feature])
            or pd.api.types.is_categorical_dtype(input_data[feature])
        ):
            raise TypeError(f"{feature} must be a categorical type")

    return True

#Validate Each Record Individually
valid_records = []
rejected_records = []

for i in range(len(X_sample)):
    record = X_sample.iloc[[i]]

    try:
        validate_input(record)
        valid_records.append(record)
    except (ValueError, TypeError) as error:
        rejected_records.append({
            "sample_index": i,
            "error": str(error)
        })

#Combine Valid Records
if valid_records:
    X_valid = pd.concat(valid_records)
else:
    X_valid = pd.DataFrame(columns=required_features)

print("Valid Records:", len(valid_records))
print("Rejected Records:", len(rejected_records))

#Generate Predictions for Valid Records
valid_probabilities = model_pipeline.predict_proba(X_valid)

valid_crisis_probabilities = valid_probabilities[:, crisis_index]

valid_predictions = [
    "crisis" if probability >= classification_threshold else "no_crisis"
    for probability in valid_crisis_probabilities
]

#Transform the Sample Data
x_sample_transform = model_pipeline.named_steps["preprocessor"].transform(X_valid)

#Create SHAP TreeExplainer
explainer = shap.TreeExplainer(rf_model)

#Calculate SHAP Values
shap_values = explainer.shap_values(x_sample_transform)

#Select SHAP Values for Crisis Class
shap_values_crisis = shap_values[:, :, 0]

#Get Processed Feature Names
feature_names = model_pipeline.named_steps["preprocessor"].get_feature_names_out()

#Group SHAP Values by Original Input Feature
shap_feature_groups = {
    "age_at_screening": [0],
    "prior_crisis_events_12mo": [1],
    "phq2_score": [2],
    "days_since_last_contact": [3],
    "region": [4, 5, 6, 7],
    "housing_status": [8, 9, 10, 11],
    "substance_use_flag": [12, 13],
    "primary_support_type": [14, 15, 16, 17, 18]
}

#Calculate Grouped SHAP Values
grouped_shap_values = {}

for feature, indices in shap_feature_groups.items():
    grouped_shap_values[feature] = shap_values_crisis[:, indices].sum(axis=1)

#Prepare Sample Explanations
sample_explanations = []

for i in range(len(X_valid)):
    feature_contributions = {
        feature: float(values[i])
        for feature, values in grouped_shap_values.items()
    }

    sample_explanations.append({
        "sample_index": i,
        "crisis_probability": float(valid_crisis_probabilities[i]),
        "prediction": valid_predictions[i],
        "threshold": classification_threshold,
        "shap_values": feature_contributions
    })



#Results
print("Training Dataset Loaded Successfully!")
print("Random Forest Pipeline Trained Successfully!")
print("Predictions Generated Successfully!")
print("SHAP Values Calculated Successfully!")
print("Model Classes:", rf_model.classes_)
print("SHAP Output Type:", type(shap_values))
print("SHAP Values Shape:", shap_values.shape)
print("Dataset Shape:", data.shape)
print("Crisis SHAP Values Shape:", shap_values_crisis.shape)
print("Processed Feature Names:")
print(feature_names)
print("Grouped SHAP Values:")
for feature, values in grouped_shap_values.items():
    print(feature, values.shape)
print("Sample Explanations Prepared Successfully!")
print("Number of Sample Explanations:", len(sample_explanations))

#Prepare Prediction Logs
prediction_logs = []

#Log Rejected Records
for record in rejected_records:
    rejected_input = X_sample.iloc[record["sample_index"]].to_dict()

    prediction_logs.append({
        "sample_index": record["sample_index"],
        "input_data": {
            key: None if pd.isna(value) else value
            for key, value in rejected_input.items()
        },
        "status": "rejected",
        "error": record["error"]
    })

for i in range(len(X_valid)):
    prediction_logs.append({
        "sample_index": valid_records[i].index[0],
        "input_data": {
            key: None if pd.isna(value) else value
            for key, value in X_valid.iloc[i].to_dict().items()
        },
        "prediction": sample_explanations[i]["prediction"],
        "status": "processed",
        "crisis_probability": sample_explanations[i]["crisis_probability"],
        "threshold": classification_threshold,
        "shap_values": sample_explanations[i]["shap_values"]
    })

#Save Prediction Logs to JSON
with open("prediction_logs.json", "w") as file:
    json.dump(prediction_logs, file, indent=4)

print("Prediction Logs Saved Successfully!")