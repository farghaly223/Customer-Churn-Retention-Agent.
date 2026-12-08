
from src.preprocessing import load_raw_data, clean_data
from src.predict import predict_churn

# Load the original IBM Telco dataset
raw = load_raw_data()
clean = clean_data(raw)

print("Dataset rows:", len(raw))
print("Dataset columns:", len(raw.columns))
print()

# Test one customer from each actual Churn class
for label in ["Yes", "No"]:
    idx = raw.index[raw["Churn"] == label][0]

    customer_id = raw.iloc[idx]["customerID"]

    # Get the customer's actual features, excluding Churn
    record = clean.iloc[idx].drop("Churn").to_dict()

    # Predict using the saved ML model
    result = predict_churn(record)

    print("Customer ID:", customer_id)
    print("Actual Churn:", label)
    print("Prediction:", result)
    print("-" * 50)
