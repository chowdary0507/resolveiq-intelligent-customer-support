
import pandas as pd
import joblib

# Load model and vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/linear_svm.pkl")

# Load validation dataset
df = pd.read_csv("data/processed/validation_cleaned.csv")

# Prepare messages and actual labels
X_val = vectorizer.transform(df["cleaned_text"])
df["predicted_intent"] = model.predict(X_val)

# Keep only incorrect predictions
errors = df[df["intent"] != df["predicted_intent"]].copy()

# Normalize messages for grouping
errors["normalized_message"] = (
    errors["instruction"]
    .str.lower()
    .str.strip()
)

# Count repeated error patterns
error_patterns = (
    errors.groupby(
        ["intent", "predicted_intent", "normalized_message"]
    )
    .size()
    .reset_index(name="error_count")
    .sort_values("error_count", ascending=False)
)

# Display most frequent repeated mistakes
print("\nTOP 15 REPEATED ERROR PATTERNS:")
print(error_patterns.head(15).to_string(index=False))

# Summary
print("\nERROR SUMMARY")
print("Total incorrect rows:", len(errors))
print("Unique incorrect messages:", errors["normalized_message"].nunique())
print("Repeated error rows:", 
      len(errors) - errors["normalized_message"].nunique())

# Count errors by actual intent
print("\nERRORS BY ACTUAL INTENT:")
print(errors["intent"].value_counts())

print("\nError pattern analysis completed successfully!")
