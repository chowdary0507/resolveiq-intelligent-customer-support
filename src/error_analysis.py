
import pandas as pd
import joblib

from sklearn.metrics import confusion_matrix, accuracy_score

# Load vectorizer and trained models
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

logistic_model = joblib.load("models/logistic_regression.pkl")
svm_model = joblib.load("models/linear_svm.pkl")

# Load validation dataset
val_df = pd.read_csv("data/processed/validation_cleaned.csv")

# Prepare validation data
X_val = vectorizer.transform(val_df["cleaned_text"])
y_true = val_df["intent"]

# Generate predictions
logistic_pred = logistic_model.predict(X_val)
svm_pred = svm_model.predict(X_val)

# Compare model accuracy
print("\nMODEL ACCURACY COMPARISON")

print(
    "Logistic Regression:",
    round(accuracy_score(y_true, logistic_pred) * 100, 2), "%"
)

print(
    "Linear SVM:",
    round(accuracy_score(y_true, svm_pred) * 100, 2), "%"
)

# Find incorrect SVM predictions
errors = val_df[["instruction", "intent"]].copy()
errors["predicted_intent"] = svm_pred

errors = errors[
    errors["intent"] != errors["predicted_intent"]
]

print("\nTOTAL SVM MISCLASSIFICATIONS:", len(errors))

print("\nFIRST 20 INCORRECT PREDICTIONS:")
print(errors.head(20).to_string(index=False))

# Create confusion matrix
labels = sorted(y_true.unique())

cm = confusion_matrix(
    y_true,
    svm_pred,
    labels=labels
)

confusion_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

# Ignore correct predictions on the diagonal
for label in labels:
    confusion_df.loc[label, label] = 0

# Find the most common confusion pairs
confusion_pairs = confusion_df.stack()
confusion_pairs = confusion_pairs[confusion_pairs > 0]
confusion_pairs = confusion_pairs.sort_values(ascending=False)

print("\nTOP 10 CONFUSION PAIRS:")
print(confusion_pairs.head(10))

print("\nError analysis completed successfully!")
