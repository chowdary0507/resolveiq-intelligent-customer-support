
import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, classification_report

# Load saved vectorizer and Linear SVM model
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/linear_svm.pkl")

# Load test dataset
test_df = pd.read_csv("data/processed/test_cleaned.csv")

# Prepare test messages and actual labels
X_test = vectorizer.transform(test_df["cleaned_text"])
y_test = test_df["intent"]

# Predict customer intents
y_pred = model.predict(X_test)

# Calculate test accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nFINAL TEST ACCURACY:")
print(round(accuracy * 100, 2), "%")

# Display classification report
print("\nFINAL CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nFinal model evaluation completed!")
