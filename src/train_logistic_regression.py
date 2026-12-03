
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Load cleaned datasets
train_df = pd.read_csv("data/processed/train_cleaned.csv")
val_df = pd.read_csv("data/processed/validation_cleaned.csv")

# Separate messages and labels
X_train = vectorizer.transform(train_df["cleaned_text"])
X_val = vectorizer.transform(val_df["cleaned_text"])

y_train = train_df["intent"]
y_val = val_df["intent"]

# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Train the model
print("Training Logistic Regression model...")

model.fit(X_train, y_train)

# Predict validation labels
y_pred = model.predict(X_val)

# Evaluate model
accuracy = accuracy_score(y_val, y_pred)

print("\nValidation Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_val, y_pred))

# Save trained model
joblib.dump(model, "models/logistic_regression.pkl")

print("\nLogistic Regression training completed successfully!")
