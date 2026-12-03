
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Load cleaned datasets
train_df = pd.read_csv("data/processed/train_cleaned.csv")
val_df = pd.read_csv("data/processed/validation_cleaned.csv")
test_df = pd.read_csv("data/processed/test_cleaned.csv")

# Separate input messages and target labels
X_train = train_df["cleaned_text"]
X_val = val_df["cleaned_text"]
X_test = test_df["cleaned_text"]

y_train = train_df["intent"]
y_val = val_df["intent"]
y_test = test_df["intent"]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

# Learn vocabulary only from training messages
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform validation and testing messages
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

# Save the vectorizer
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

# Display feature matrix shapes
print("\nTF-IDF Feature Shapes:")
print("Training:", X_train_tfidf.shape)
print("Validation:", X_val_tfidf.shape)
print("Testing:", X_test_tfidf.shape)

# Display vocabulary size
print("\nTF-IDF Vocabulary Size:", len(vectorizer.vocabulary_))

# Display sample features
print("\nFirst 20 Vocabulary Features:")
print(list(vectorizer.get_feature_names_out()[:20]))

print("\nTF-IDF feature extraction completed successfully!")
