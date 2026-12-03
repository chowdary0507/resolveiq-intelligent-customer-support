
import re
import pandas as pd

# Function to clean customer messages
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Replace template placeholders
    text = re.sub(r"\{\{.*?\}\}", " placeholder ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # Remove spaces from beginning and end
    text = text.strip()

    return text


# Load all three datasets
train_df = pd.read_csv("data/processed/train.csv")
val_df = pd.read_csv("data/processed/validation.csv")
test_df = pd.read_csv("data/processed/test.csv")

# Apply text preprocessing
train_df["cleaned_text"] = train_df["instruction"].apply(clean_text)
val_df["cleaned_text"] = val_df["instruction"].apply(clean_text)
test_df["cleaned_text"] = test_df["instruction"].apply(clean_text)

# Save cleaned datasets
train_df.to_csv("data/processed/train_cleaned.csv", index=False)
val_df.to_csv("data/processed/validation_cleaned.csv", index=False)
test_df.to_csv("data/processed/test_cleaned.csv", index=False)

# Display preprocessing examples
print("\nOriginal and Cleaned Messages:")

print(
    train_df[["instruction", "cleaned_text"]]
    .head(10)
    .to_string(index=False)
)

# Verify dataset sizes
print("\nCleaned Dataset Shapes:")
print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Testing:", test_df.shape)

# Verify missing values
print("\nMissing Cleaned Messages:")
print("Training:", train_df["cleaned_text"].isnull().sum())
print("Validation:", val_df["cleaned_text"].isnull().sum())
print("Testing:", test_df["cleaned_text"].isnull().sum())

print("\nText preprocessing completed successfully!")

