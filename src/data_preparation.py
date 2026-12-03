
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Load original dataset
file_path = "data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(file_path)

# Create normalized messages for duplicate grouping
df["normalized_message"] = (
    df["instruction"]
    .str.lower()
    .str.strip()
)

# Keep one record for each unique message group
message_groups = (
    df[["normalized_message", "intent"]]
    .drop_duplicates(subset="normalized_message")
)

print("\nTotal Dataset Records:", len(df))
print("Unique Message Groups:", len(message_groups))

# First split: 85% training + validation, 15% testing
train_val_groups, test_groups = train_test_split(
    message_groups,
    test_size=0.15,
    random_state=42,
    stratify=message_groups["intent"]
)

# Second split: 70% training, 15% validation overall
train_groups, val_groups = train_test_split(
    train_val_groups,
    test_size=0.1764705882,
    random_state=42,
    stratify=train_val_groups["intent"]
)

# Create sets of normalized messages
train_messages = set(train_groups["normalized_message"])
val_messages = set(val_groups["normalized_message"])
test_messages = set(test_groups["normalized_message"])

# Assign original records to their respective splits
train_df = df[
    df["normalized_message"].isin(train_messages)
].copy()

val_df = df[
    df["normalized_message"].isin(val_messages)
].copy()

test_df = df[
    df["normalized_message"].isin(test_messages)
].copy()

# Keep only useful project columns
selected_columns = ["instruction", "category", "intent"]

train_df = train_df[selected_columns]
val_df = val_df[selected_columns]
test_df = test_df[selected_columns]

# Create processed data folder
os.makedirs("data/processed", exist_ok=True)

# Save datasets
train_df.to_csv("data/processed/train.csv", index=False)
val_df.to_csv("data/processed/validation.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

# Display split sizes
print("\nDataset Split Results:")
print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Testing:", test_df.shape)

# Verify intent classes
print("\nUnique Training Intents:", train_df["intent"].nunique())
print("Unique Validation Intents:", val_df["intent"].nunique())
print("Unique Testing Intents:", test_df["intent"].nunique())

# Verify no exact normalized messages cross splits
train_val_overlap = train_messages.intersection(val_messages)
train_test_overlap = train_messages.intersection(test_messages)
val_test_overlap = val_messages.intersection(test_messages)

print("\nMessage Group Overlap:")
print("Train vs Validation:", len(train_val_overlap))
print("Train vs Test:", len(train_test_overlap))
print("Validation vs Test:", len(val_test_overlap))

# Check category distribution
print("\nTraining Category Distribution:")
print(train_df["category"].value_counts())

print("\nValidation Category Distribution:")
print(val_df["category"].value_counts())

print("\nTesting Category Distribution:")
print(test_df["category"].value_counts())

print("\nDataset preparation completed successfully!")

