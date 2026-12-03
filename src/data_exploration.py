import pandas as pd

file_path = "data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(file_path)

# 1. Number of unique categories and intents
print("\nUnique Categories:")
print(df["category"].nunique())

print("\nUnique Intents:")
print(df["intent"].nunique())

# 2. Complete intent distribution
print("\nComplete Intent Distribution:")
print(df["intent"].value_counts().sort_index())

# 3. Understand flags
print("\nUnique Flags:")
print(df["flags"].nunique())

print("\nSample Flags:")
print(df["flags"].value_counts().head(15))

# 4. Relationship between category and intent
print("\nCategory and Intent Relationship:")
print(pd.crosstab(df["category"], df["intent"]))

# 5. Customer message length
df["message_length"] = df["instruction"].str.len()

print("\nMessage Length Statistics:")
print(df["message_length"].describe())

# 6. Check normalized duplicate messages
df["normalized_message"] = (
    df["instruction"]
    .str.lower()
    .str.strip()
)

print("\nNormalized Duplicate Messages:")
print(df["normalized_message"].duplicated().sum())

# 7. Display longest customer messages
print("\nFive Longest Customer Messages:")
print(
    df.nlargest(5, "message_length")[
        ["instruction", "category", "intent"]
    ].to_string(index=False)
)

