
import pandas as pd

file_path = "data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(file_path)

# Normalize customer messages
df["normalized_message"] = (
    df["instruction"]
    .str.lower()
    .str.strip()
)

# Find messages that occur more than once
duplicate_groups = (
    df.groupby("normalized_message")
    .agg(
        occurrences=("intent", "size"),
        unique_intents=("intent", "nunique"),
        unique_categories=("category", "nunique")
    )
    .reset_index()
)

repeated_messages = duplicate_groups[
    duplicate_groups["occurrences"] > 1
]

# Find repeated messages with conflicting intents
conflicting_messages = repeated_messages[
    repeated_messages["unique_intents"] > 1
]

print("\nTotal Dataset Records:")
print(len(df))

print("\nNumber of Repeated Message Groups:")
print(len(repeated_messages))

print("\nTotal Records in Repeated Groups:")
print(repeated_messages["occurrences"].sum())

print("\nRepeated Messages with Different Intents:")
print(len(conflicting_messages))

print("\nRepeated Messages with Different Categories:")
print(
    (repeated_messages["unique_categories"] > 1).sum()
)

# Display conflicting examples
if len(conflicting_messages) > 0:

    print("\nExamples of Conflicting Messages:")

    conflict_examples = df[
        df["normalized_message"].isin(
            conflicting_messages["normalized_message"]
        )
    ]

    print(
        conflict_examples[
            ["instruction", "category", "intent"]
        ].head(20).to_string(index=False)
    )

# Verify whether each intent maps to one category
intent_category_counts = (
    df.groupby("intent")["category"].nunique()
)

print("\nIntents Mapping to Multiple Categories:")
print((intent_category_counts > 1).sum())

print("\nCategory Mapping:")
print(
    df[["intent", "category"]]
    .drop_duplicates()
    .sort_values("intent")
    .to_string(index=False)
)

