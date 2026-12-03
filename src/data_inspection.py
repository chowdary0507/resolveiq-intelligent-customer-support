import pandas as pd

# Load the original dataset
file_path = "data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(file_path)

# 1. Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# 2. Column names
print("\nColumn Names:")
print(df.columns.tolist())

# 3. Dataset information
print("\nDataset Information:")
df.info()

# 4. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 6. Category distribution
print("\nCategory Distribution:")
print(df["category"].value_counts())

# 7. Intent distribution
print("\nTop 15 Customer Support Intents:")
print(df["intent"].value_counts().head(15))

# 8. Sample customer messages
print("\nSample Customer Messages:")
print(df[["instruction", "category", "intent"]].head(10).to_string(index=False))
