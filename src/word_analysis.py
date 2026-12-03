
import pandas as pd
from collections import Counter
import re

# Load the cleaned training dataset
train_df = pd.read_csv("data/processed/train_cleaned.csv")

# Combine all customer messages into one text
all_text = " ".join(train_df["cleaned_text"].astype(str))

# Extract individual words
words = re.findall(r"\b[a-z]+\b", all_text)

# Count word frequencies
word_counts = Counter(words)

# Display the 30 most common words
print("\nTop 30 Most Common Words:")
for word, count in word_counts.most_common(30):
    print(word, ":", count)

# Display vocabulary size
print("\nTotal Vocabulary Size:", len(word_counts))

# Display number of unique words
print("Unique Words:", len(set(words)))

print("\nWord analysis completed successfully!")
