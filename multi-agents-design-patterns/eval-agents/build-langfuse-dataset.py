import os
import pandas as pd
from datasets import load_dataset
from langfuse import Langfuse
from dotenv import load_dotenv

load_dotenv()

# Langfuse credentials are read from environment variables:
#   LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
langfuse = Langfuse()

# Load English-Spanish translation dataset from Hugging Face
print("Loading dataset from Hugging Face...")
dataset = load_dataset("opus_books", "en-es", split="train[:50]")
df = pd.DataFrame(dataset)

# Display sample data
print("\nFirst few rows of the dataset:")
for i, row in df.head().iterrows():
    print(f"English: {row['translation']['en']}")
    print(f"Spanish: {row['translation']['es']}")
    print("-" * 50)

# Define Langfuse dataset name
langfuse_dataset_name = "en-es-translation-benchmark"

# Create a dataset in Langfuse
print(f"\nCreating dataset '{langfuse_dataset_name}' in Langfuse...")
try:
    langfuse.create_dataset(
        name=langfuse_dataset_name,
        description="English-Spanish translation dataset from opus_books",
        metadata={
            "source": "opus_books",
            "language_pair": "en-es",
            "type": "benchmark",
        },
    )
    print("Dataset created successfully.")
except Exception as e:
    print(f"Note: {e}")
    print("Dataset might already exist, continuing with item creation...")

# Add dataset items from Hugging Face dataset to Langfuse
print("\nAdding items to Langfuse dataset...")
count = 0
for idx, row in df.iterrows():
    langfuse.create_dataset_item(
        dataset_name=langfuse_dataset_name,
        input={"text": row["translation"]["en"]},
        expected_output={"text": row["translation"]["es"]},
    )
    count += 1
    if count % 10 == 0:
        print(f"Added {count} items...")
    if idx >= 49:
        break

langfuse.flush()
print(f"\nSuccessfully uploaded {count} translation examples to Langfuse dataset '{langfuse_dataset_name}'")
print("You can now use this dataset for evaluating your translation agent.")
