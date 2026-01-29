from datasets import load_dataset

# Load dataset from Hugging Face
ds = load_dataset("Ahmad0067/MedSynth")

# Convert the 'train' split to a pandas DataFrame
train_df = ds["train"].to_pandas()

# Save the DataFrame as a CSV file
csv_path = "C:/Users/Admin/Downloads/MedSynth.csv"
train_df.to_csv(csv_path, index=False, encoding="utf-8")

print(f"CSV file saved at: {csv_path}")
