from datasets import load_dataset
from collections import Counter

# Load MedSynth dataset
ds = load_dataset("Ahmad0067/MedSynth", split="train")

# Extract ICD10_desc column
icd10_list = ds['ICD10_desc']

# Count occurrences of each ICD10_desc
icd10_counts = Counter(icd10_list)

# Print number of unique ICD10_desc entries
print(f"Number of unique ICD10_desc entries: {len(icd10_counts)}\n")

# Print counts for all ICD10_desc entries (or first 20 as sample)
print("ICD10_desc counts (sample 20):")
for idx, (desc, count) in enumerate(icd10_counts.items()):
    if idx < 20:  # change or remove this to print all
        print(f"{idx+1}: {desc} -> {count}")

# Optional: Save counts to a file
with open("ICD10_desc_counts.txt", "w") as f:
    for desc, count in icd10_counts.items():
        f.write(f"{desc} -> {count}\n")
