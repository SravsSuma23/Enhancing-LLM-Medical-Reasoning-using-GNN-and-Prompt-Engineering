import os
import json

# Path to your QuickUMLS installation
quickumls_path = "/mnt/c/Users/Admin/Desktop/DLprob/UMLS/2021AB/yanjun"

# Path to the CUI→Names dictionary
cui2names_path = os.path.join(quickumls_path, 'cui2names.json')
cui2syn_path = os.path.join(quickumls_path, 'cui2synonyms.json')

# Load the dictionaries
with open(cui2names_path, 'r', encoding='utf-8') as f:
    cui2names = json.load(f)

with open(cui2syn_path, 'r', encoding='utf-8') as f:
    cui2synonyms = json.load(f)

# Example CUI
cui = "C0015967"  # Fever

# Retrieve information
if cui in cui2names:
    names = cui2names[cui]
    synonyms = cui2synonyms.get(cui, [])
    print("CUI:", cui)
    print("Preferred Name:", names[0])
    print("All Names:", names)
    print("Synonyms:", synonyms)
else:
    print(f"CUI {cui} not found in UMLS dictionary.")
