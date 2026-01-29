import pickle
import json 
from transformers import AutoTokenizer, AutoModel
import numpy as np
import time
import torch
import torch.nn.functional as F
from tqdm import tqdm 
import os

# ================== DATASET PATHS ==================
CUI_AUI_MAPPING_PATH = r"C:\Users\Admin\Downloads\sm_t047_cui_aui_eng.pkl"
SNOMED_GRAPH_PATH = r"C:\Users\Admin\Downloads\SNOMED_CUI_MAJID_Graph_wSelf.pkl"
OUTPUT_PATH = r"C:\Users\Admin\Downloads\GraphModel_SNOMED_CUI_Embedding.pkl"  # Fixed constant name
# ===================================================

# Load the SNOMED graph
g = pickle.load(open(SNOMED_GRAPH_PATH, "rb"))
# Get all CUIs from the graph nodes
all_cuis = list(g.nodes())

# Load CUI-AUI mappings
cui_aui_mappings = pickle.load(open(CUI_AUI_MAPPING_PATH, "rb"))

# Initialize model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
model = AutoModel.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

def generate_cui_emb(cuis, model, tokenizer):
    """
    Given a list of CUIs, generate CUI embeddings based on the phrase mappings
    """
    cui_phrases = []
    valid_cuis = []
    
    for c in cuis:
        # Check if CUI exists in mappings
        if c in cui_aui_mappings and cui_aui_mappings[c]:
            # Concatenate atomic phrases of a CUI with [SEP]
            text = " [SEP] ".join([i[1] for i in cui_aui_mappings[c]])
            cui_phrases.append(text)
            valid_cuis.append(c)
        else:
            print(f"Warning: CUI {c} not found in mappings or has no phrases")
    
    if not cui_phrases:
        return None, valid_cuis
    
    # Tokenize with batching
    task_tks = tokenizer.batch_encode_plus(
        cui_phrases,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt"
    )
    
    # Generate embeddings
    with torch.no_grad():
        src_outputs = model(**task_tks.to(device))
    cui_reprs = src_outputs.pooler_output  # B X H
    return cui_reprs, valid_cuis

# Generate embeddings in batches
batch_size = 32
cui_embeddings = {}
total_batches = (len(all_cuis) // batch_size + 1)

for batch_idx in tqdm(range(total_batches)):
    start_idx = batch_idx * batch_size
    end_idx = min((batch_idx + 1) * batch_size, len(all_cuis))
    batch_cuis = all_cuis[start_idx:end_idx]
    
    outputs, valid_cuis = generate_cui_emb(batch_cuis, model, tokenizer)
    
    if outputs is not None:
        for i, cui in enumerate(valid_cuis):
            cui_embeddings[cui] = outputs[i].cpu().numpy()

# Save embeddings using the correct constant name
with open(OUTPUT_PATH, "wb") as outf:
    pickle.dump(cui_embeddings, outf, protocol=pickle.HIGHEST_PROTOCOL)

print(f"Successfully generated embeddings for {len(cui_embeddings)} CUIs")
print(f"Saved embeddings to {OUTPUT_PATH}")  # Fixed variable name

# Optional: Verify embeddings
print("\nSample embeddings:")
for i, (cui, emb) in enumerate(cui_embeddings.items()):
    if i >= 3:  # Show first 3 samples
        break
    print(f"CUI: {cui}, Embedding shape: {emb.shape}, Norm: {np.linalg.norm(emb):.4f}")