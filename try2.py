#!/usr/bin/env python3
# match_with_mapping_train_test.py
# Usage: python3 match_with_mapping_train_test.py

import os
import sys
import json
import pickle
import pandas as pd
from quickumls import QuickUMLS
from rapidfuzz import process, fuzz
import networkx as nx
from tqdm import tqdm
from collections import defaultdict
import random

# ---------------- CONFIG ----------------
DOWNLOADS_PATH = "/mnt/c/Users/Admin/Downloads"
CSV_PATH = os.path.join(DOWNLOADS_PATH, "archive", "Symptom2Disease.csv")
QUICKUMLS_DIR = "/mnt/c/Users/Admin/Desktop/DLprob/UMLS/2021AB/yanjun"
CUI_AUI_MAPPING_PATH = os.path.join(DOWNLOADS_PATH, "sm_t047_cui_aui_eng.pkl")
SNOMED_GRAPH_PATH = os.path.join(DOWNLOADS_PATH, "SNOMED_CUI_MAJID_Graph_wSelf.pkl")
OUTPUT_DIR = "MIMIC_Paths"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- Load CSV ----------------
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV dataset not found: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
if not {"label", "text"}.issubset(df.columns):
    raise ValueError("CSV must contain 'label' and 'text' columns")

# ---------------- Initialize QuickUMLS ----------------
if not os.path.isdir(QUICKUMLS_DIR):
    raise FileNotFoundError(f"QuickUMLS index folder not found: {QUICKUMLS_DIR}")

matcher = QuickUMLS(
    QUICKUMLS_DIR,
    overlapping_criteria="score",
    similarity_name="jaccard",
    threshold=0.7
)
print("QuickUMLS initialized.")

# ---------------- Load CUI->AUI Mapping ----------------
term_to_cuis = {}
all_terms_for_fuzzy = []
if os.path.exists(CUI_AUI_MAPPING_PATH):
    try:
        data = pickle.load(open(CUI_AUI_MAPPING_PATH, "rb"))
        for cui, entries in data.items():
            for ent in entries:
                term = None
                if isinstance(ent, (list, tuple)):
                    for x in ent:
                        if isinstance(x, str) and len(x) > 0:
                            term = x
                    if term is None and len(ent) > 1 and isinstance(ent[1], str):
                        term = ent[1]
                elif isinstance(ent, str):
                    term = ent
                if term:
                    key = term.strip().lower()
                    if key not in term_to_cuis:
                        term_to_cuis[key] = set()
                    term_to_cuis[key].add(cui)
        all_terms_for_fuzzy = list(term_to_cuis.keys())
        print(f"Loaded mapping file with {len(term_to_cuis)} unique mapped terms.")
    except Exception as e:
        print("Failed to load CUI->AUI mapping pickle:", e)
        term_to_cuis = {}
        all_terms_for_fuzzy = []
else:
    print("CUI->AUI mapping pickle not found, continuing without it.")

# ---------------- Load SNOMED Graph ----------------
g = None
if os.path.exists(SNOMED_GRAPH_PATH):
    try:
        g = pickle.load(open(SNOMED_GRAPH_PATH, "rb"))
        print(f"SNOMED graph loaded: nodes={len(g.nodes)}, edges={len(g.edges)}")
    except Exception as e:
        print("Warning: couldn't load SNOMED graph:", e)

# ---------------- Helper Functions ----------------
def quickumls_match(text, best_match=False, ignore_syntax=True):
    try:
        matches = matcher.match(text, best_match=best_match, ignore_syntax=ignore_syntax)
    except Exception as e:
        print("QuickUMLS error:", e)
        return [], []
    if not matches:
        return [], []
    cuis, terms = [], []
    seen = set()
    for grp in matches:
        for hit in grp:
            c = hit.get("cui")
            t = hit.get("term")
            if c and c not in seen:
                seen.add(c)
                cuis.append(c)
                terms.append(t if t else "")
    return cuis, terms

def exact_mapping_lookup(s):
    return list(term_to_cuis.get(s.strip().lower(), []))

def fuzzy_mapping_lookup(s, top_k=5, score_cutoff=80):
    if not all_terms_for_fuzzy:
        return []
    query = s.strip().lower()
    matches = process.extract(query, all_terms_for_fuzzy, scorer=fuzz.QRatio, limit=top_k)
    out = set()
    for term, score, _ in matches:
        if score >= score_cutoff:
            cuis = term_to_cuis.get(term, [])
            for c in cuis:
                out.add(c)
    return list(out)

def filter_cuis_by_graph(cuis):
    if g is None:
        return list(cuis)
    return [c for c in cuis if c in g.nodes]

# ---------------- Main Matching Loop ----------------
results = {}
rows_with_info = 0
unique_labels = sorted(df['label'].unique())
label_cache = {}

for label in unique_labels:
    label_info = {"label": label, "quickumls_cuis": [], "quickumls_terms": [], 
                  "mapped_cuis_exact": [], "mapped_cuis_fuzzy": [], "final_cuis": []}
    q_cuis, q_terms = quickumls_match(label)
    label_info["quickumls_cuis"] = q_cuis
    label_info["quickumls_terms"] = q_terms
    exact_cuis = exact_mapping_lookup(label)
    label_info["mapped_cuis_exact"] = exact_cuis
    fuzzy_cuis = fuzzy_mapping_lookup(label, top_k=10)
    label_info["mapped_cuis_fuzzy"] = fuzzy_cuis
    combined = []
    for source in (q_cuis, exact_cuis, fuzzy_cuis):
        for c in source:
            if c not in combined:
                combined.append(c)
    label_info["final_cuis"] = filter_cuis_by_graph(combined)
    label_cache[label] = label_info

# ---------------- Row-wise processing ----------------
for idx, row in tqdm(df.iterrows(), total=len(df)):
    label = row['label']
    text = row['text']
    label_info = label_cache.get(label, {})
    label_cuis = label_info.get("final_cuis", [])
    text_q_cuis, text_q_terms = quickumls_match(text)
    if not text_q_cuis:
        text_q_cuis = list(dict.fromkeys(exact_mapping_lookup(text) + fuzzy_mapping_lookup(text, top_k=10, score_cutoff=85)))
    text_cuis_in_graph = filter_cuis_by_graph(text_q_cuis)
    text_cuis_to_use = text_cuis_in_graph if text_cuis_in_graph else text_q_cuis

    if not label_cuis and not text_cuis_to_use:
        continue

    paths = []
    if g is not None and label_cuis and text_cuis_to_use:
        for a in label_cuis:
            for p in text_cuis_to_use:
                try:
                    if nx.has_path(g, a, p):
                        if nx.shortest_path_length(g, a, p) <= 2:
                            paths += list(nx.all_shortest_paths(g, a, p))
                    elif nx.has_path(g, p, a):
                        if nx.shortest_path_length(g, p, a) <= 2:
                            paths += list(nx.all_shortest_paths(g, p, a))
                except Exception:
                    continue
        # dedupe
        paths = [list(t) for t in {tuple(x) for x in paths}]

    result = {
        "label": label,
        "text": text,
        "label_final_cuis": label_cuis,
        "text_cuis": text_q_cuis,
        "text_cuis_in_graph": text_cuis_in_graph,
        "paths": paths
    }
    results[idx] = result
    rows_with_info += 1

print(f"Total rows with any CUI/path info: {rows_with_info}")

# ---------------- Train/Test Split ----------------
# Stratified split: 10% of each class for test
train_data = {}
test_data = {}

label_to_indices = defaultdict(list)
for idx, res in results.items():
    label_to_indices[res['label']].append(idx)

for label, indices in label_to_indices.items():
    n_test = max(1, int(len(indices) * 0.1))
    random.shuffle(indices)
    test_idxs = indices[:n_test]
    train_idxs = indices[n_test:]
    for i in train_idxs:
        train_data[i] = results[i]
    for i in test_idxs:
        test_data[i] = results[i]

# ---------------- Save JSONs ----------------
train_file = os.path.join(OUTPUT_DIR, "train.json")
test_file = os.path.join(OUTPUT_DIR, "test.json")
with open(train_file, "w") as f:
    json.dump(train_data, f, indent=2)
with open(test_file, "w") as f:
    json.dump(test_data, f, indent=2)

print(f"Train set saved ({len(train_data)} rows):", train_file)
print(f"Test set saved ({len(test_data)} rows):", test_file)
