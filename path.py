from quickumls import QuickUMLS
import pickle
import networkx as nx
import json 
from tqdm import tqdm 
import sys 
import pandas as pd 
import os

# Define base paths - using the correct format for Windows/WSL
DOWNLOADS_PATH = "/mnt/c/Users/Admin/Downloads/"
CUI_AUI_MAPPING_PATH = os.path.join(DOWNLOADS_PATH, "sm_t047_cui_aui_eng.pkl")
SNOMED_GRAPH_PATH = os.path.join(DOWNLOADS_PATH, "SNOMED_CUI_MAJID_Graph_wSelf.pkl")

# Corrected QuickUMLS path - removed the duplicate drive letter
UMLS_DIR = "/mnt/c/Users/Admin/Desktop/DLprob/UMLS/2021AB/yanjun"

batch_idx = sys.argv[1] 

# Load data with updated paths
try:
    cui_aui_mappings = pickle.load(open(CUI_AUI_MAPPING_PATH, "rb")) 
    g = pickle.load(open(SNOMED_GRAPH_PATH, 'rb'))
except FileNotFoundError as e:
    print(f"File not found: {e}")
    print("Please check the file paths and ensure the files exist.")
    sys.exit(1)

# Initialize QuickUMLS matcher
try:
    matcher = QuickUMLS(
        UMLS_DIR,
        overlapping_criteria="score",
        similarity_name="jaccard",
        threshold=0.9
    )
except Exception as e:
    print(f"Error initializing QuickUMLS: {e}")
    print("Please ensure the QuickUMLS data is correctly installed at the specified path")
    sys.exit(1)

# Load progress notes
try:
    progress_notes = json.load(open("All_Progress_Notes.json", "r"))
except FileNotFoundError:
    print("All_Progress_Notes.json not found in current directory.")
    print("Please ensure the file exists or provide the correct path.")
    sys.exit(1)

# Create output directory if not exists
os.makedirs("MIMIC_Paths", exist_ok=True)

# Graph utils functions 
def retrieve_cuis(text, g, matcher):
    output = matcher.match(text)
    cui_output = [ii['cui'] for i in output for ii in i if ii['cui'] in g.nodes]
    terms = [ii['term'] for i in output for ii in i if ii['cui'] in g.nodes]
    return set(cui_output), output, terms

def retrieve_cuis_semantictype(text, g, matcher, semantic_type):
    cui_outputs = []
    terms = []
    output = matcher.match(text)
    for i in output:
        for ii in i:
            if ii['cui'] in g.nodes and semantic_type in list(ii['semtypes']):
                cui_outputs.append(ii['cui'])
                terms.append(ii['term'])
    return set(cui_outputs), output, terms

def retrieve_subgraphs(cuis, g):
    paths = {}
    for c in cuis:
        paths[c] = [] 
        nodes = list(g.neighbors(c))
        for n in nodes:
            edge_label = g.get_edge_data(c, n)['label']
            paths[c].append([n, edge_label])
    return paths 

def retrieve_phrases(paths, cui_aui_mappings):
    phrase_paths = {}
    for s, t in paths.items():
        sp = cui_aui_mappings[s][0][1] 
        phrase_paths[sp] = []
        for tn in t:
            vp = cui_aui_mappings(tn[0])[0][1]
            phrase_paths[sp].append([vp, tn[1]])
    return phrase_paths

def retrieve_neighbors_paths(cui_lists, g):
    cui_neighbors = retrieve_subgraphs(cui_lists, g)
    all_neighbors = [] 
    all_paths = [] 
    for k, v in cui_neighbors.items():
        if not v: continue
        for vv in v:
            all_neighbors.append(vv[0])
            all_paths.append([k, vv[0], vv[1]])
    return all_paths, all_neighbors

def SelectPaths(cui_path, cui_aui_mappings, g, max_k=4):
    outputs = [] 
    for p in cui_path:
        if len(p) > max_k: continue
        p_tmp = [p[0]]
        for s in range(len(p)):
            if s < len(p)-1:
                edge = g.get_edge_data(p[s], p[s+1])['label']
                p_tmp.extend([edge, p[s+1]]) 
        outputs.append(p_tmp)
    return outputs

def build_cui_paths(a_cuis, all_p_cuis, g):
    all_paths = [] 
    for a_c in set(a_cuis):
        for p_c in set(all_p_cuis):
            min_l = 0 
            if nx.has_path(g, a_c, p_c):
                if nx.shortest_path_length(g, a_c, p_c) > 2: continue
                paths = list(nx.all_shortest_paths(g, a_c, p_c))
                min_l = min(len(p) for p in paths)
            elif nx.has_path(g, p_c, a_c):
                if nx.shortest_path_length(g, p_c, a_c) > 2: continue
                paths = list(nx.all_shortest_paths(g, p_c, a_c))
                min_l = min(len(p) for p in paths)
            if min_l:
                all_paths.extend(p for p in paths if len(p) == min_l)
    return all_paths

if __name__ == "__main__":
    batch_begins = int(batch_idx) * 1500 
    batch_ends = batch_begins + 1500 
    print(f"Processing notes {batch_begins} to {batch_ends}")
    
    all_output_paths = {}
    for idx, record in enumerate(tqdm(progress_notes[batch_begins:batch_ends])):
        note = record[10]
        row_id = record[0]
        if "Assessment and Plan" not in note: continue
            
        aps = note.split("Assessment and Plan")[-1] 
        a = aps.split("#")[0]
        ps = " ".join(aps.split("#")[1:])
        
        a_cui_outputs, _, a_terms = retrieve_cuis(a, g, matcher) 
        eg_p_cuis, _, eg_p_terms = retrieve_cuis_semantictype(ps, g, matcher, "T047")
        
        if len(eg_p_cuis) > 10 or not eg_p_cuis or not a_cui_outputs: 
            continue
            
        all_paths = build_cui_paths(list(a_cui_outputs), list(eg_p_cuis), g)
        if not all_paths: continue
            
        outputs = SelectPaths(all_paths, cui_aui_mappings, g, 3)
        if outputs:
            all_output_paths[idx] = {
                'input text': a,
                'input A CUI': list(a_cui_outputs),
                'input P CUI': list(eg_p_cuis),
                'input context': a_terms,
                'paths': outputs
            }

    output_path = os.path.join("MIMIC_Paths", f"batch_{batch_begins}.json")
    with open(output_path, "w") as jout:
        json.dump(all_output_paths, jout)