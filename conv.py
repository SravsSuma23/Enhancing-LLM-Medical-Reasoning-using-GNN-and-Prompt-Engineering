import json
import pickle
import os
from collections import defaultdict

# ==================== PATHS CONFIGURATION ====================
# Update these paths according to your setup
CUI_AUI_MAPPING_PATH = "C:/Users/Admin/Downloads/sm_t047_cui_aui_eng.pkl"
CUI_VOCAB_PATH = "E:/MIMIC_Models/k2_N8_H3_CLV4_CosinewBERT_stack04-10-25-16/cui_vocab.pkl"

# Input paths
TRAIN_OUTPUT_PATH = "E:/MIMIC_Models/k2_N8_H3_CLV4_CosinewBERT_stack04-10-25-16/train_output.json"
TEST_OUTPUT_PATH = "E:/MIMIC_Models/k2_N8_H3_CLV4_CosinewBERT_stack04-10-25-16/test_output.json"

# Output paths for converted files
TRAIN_OUTPUT_CONVERTED = "E:/MIMIC_Models/k2_N8_H3_CLV4_CosinewBERT_stack04-10-25-16/train_output_converted.json"
TEST_OUTPUT_CONVERTED = "E:/MIMIC_Models/k2_N8_H3_CLV4_CosinewBERT_stack04-10-25-16/test_output_converted.json"

# ==================== LOAD CUI-AUI MAPPINGS ====================
def load_cui_aui_mappings(mapping_path):
    """Load CUI to AUI mappings and extract preferred terms"""
    try:
        with open(mapping_path, 'rb') as f:
            cui_aui_mappings = pickle.load(f)
        
        # Create CUI to preferred term mapping
        # Each CUI maps to list of (AUI, term) pairs - we take the first term as preferred
        cui_to_preferred = {}
        for cui, aui_terms in cui_aui_mappings.items():
            if aui_terms:  # Check if list is not empty
                # Take the first term as preferred term
                preferred_term = aui_terms[0][1] if len(aui_terms[0]) > 1 else aui_terms[0][0]
                cui_to_preferred[cui] = preferred_term
            else:
                cui_to_preferred[cui] = f"UNKNOWN_{cui}"
        
        print(f"Loaded {len(cui_to_preferred)} CUI to preferred term mappings")
        return cui_to_preferred
    except Exception as e:
        print(f"Error loading CUI-AUI mappings: {e}")
        return {}

# ==================== LOAD CUI VOCABULARY ====================
def load_cui_vocab(vocab_path):
    """Load CUI vocabulary mapping indices to CUIs"""
    try:
        with open(vocab_path, 'rb') as f:
            cui_vocab = pickle.load(f)
        
        print(f"Loaded CUI vocabulary with {len(cui_vocab)} entries")
        
        # Create reverse mapping (index to CUI)
        rev_cui_vocab = {}
        if isinstance(cui_vocab, dict):
            # If it's a dictionary mapping CUI to index
            rev_cui_vocab = {idx: cui for cui, idx in cui_vocab.items()}
        elif isinstance(cui_vocab, list):
            # If it's a list where index position corresponds to CUI
            rev_cui_vocab = {idx: cui for idx, cui in enumerate(cui_vocab)}
        
        print(f"Created reverse vocabulary with {len(rev_cui_vocab)} entries")
        return rev_cui_vocab
    except Exception as e:
        print(f"Error loading CUI vocabulary: {e}")
        return {}

# ==================== CUI TO PREFERRED TEXT CONVERSION ====================
def convert_cui_to_preferred(text, cui_mapping):
    """Convert CUI codes in text to their preferred terms"""
    import re
    
    # Pattern to match CUI codes (C followed by 7 digits)
    cui_pattern = r'C\d{7}'
    
    def replace_cui(match):
        cui_code = match.group()
        return cui_mapping.get(cui_code, cui_code)
    
    # Replace all CUI codes in the text
    converted_text = re.sub(cui_pattern, replace_cui, text)
    return converted_text

def convert_index_path_to_preferred(path_text, rev_cui_vocab, cui_mapping):
    """Convert path containing indices to preferred terms"""
    import re
    
    # Pattern to match numbers (indices)
    index_pattern = r'\b\d+\b'
    
    def replace_index(match):
        index_str = match.group()
        try:
            index = int(index_str)
            # Get CUI from reverse vocabulary
            cui = rev_cui_vocab.get(index, f"UNKNOWN_IDX_{index}")
            # Convert CUI to preferred term
            preferred_term = cui_mapping.get(cui, cui)
            return preferred_term
        except ValueError:
            return index_str
    
    # Replace all indices in the path text
    converted_path = re.sub(index_pattern, replace_index, path_text)
    return converted_path

def convert_path_list_to_preferred(paths_list, rev_cui_vocab, cui_mapping):
    """Convert a list of paths to use preferred terms"""
    converted_paths = []
    for path_text in paths_list:
        # Check if the path contains indices (numbers) or CUIs
        if any(char.isdigit() for char in path_text) and not 'C' in path_text:
            # Path contains indices, convert them
            converted_path = convert_index_path_to_preferred(path_text, rev_cui_vocab, cui_mapping)
        else:
            # Path contains CUIs, convert directly
            converted_path = convert_cui_to_preferred(path_text, cui_mapping)
        converted_paths.append(converted_path)
    
    return converted_paths

# ==================== PROCESS DATA ====================
def process_paths_only_output(input_path, output_path, rev_cui_vocab, cui_mapping):
    """Process JSON files that contain only paths (no separate labels/paths structure)"""
    try:
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        converted_data = {}
        
        for sample_id, paths_list in data.items():
            # Convert all paths in the list
            converted_paths = convert_path_list_to_preferred(paths_list, rev_cui_vocab, cui_mapping)
            converted_data[sample_id] = converted_paths
        
        # Save converted data
        with open(output_path, 'w') as f:
            json.dump(converted_data, f, indent=2, ensure_ascii=False)
        
        print(f"File converted and saved to: {output_path}")
        
        # Show sample conversion
        if converted_data:
            first_sample_id = next(iter(converted_data))
            first_sample_paths = converted_data[first_sample_id]
            print(f"Sample converted paths for {first_sample_id}:")
            for i, path in enumerate(first_sample_paths[:2]):  # Show first 2 paths
                print(f"  {i+1}: {path}")
        
        return converted_data
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return {}

# ==================== MAIN EXECUTION ====================
def main():
    # Load CUI to preferred term mappings
    cui_mapping = load_cui_aui_mappings(CUI_AUI_MAPPING_PATH)
    
    if not cui_mapping:
        print("Failed to load CUI mappings. Exiting.")
        return
    
    # Load CUI vocabulary
    rev_cui_vocab = load_cui_vocab(CUI_VOCAB_PATH)
    
    if not rev_cui_vocab:
        print("Failed to load CUI vocabulary. Exiting.")
        return
    
    # Process train_output.json
    if os.path.exists(TRAIN_OUTPUT_PATH):
        print("\nProcessing train_output.json...")
        process_paths_only_output(TRAIN_OUTPUT_PATH, TRAIN_OUTPUT_CONVERTED, rev_cui_vocab, cui_mapping)
    else:
        print(f"Train output file not found: {TRAIN_OUTPUT_PATH}")
    
    # Process test_output.json
    if os.path.exists(TEST_OUTPUT_PATH):
        print("\nProcessing test_output.json...")
        process_paths_only_output(TEST_OUTPUT_PATH, TEST_OUTPUT_CONVERTED, rev_cui_vocab, cui_mapping)
    else:
        print(f"Test output file not found: {TEST_OUTPUT_PATH}")
    
    print("\nConversion completed!")
    print(f"Converted files saved to:")
    if os.path.exists(TRAIN_OUTPUT_CONVERTED):
        print(f"  - Train: {TRAIN_OUTPUT_CONVERTED}")
    if os.path.exists(TEST_OUTPUT_CONVERTED):
        print(f"  - Test: {TEST_OUTPUT_CONVERTED}")

# ==================== SAMPLE OUTPUT FORMAT ====================
def show_sample_conversion():
    """Show a sample of how the conversion works"""
    sample_cui_mapping = {
        "C0018681": "Headache",
        "C1565171": "Severity mild",
        "C1565172": "Severity moderate",
        "C4302175": "Headache quality",
        "C4546302": "Headache timing",
        "C4302174": "Headache associated symptom",
        "C4520465": "Headache location",
        "C4520346": "Headache duration",
        "C1960629": "Headache associated condition"
    }
    
    sample_path = "C0018681 -->has definitional manifestation --> C1565171 --> self --> C1565171"
    converted = convert_cui_to_preferred(sample_path, sample_cui_mapping)
    
    print("Sample conversion:")
    print(f"Original: {sample_path}")
    print(f"Converted: {converted}")

if __name__ == "__main__":
    # Show sample conversion
    show_sample_conversion()
    print("\n" + "="*50 + "\n")
    
    # Run main conversion
    main()