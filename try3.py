import os
os.chdir("E:/")
import os

from quickumls import QuickUMLS
import pickle
import networkx as nx
import json 
from tqdm import tqdm 
import sys 
import pandas as pd 
import os
import random
import re
from rapidfuzz import process, fuzz
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Define base paths
DOWNLOADS_PATH = "/mnt/c/Users/Admin/Downloads"
CUI_AUI_MAPPING_PATH = os.path.join(DOWNLOADS_PATH, "sm_t047_cui_aui_eng.pkl")
SNOMED_GRAPH_PATH = os.path.join(DOWNLOADS_PATH, "SNOMED_CUI_MAJID_Graph_wSelf.pkl")
UMLS_DIR = "/mnt/c/Users/Admin/Desktop/DLprob/UMLS/2021AB/yanjun"

# Load data
try:
    cui_aui_mappings = pickle.load(open(CUI_AUI_MAPPING_PATH, "rb")) 
    g = pickle.load(open(SNOMED_GRAPH_PATH, 'rb'))
    print(f"Loaded graph with {len(g.nodes)} nodes and {len(g.edges)} edges")
except FileNotFoundError as e:
    print(f"File not found: {e}")
    sys.exit(1)

# Initialize QuickUMLS matcher
try:
    matcher = QuickUMLS(
        UMLS_DIR,
        overlapping_criteria="score",
        similarity_name="jaccard",
        threshold=0.7,
        window=5
    )
except Exception as e:
    print(f"Error initializing QuickUMLS: {e}")
    sys.exit(1)

# Load symptom-disease dataset
try:
    df = pd.read_csv("/mnt/c/Users/Admin/Downloads/archive/Symptom2Disease.csv")
    print(f"Loaded dataset with {len(df)} rows")
    
    # Drop Unnamed column if exists
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)
        
except FileNotFoundError:
    print("Symptom2Disease.csv not found.")
    sys.exit(1)

# Medical semantic types for filtering
DISEASE_SEMANTIC_TYPES = {"T047", "T048", "T049", "T190", "T191", "T033"}
SYMPTOM_SEMANTIC_TYPES = {"T047", "T048", "T049", "T190", "T191", "T033"}
BODY_PART_SEMANTIC_TYPES = {"T023", "T029", "T030", "T031", "T022"}  # Body parts semantic types

# Create a mapping from terms to CUIs from the cui_aui_mappings
term_to_cuis = {}
for cui, aui_list in cui_aui_mappings.items():
    for aui_info in aui_list:
        if isinstance(aui_info, (list, tuple)) and len(aui_info) > 1:
            term = aui_info[1]  # Assuming the term is at index 1
            if term not in term_to_cuis:
                term_to_cuis[term] = set()
            term_to_cuis[term].add(cui)

# First, let's analyze the dataset to understand common words
print("Analyzing dataset word frequencies...")
corpus = []
for x in df['text'].str.split():
    corpus.extend(x)
counter = Counter(corpus)
most = counter.most_common()
print("Top 25 most frequently occurring words:")
print(most[0:25])

# Plot the most common words
first_n = 25
x, y = [], []
for word, count in most[:first_n]:
    x.append(word)
    y.append(count)
plt.figure(figsize=(12, 8))
sns.barplot(x=y, y=x)
plt.title(f"Top {first_n} most frequently occurring words")
plt.tight_layout()
plt.savefig("word_frequency.png")
plt.show()

# Enhanced text cleaning
def clean_text_for_analysis(text):
    """Clean text for analysis while preserving medical context"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove URLs, emails, HTML
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    
    # Remove numbers but keep medical context
    text = re.sub(r'\b\d+\b', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def clean_text_for_matching(text):
    """Clean text specifically for keyword matching - handle punctuation better"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove URLs, emails, HTML
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    
    # Remove numbers but keep medical context
    text = re.sub(r'\b\d+\b', '', text)
    
    # Replace punctuation with spaces to separate words
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Apply initial cleaning for analysis
df['cleaned_text'] = df['text'].apply(clean_text_for_analysis)

# Graph utils functions 
def retrieve_cuis_with_semtypes(text, g, matcher, semantic_types=None):
    """Retrieve CUIs with specific semantic types"""
    try:
        output = matcher.match(text, best_match=True)
        cui_output = []
        terms = []
        semtypes = []
        scores = []
        
        for match_list in output:
            for match in match_list:
                # Check if CUI is in graph and matches semantic type filter
                if (match['cui'] in g.nodes and 
                    (semantic_types is None or any(st in semantic_types for st in match['semtypes']))):
                    cui_output.append(match['cui'])
                    terms.append(match['term'])
                    semtypes.append(match['semtypes'])
                    scores.append(match['similarity'])
        
        # Keep only the best match for each unique term
        best_matches = {}
        for i, term in enumerate(terms):
            if term not in best_matches or scores[i] > best_matches[term]['score']:
                best_matches[term] = {
                    'cui': cui_output[i],
                    'score': scores[i],
                    'semtypes': semtypes[i]
                }
        
        return set([match['cui'] for match in best_matches.values()]), list(best_matches.keys()), [match['score'] for match in best_matches.values()]
    except Exception as e:
        print(f"Error in retrieve_cuis: {e}")
        return set(), [], []

def exact_mapping_lookup(s):
    """Look up CUIs for a term using exact matching"""
    return list(term_to_cuis.get(s.strip().lower(), []))

def fuzzy_mapping_lookup(s, top_k=3, score_cutoff=80):
    """Look up CUIs for a term using fuzzy matching"""
    query = s.strip().lower()
    all_terms = list(term_to_cuis.keys())
    matches = process.extract(query, all_terms, scorer=fuzz.QRatio, limit=top_k)
    
    results = []
    for match in matches:
        if match[1] >= score_cutoff:
            results.extend(term_to_cuis.get(match[0], []))
    
    return results

def exact_disease_match(disease_name, g, matcher):
    """Try to find exact matches for disease names"""
    # First try QuickUMLS
    disease_cuis, disease_terms, disease_scores = retrieve_cuis_with_semtypes(
        disease_name, g, matcher, DISEASE_SEMANTIC_TYPES
    )
    
    # If QuickUMLS doesn't find anything, try exact mapping
    if not disease_cuis:
        disease_cuis = exact_mapping_lookup(disease_name)
        disease_terms = [disease_name] * len(disease_cuis) if disease_cuis else []
    
    # If still nothing, try fuzzy mapping
    if not disease_cuis:
        disease_cuis = fuzzy_mapping_lookup(disease_name, top_k=3, score_cutoff=85)
        disease_terms = [disease_name] * len(disease_cuis) if disease_cuis else []
    
    return disease_cuis, disease_terms

# Comprehensive medical keywords including multi-word phrases
MEDICAL_KEYWORDS = {
     'skin rash',' itchy',' scaly patches','joint pain' ,'small scales',' dents','inflammatory','rashes','arms','palms',' cracks','painful','bleed','itchy', 'inflammation',' peeling of skin','skin rashes','inflamed',' itchy', 'burning', 'fatigue','malaise','feel tired','lack of energy','rash','skin peeling','itching','dents','infections',
     'pain',' flaky patches',' bleeds','dusting','sensitive','peeling','scaly spots','scalp','stinging','burning feeling', 'aching','throbbing','silvery film','inflammatory skin',' irritating','painful',' irritated',' irritating','burning','irritated','infections','bleeds','silvery film','fissures','peel','joints pain',' skin flaking','itching','skin peeling','painful','burning sensation','thick skin',' hurt','bleed','fractures','scales','silvery coating','dented','silver-like powder',
     'tiny cracks','bleeds','cramp','tired','fatigued',' cramping','bruise marks','bruising','obese','overweight','swollen','visible','cramps','swollen blood vessels','bruise marks','obesity','fatigued','swelling','bruise','hurt','swell','noticeable','discomforts','dry','flaky',' irritation','discomfort','visible','swelling','swollen','protrude','discomfort','swollen','protruding','painful','spreading','severe','fatigued','nauseated','vomit'
     'irritation','visible veins','calf','ache','overweight','constipation','belly pain','chills',' fever','diarrhea','abdominal cramps','bloating','abdominal pain','vomiting','constipation','headache','nausea','belly pain','depressed','belly aches','nauseous','vomiting','vomit','weak','bloating','stomach ache','fatigued','watery stools','chills','nausea','itching','rashes',
     'red spots','itches','itching','no energy','fatigued','lethargic','swollen lymph nodes','swell','weak','feel exhausted','itchy','Sores',' rash','burning sensation','redness','flu','painful','skin disease','yellow rust-colored fluid','red lesions','lesions','skin redness','shivering','back pains','itch','swelling','coldness','head aches',
     'red', 'irritating', 'discomfort', 'joint', 'peeling', 'stinging', 'aching', 'throbbing','dizziness','sweating','weakness','muscles pain','body pain','rashes','coldness','red patches',' joint ache','stomach pains','dizziness','fatigued','nauseous','dischromic patches','nodular eruptions','rashy','bumps','lumps',' coughing','cold','exhausted','coughing','tired','cough',
     'painful','congested','swollen','throat mucus','chest hurts','breathing problems','painful','inflamed','clogging','chest hurts','sore','shivery','clogged','facial pressure','aching','cough','congested','muscles hurt','mucus','freezing','mucous','achy','weariness','weary','runny nose','muscular discomfort','tired','watery eyes','throat mucous','puffy eyes','heart race','mucus','chest aches','trouble breathing','problems breathing','shaking','mucous','sweating','perspiration','perspiring','shortness of breath','weariness',
     'difficulty breathing','lethargy','respiratory issues','perspiring','bowel motions','anus pain','constipation','bloody','constipated',' hurts','blood','buttock','soreness','bloody stools','butt soreness','itching',' butt soreness','bleeding','bleeds','aches','bowel movements','bleeding','bowel motions','bloody'
}

# Body parts for extraction
BODY_PARTS = {
    'arms', 'legs', 'torso', 'skin', 'fingers', 'wrists', 'knees', 'joint', 'arms', 'palms', 
    'mouth', 'nose', 'eyes', 'body', 'legs', 'back', 'genitals', 'chest', 'abdomen', 'nails', 
    'knees', 'elbows', 'scalp', 'body', 'genital skin', 'soles', 'joints', 'belly', 'face', 
    'fingers', 'prominent veins', 'blood vessels', 'cramping', 'feet', 'stomach', 'belly', 
    'abdominal', 'lymph nodes', 'lips', 'cheeks', 'eyes', 'calves', 'veins', 'head', 'neck',
    'shoulders', 'hands', 'toes', 'ankles', 'hips', 'thighs', 'buttocks', 'groin', 'ears',
    'throat', 'tongue', 'teeth', 'gums', 'jaw', 'forehead', 'eyebrows', 'eyelids', 'lungs',
    'heart', 'liver', 'kidneys', 'bladder', 'intestines', 'stomach', 'colon', 'rectum','muscles','back','armpits','pimples','epidermis','throat','facial','heart','stool','butt'
    'sinuses','chest','anus'

}

def extract_medical_concepts_comprehensive(text, g, matcher, concept_type="symptom"):
    """
    Comprehensive medical concept extraction that properly handles multi-word phrases
    """
    cuis = set()
    terms = []
    
    # Clean the text specifically for matching (handle punctuation better)
    cleaned_text = clean_text_for_matching(text)
    
    print(f"  Processing text: {cleaned_text[:100]}...")
    
    # Choose the appropriate keyword set and semantic types based on concept type
    if concept_type == "symptom":
        keywords = MEDICAL_KEYWORDS
        semantic_types = SYMPTOM_SEMANTIC_TYPES
    elif concept_type == "body_part":
        keywords = BODY_PARTS
        semantic_types = BODY_PART_SEMANTIC_TYPES
    else:
        keywords = MEDICAL_KEYWORDS
        semantic_types = SYMPTOM_SEMANTIC_TYPES
    
    # Separate single words and multi-word phrases
    single_words = [kw.strip() for kw in keywords if ' ' not in kw]
    multi_word_phrases = [kw.strip() for kw in keywords if ' ' in kw]
    
    # Sort multi-word phrases by length (longest first) to catch more specific phrases first
    multi_word_phrases.sort(key=len, reverse=True)
    
    # Step 1: Check for multi-word phrases first (most specific)
    print(f"  Step 1: Checking {len(multi_word_phrases)} multi-word phrases...")
    found_multi_word = set()
    
    for phrase in multi_word_phrases:
        # Use word boundaries to ensure exact phrase matching
        pattern = r'\b' + re.escape(phrase) + r'\b'
        if re.search(pattern, cleaned_text):
            if phrase not in found_multi_word:
                found_multi_word.add(phrase)
                print(f"    Found multi-word phrase: '{phrase}'")
                
                # Try to map this phrase to CUIs
                concept_cuis, concept_terms, scores = retrieve_cuis_with_semtypes(
                    phrase, g, matcher, semantic_types
                )
                
                if concept_cuis:
                    cuis.update(concept_cuis)
                    terms.extend(concept_terms)
                    print(f"      ✓ Mapped via QuickUMLS: {concept_terms}")
                else:
                    # Try exact mapping
                    exact_cuis = exact_mapping_lookup(phrase)
                    if exact_cuis:
                        cuis.update(exact_cuis)
                        terms.append(phrase)
                        print(f"      ✓ Mapped via exact mapping")
                    else:
                        # Try fuzzy mapping
                        fuzzy_cuis = fuzzy_mapping_lookup(phrase, top_k=2, score_cutoff=75)
                        if fuzzy_cuis:
                            cuis.update(fuzzy_cuis)
                            terms.append(phrase)
                            print(f"      ✓ Mapped via fuzzy mapping")
    
    # Step 2: Check for single words (less specific) - REMOVED LENGTH LIMIT
    print(f"  Step 2: Checking {len(single_words)} single words...")
    words_in_text = cleaned_text.split()
    found_single_words = set()
    
    for word in words_in_text:
        word_clean = word.strip()
        if word_clean in single_words:  # REMOVED: and len(word) > 3
            if word_clean not in found_single_words and word_clean not in ' '.join(found_multi_word):
                found_single_words.add(word_clean)
                print(f"    Found single word: '{word_clean}'")
                
                # Try to map this word to CUIs
                concept_cuis, concept_terms, scores = retrieve_cuis_with_semtypes(
                    word_clean, g, matcher, semantic_types
                )
                
                if concept_cuis:
                    cuis.update(concept_cuis)
                    terms.extend(concept_terms)
                    print(f"      ✓ Mapped via QuickUMLS: {concept_terms}")
                else:
                    # Try exact mapping
                    exact_cuis = exact_mapping_lookup(word_clean)
                    if exact_cuis:
                        cuis.update(exact_cuis)
                        terms.append(word_clean)
                        print(f"      ✓ Mapped via exact mapping")
                    else:
                        # Try fuzzy mapping
                        fuzzy_cuis = fuzzy_mapping_lookup(word_clean, top_k=2, score_cutoff=75)
                        if fuzzy_cuis:
                            cuis.update(fuzzy_cuis)
                            terms.append(word_clean)
                            print(f"      ✓ Mapped via fuzzy mapping")
    
    # Step 3: Fallback - if no CUIs found, try n-gram approach
    if not cuis:
        print(f"  Step 3: Fallback - trying n-gram approach...")
        
        # Try 2-word combinations
        for i in range(len(words_in_text) - 1):
            bigram = f"{words_in_text[i]} {words_in_text[i+1]}"
            if any(word in single_words for word in [words_in_text[i], words_in_text[i+1]]):
                concept_cuis, concept_terms, scores = retrieve_cuis_with_semtypes(
                    bigram, g, matcher, semantic_types
                )
                if concept_cuis and bigram not in terms:
                    cuis.update(concept_cuis)
                    terms.extend(concept_terms)
                    print(f"    Found via 2-word '{bigram}': {concept_terms}")
        
        # Try 3-word combinations
        for i in range(len(words_in_text) - 2):
            trigram = f"{words_in_text[i]} {words_in_text[i+1]} {words_in_text[i+2]}"
            if any(word in single_words for word in [words_in_text[i], words_in_text[i+1], words_in_text[i+2]]):
                concept_cuis, concept_terms, scores = retrieve_cuis_with_semtypes(
                    trigram, g, matcher, semantic_types
                )
                if concept_cuis and trigram not in terms:
                    cuis.update(concept_cuis)
                    terms.extend(concept_terms)
                    print(f"    Found via 3-word '{trigram}': {concept_terms}")
    
    # Remove duplicates while preserving order
    seen_terms = set()
    unique_terms = []
    for term in terms:
        if term not in seen_terms:
            seen_terms.add(term)
            unique_terms.append(term)
    
    return list(cuis), unique_terms

if __name__ == "__main__":
    # Create output directory
    os.makedirs("Medical_Concepts_Extraction", exist_ok=True)
    
    all_medical_data = {}
    disease_cui_cache = {}
    
    # Pre-cache all disease CUIs
    print("Pre-caching disease CUIs...")
    unique_diseases = df['label'].unique()
    for disease in tqdm(unique_diseases):
        disease_cuis, disease_terms = exact_disease_match(disease, g, matcher)
        disease_cui_cache[disease] = (disease_cuis, disease_terms)
        if not disease_cuis:
            print(f"Warning: No CUIs found for disease: {disease}")
    
    # Process each row in the dataset
    print("Processing medical text for concept extraction...")
    successful_extractions = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        symptom_text = row['text']
        disease_label = row['label']
        
        # Get CUIs for disease from cache
        disease_cuis, disease_terms = disease_cui_cache.get(disease_label, ([], []))
        
        if not disease_cuis:
            continue
            
        # Get CUIs for symptom text
        print(f"\nProcessing row {idx}: {disease_label}")
        symptom_cuis, symptom_terms = extract_medical_concepts_comprehensive(
            symptom_text, g, matcher, concept_type="symptom"
        )
        
        # Get CUIs for body parts
        body_part_cuis, body_part_terms = extract_medical_concepts_comprehensive(
            symptom_text, g, matcher, concept_type="body_part"
        )
        
        print(f"  Symptoms found: {symptom_terms}")
        print(f"  Symptom CUIs: {symptom_cuis}")
        print(f"  Body parts found: {body_part_terms}")
        print(f"  Body part CUIs: {body_part_cuis}")
            
        # Only save if we found at least one medical concept
        if symptom_cuis or body_part_cuis:
            all_medical_data[idx] = {
                'symptom_text': symptom_text,
                'disease_label': disease_label,
                'symptom_cuis': symptom_cuis,
                'disease_cuis': disease_cuis,
                'symptom_terms': symptom_terms,
                'disease_terms': disease_terms,
                'body_part_cuis': body_part_cuis,
                'body_part_terms': body_part_terms
            }
            successful_extractions += 1
            print(f"  ✓ Successfully extracted medical concepts")
    
    print(f"\nSuccessfully extracted concepts for {successful_extractions} out of {len(df)} pairs")
    
    if not all_medical_data:
        print("No medical concepts found. Debugging sample...")
        sample_row = df.iloc[0]
        print(f"Sample disease: {sample_row['label']}")
        print(f"Sample symptom text: {sample_row['text']}")
        
        # Debug extraction
        symptom_cuis, symptom_terms = extract_medical_concepts_comprehensive(
            sample_row['text'], g, matcher, concept_type="symptom"
        )
        print(f"Extracted symptoms: {symptom_terms}")
        print(f"Symptom CUIs: {symptom_cuis}")
        
        body_part_cuis, body_part_terms = extract_medical_concepts_comprehensive(
            sample_row['text'], g, matcher, concept_type="body_part"
        )
        print(f"Extracted body parts: {body_part_terms}")
        print(f"Body part CUIs: {body_part_cuis}")
    
    # Split data into train and test
    indices = list(all_medical_data.keys())
    random.shuffle(indices)
    split_idx = int(0.8 * len(indices))
    
    train_data = {idx: all_medical_data[idx] for idx in indices[:split_idx]}
    test_data = {idx: all_medical_data[idx] for idx in indices[split_idx:]}
    
    # Save results
    with open(os.path.join("Medical_Concepts_Extraction", "train_medical_concepts.json"), "w") as f:
        json.dump(train_data, f, indent=2)
        
    with open(os.path.join("Medical_Concepts_Extraction", "test_medical_concepts.json"), "w") as f:
        json.dump(test_data, f, indent=2)
    
    print(f"Saved {len(train_data)} training examples and {len(test_data)} test examples")
    
    # Print sample of successful extractions
    print("\nSample successful extractions:")
    sample_keys = list(all_medical_data.keys())[:3]
    for key in sample_keys:
        data = all_medical_data[key]
        print(f"\nDisease: {data['disease_label']}")
        print(f"Original text: {data['symptom_text'][:100]}...")
        print(f"Symptoms extracted: {data['symptom_terms']}")
        print(f"Symptom CUIs: {data['symptom_cuis']}")
        print(f"Body parts extracted: {data['body_part_terms']}")
        print(f"Body part CUIs: {data['body_part_cuis']}")
    
    # Create summary statistics
    print("\n=== EXTRACTION SUMMARY ===")
    total_symptoms = sum(len(data['symptom_terms']) for data in all_medical_data.values())
    total_body_parts = sum(len(data['body_part_terms']) for data in all_medical_data.values())
    total_diseases = len(all_medical_data)
    
    print(f"Total disease cases processed: {total_diseases}")
    print(f"Total symptoms extracted: {total_symptoms}")
    print(f"Total body parts extracted: {total_body_parts}")
    print(f"Average symptoms per case: {total_symptoms/total_diseases:.2f}")
    print(f"Average body parts per case: {total_body_parts/total_diseases:.2f}")