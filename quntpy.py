import json
import random
import math
import numpy as np
from tqdm import tqdm
import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import sys
import re
from collections import Counter

# --- 1. Configuration & Setup ---

# Set environment variables to use E drive for cache
os.environ['TRANSFORMERS_CACHE'] = 'E:/huggingface_cache'
os.environ['HF_HOME'] = 'E:/huggingface_cache'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if not torch.cuda.is_available():
    print("Warning: CUDA not available. Running on CPU will be extremely slow.")
else:
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# File Paths
TRAIN_SYMPTOMS_FILE = "E:/DLprob/Disease_Paths/train_paths.json"
TEST_SYMPTOMS_FILE = "E:/DLprob/Disease_Paths/test_paths.json"
TRAIN_KG_FILE = "E:/MIMIC_Models/k2_N8_H3_CLV4_CosinewBERT_stack26-09-25-00/train_output_converted.json"
TEST_KG_FILE = "E:/MIMIC_Models/k2_N8_H3_CLV4_CosinewBERT_stack26-09-25-00/test_output_converted.json"

# MHLP Parameters
MCMC_STEPS = 10
BURN_IN = 2
THINNING = 2
NUM_PROMPTS_PER_INITIAL = 5
MINI_BATCH_SIZE = 8
BETA = 10
MAX_RETRIES = 3

# Disease list for validation
DISEASES = [
    "Psoriasis", "Varicose Veins", "Typhoid", "Chicken pox", "Impetigo", "Dengue", 
    "Fungal infection", "Common Cold", "Pneumonia", "Dimorphic Hemorrhoids", "Arthritis", 
    "Acne", "Bronchial Asthma", "Hypertension", "Migraine", "Cervical spondylosis", 
    "Jaundice", "Malaria", "urinary tract infection", "allergy", "gastroesophageal reflux disease", 
    "drug reaction", "peptic ulcer disease", "diabetes"
]

# --- 2. Data Loading ---

def load_data(symptoms_file, kg_file):
    """Loads and merges symptom data with knowledge graph paths by matching IDs."""
    print(f"Loading symptoms from: {symptoms_file}")
    with open(symptoms_file, 'r') as f:
        symptoms_data = json.load(f)

    print(f"Loading KG paths from: {kg_file}")
    with open(kg_file, 'r') as f:
        kg_data = json.load(f)

    combined_data = []
    missing_paths = 0
    
    for patient_id, sym_record in symptoms_data.items():
        if patient_id in kg_data:
            kg_record = kg_data[patient_id]
            
            # Extract paths from KG data
            path_str = ""
            
            if "paths" in kg_record and isinstance(kg_record["paths"], dict):
                paths_dict = kg_record["paths"]
                path_str = "Available knowledge paths:\n"
                for name, path in paths_dict.items():
                    path_str += f"- {name}: {path}\n"
            
            elif "paths" in kg_record and isinstance(kg_record["paths"], list):
                paths_list = kg_record["paths"]
                path_str = "Available knowledge paths:\n"
                for i, path in enumerate(paths_list):
                    if isinstance(path, list):
                        path_str += f"- Path {i+1}: {' -> '.join(path)}\n"
                    else:
                        path_str += f"- Path {i+1}: {path}\n"
            
            else:
                path_str = "Available medical knowledge:\n"
                path_found = False
                
                for key, value in kg_record.items():
                    if key != "labels" and key != "disease_label":
                        if isinstance(value, (list, dict)) or (isinstance(value, str) and len(value) > 10):
                            path_str += f"- {key}: {str(value)[:200]}...\n"
                            path_found = True
                
                if not path_found:
                    path_str = "No specific knowledge paths available for this case."
                    missing_paths += 1
            
            # Extract disease label
            disease_label = sym_record.get("disease_label", "")
            if not disease_label and "labels" in kg_record:
                labels = kg_record["labels"]
                if labels and len(labels) > 0:
                    disease_label = labels[0] if isinstance(labels, list) else str(labels)
            
            combined_data.append({
                "id": patient_id,
                "symptom_text": sym_record["symptom_text"],
                "disease_label": disease_label,
                "kg_paths": path_str
            })
        else:
            missing_paths += 1
    
    print(f"Loaded and merged {len(combined_data)} records. Missing paths: {missing_paths}")
    return combined_data

# --- 3. Improved LLM Interface with Corrected TextGrad ---

class LLMInterface:
    """A wrapper for the BioMistral model to handle generation and scoring."""
    def __init__(self, model_name="BioMistral/BioMistral-7B"):
        print(f"Loading model: {model_name}...")
        
        # Create cache directory if it doesn't exist
        cache_dir = os.environ.get('TRANSFORMERS_CACHE', 'E:/huggingface_cache')
        os.makedirs(cache_dir, exist_ok=True)
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        
        if torch.cuda.is_available():
            print("CUDA detected. Loading model with optimized quantization.")
            
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"Available GPU memory: {gpu_memory:.2f} GB")
            
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=False,
            )
            
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    cache_dir=cache_dir
                )
            except Exception as e:
                print(f"Error loading with auto device map: {e}")
                print("Trying with specific device mapping...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map={"": 0},
                    torch_dtype=torch.float16,
                    cache_dir=cache_dir
                )
        else:
            print("Loading model on CPU without quantization.")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                cache_dir=cache_dir
            ).to(DEVICE)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Print quantization information and parameter count
        self._print_quantization_info()
            
        print("Model loaded successfully.")

    def _print_quantization_info(self):
        """Prints detailed information about the model quantization and parameters."""
        print("\n" + "="*60)
        print("QUANTIZATION AND MODEL PARAMETER INFORMATION")
        print("="*60)
        
        # Total parameters calculation
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Total parameters: {total_params:,}")
        
        # Check if model is quantized
        if hasattr(self.model, 'is_quantized') and self.model.is_quantized:
            print("Model status: Quantized")
            
            # Get quantization configuration
            if hasattr(self.model, 'quantization_config'):
                quant_config = self.model.quantization_config
                print(f"Quantization method: {getattr(quant_config, 'quant_method', 'Unknown')}")
                print(f"Bits: {getattr(quant_config, 'bnb_4bit_quant_type', '4-bit')}")
                print(f"Compute dtype: {getattr(quant_config, 'bnb_4bit_compute_dtype', torch.float16)}")
                print(f"Double quant: {getattr(quant_config, 'bnb_4bit_use_double_quant', False)}")
            
            # Calculate memory usage
            if torch.cuda.is_available():
                # For 4-bit quantization, approximate memory usage
                memory_bytes = total_params * 0.5  # 4 bits = 0.5 bytes per parameter
                memory_gb = memory_bytes / (1024 ** 3)
                print(f"Estimated GPU memory usage: {memory_gb:.2f} GB")
                
                # Compare with full precision
                fp16_memory_gb = (total_params * 2) / (1024 ** 3)  # 2 bytes per parameter for fp16
                fp32_memory_gb = (total_params * 4) / (1024 ** 3)  # 4 bytes per parameter for fp32
                print(f"Memory savings compared to FP16: {fp16_memory_gb/memory_gb:.1f}x")
                print(f"Memory savings compared to FP32: {fp32_memory_gb/memory_gb:.1f}x")
        else:
            print("Model status: Not quantized (Full precision)")
            
            if torch.cuda.is_available():
                # Calculate memory usage for full precision
                if self.model.dtype == torch.float16:
                    memory_gb = (total_params * 2) / (1024 ** 3)  # 2 bytes per parameter
                else:  # assume float32
                    memory_gb = (total_params * 4) / (1024 ** 3)  # 4 bytes per parameter
                print(f"Estimated GPU memory usage: {memory_gb:.2f} GB")
        
        # Print parameter breakdown by layer type (approximate)
        print("\nParameter breakdown by layer type (approximate):")
        emb_params = 0
        attention_params = 0
        mlp_params = 0
        other_params = 0
        
        for name, param in self.model.named_parameters():
            param_count = param.numel()
            if 'embed' in name:
                emb_params += param_count
            elif 'attention' in name or 'attn' in name:
                attention_params += param_count
            elif 'mlp' in name or 'feed_forward' in name or 'fc' in name:
                mlp_params += param_count
            else:
                other_params += param_count
        
        print(f"  Embedding layers: {emb_params:,} ({emb_params/total_params*100:.1f}%)")
        print(f"  Attention layers: {attention_params:,} ({attention_params/total_params*100:.1f}%)")
        print(f"  MLP layers: {mlp_params:,} ({mlp_params/total_params*100:.1f}%)")
        print(f"  Other layers: {other_params:,} ({other_params/total_params*100:.1f}%)")
        
        print("="*60 + "\n")

    def _prepare_full_prompt(self, system_prompt, symptom_text, kg_paths):
        """Constructs the final prompt for the model with disease constraints."""
        formatted_paths = kg_paths if kg_paths else "No additional knowledge paths available."
        
        # Create disease list string
        disease_list_str = ", ".join(DISEASES)
        
        return f"""<s>[INST] {system_prompt}

Available Disease Categories (choose ONLY from these):
{disease_list_str}

Patient Symptoms:
"{symptom_text}"

Knowledge Graph Information:
{formatted_paths}

Based on the patient symptoms and available medical knowledge, provide the most likely diagnosis from the available disease categories above.
Diagnosis: [/INST]"""

    def generate(self, system_prompt, symptom_text, kg_paths, max_tokens=50):
        """Generates a diagnosis from the model."""
        full_prompt = self._prepare_full_prompt(system_prompt, symptom_text, kg_paths)
        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                temperature=0.7,
                do_sample=True,
                num_return_sequences=1
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "[/INST]" in response:
            generated_part = response.split("[/INST]")[-1].strip()
        else:
            generated_part = response
            
        diagnosis = generated_part.split('\n')[0].strip()
        return diagnosis

    def generate_textual_gradient(self, current_prompt):
        """Generates TextGrad-style textual gradient feedback using ONLY general context."""
        # Create disease list string for feedback
        disease_list_str = ", ".join(DISEASES)
        
        gradient_prompt = f"""<s>[INST] You are an AI optimization expert. Analyze the prompt performance and provide a TEXTUAL GRADIENT - specific, actionable feedback to improve the prompt for medical diagnosis tasks.

CRITICAL CONSTRAINTS:
- DO NOT include any specific patient symptoms, case details, or demographic information
- DO NOT reference specific medical cases or individual patient scenarios
- Focus ONLY on general prompt structure and medical reasoning guidance
- Keep feedback abstract and applicable to ALL medical diagnosis cases

CONTEXT:
- Current Prompt: "{current_prompt}"
- Available Disease Categories: {disease_list_str}

ANALYSIS GUIDELINES:
1. Evaluate if the prompt effectively guides the model to use patient symptoms and medical knowledge
2. Assess if the prompt clearly restricts choices to the available disease categories
3. Check if the prompt encourages thorough analysis of symptoms and knowledge paths
4. Consider if the prompt structure leads to well-reasoned medical diagnoses
5. Ensure the prompt is general and applicable to ALL patients, not specific cases

TEXTUAL GRADIENT GUIDELINES:
1. Be SPECIFIC and ACTIONABLE about prompt improvements
2. Focus on what should be ADDED, REMOVED, or MODIFIED in the prompt
3. Suggest concrete wording improvements for better medical diagnosis
4. Address how to improve use of medical knowledge and symptom analysis
5. Consider clarity, specificity, and effectiveness for general medical diagnosis
6. Provide GENERAL improvements, not case-specific fixes
7. NEVER include specific symptom examples or patient details
8. Focus on abstract medical reasoning principles

Provide ONLY the textual gradient (no explanations, no markdown, no prefixes):

Textual Gradient: [/INST]"""
        
        inputs = self.tokenizer(gradient_prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        gradient = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Textual Gradient:" in gradient:
            gradient = gradient.split("Textual Gradient:")[-1].strip()
        if "[/INST]" in gradient:
            gradient = gradient.split("[/INST]")[-1].strip()
        
        # Clean up the gradient
        gradient = re.sub(r'^"|"$', '', gradient)
        gradient = gradient.strip()
        
        return gradient

    def apply_textual_gradient(self, current_prompt, textual_gradient, force_change=True):
        """Applies textual gradient to refine the prompt."""
        if force_change:
            refine_prompt = f"""<s>[INST] You are a prompt optimization expert. Given the current prompt and textual gradient, create a SIGNIFICANTLY IMPROVED version.

CRITICAL CONSTRAINTS:
- The improved prompt MUST be GENERAL and applicable to ALL medical cases
- DO NOT include any specific patient symptoms, case details, or examples
- DO NOT add demographic information (age, gender, etc.)
- The prompt should work for ANY patient with ANY symptoms
- Focus on abstract medical reasoning principles

CURRENT PROMPT:
"{current_prompt}"

TEXTUAL GRADIENT (improvement instructions):
"{textual_gradient}"

INSTRUCTIONS:
- Make SUBSTANTIAL changes based on the gradient
- Improve clarity, specificity, and effectiveness for medical diagnosis
- Ensure the prompt helps generate accurate diagnoses across various cases
- Maintain professional medical tone
- Focus on general improvements, not specific cases
- The prompt must remain GENERAL and not reference specific symptoms

IMPROVED PROMPT (output ONLY the new prompt, no explanations): [/INST]"""
        else:
            refine_prompt = f"""<s>[INST] You are a prompt optimization expert. Given the current prompt and textual gradient, create an improved version.

CRITICAL CONSTRAINTS:
- The improved prompt MUST be GENERAL and applicable to ALL medical cases
- DO NOT include any specific patient symptoms, case details, or examples

CURRENT PROMPT:
"{current_prompt}"

TEXTUAL GRADIENT (improvement instructions):
"{textual_gradient}"

IMPROVED PROMPT (output ONLY the new prompt, no explanations): [/INST]"""
        
        inputs = self.tokenizer(refine_prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no.grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        refined = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "IMPROVED PROMPT:" in refined:
            refined = refined.split("IMPROVED PROMPT:")[-1].strip()
        if "[/INST]" in refined:
            refined = refined.split("[/INST]")[-1].strip()
        
        # Clean up the refined prompt
        refined = re.sub(r'^"|"$', '', refined)
        refined = refined.strip()
        
        return refined

    def evaluate_semantic_similarity(self, prediction, true_label):
        """Evaluates semantic similarity between prediction and true label."""
        pred_lower = prediction.lower().strip()
        true_lower = true_label.lower().strip()
        
        # Exact match
        if pred_lower == true_lower:
            return 1.0
        
        # Contains the true label
        if true_lower in pred_lower:
            return 0.9
        
        # Word overlap similarity
        pred_words = set(re.findall(r'\w+', pred_lower))
        true_words = set(re.findall(r'\w+', true_lower))
        
        if not pred_words or not true_words:
            return 0.0
        
        intersection = pred_words.intersection(true_words)
        union = pred_words.union(true_words)
        
        jaccard_similarity = len(intersection) / len(union)
        
        # Boost similarity if key medical terms match
        medical_terms = ['infection', 'disease', 'syndrome', 'disorder', 'cancer', 'itis']
        medical_matches = sum(1 for term in medical_terms if term in pred_lower and term in true_lower)
        
        boosted_similarity = min(1.0, jaccard_similarity + (medical_matches * 0.1))
        
        return boosted_similarity

    def evaluate_prior(self, prompt, prior_constraints):
        """Evaluates how well a prompt adheres to prior constraints."""
        prior_prompt = f"""<s>[INST] Evaluate how well this medical diagnosis prompt follows these constraints:

Constraints: {prior_constraints}

Prompt: "{prompt}"

Score from 1-10 where 10 means perfect adherence. Output only the number: [/INST]"""
        
        inputs = self.tokenizer(prior_prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        score_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        score_text = score_text.split("number:")[-1].strip()
        
        try:
            numbers = re.findall(r'\d+', score_text)
            score = int(numbers[0]) if numbers else 5
            return max(1, min(10, score))
        except:
            return 5

    def is_significantly_different(self, prompt1, prompt2, similarity_threshold=0.7):
        """Checks if two prompts are significantly different using simple text similarity."""
        words1 = set(prompt1.lower().split())
        words2 = set(prompt2.lower().split())
        
        if not words1 or not words2:
            return True
            
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        jaccard_similarity = len(intersection) / len(union) if union else 0
        
        return jaccard_similarity < similarity_threshold

# --- 4. MHLP Sampler with Corrected Logic ---

class MHLPSampler:
    def __init__(self, llm, train_data, prior_text):
        self.llm = llm
        self.train_data = train_data
        self.prior_text = prior_text
        self.num_training_samples = len(train_data)

    def log_prior(self, prompt):
        """Estimates log prior probability using LLM evaluation."""
        score = self.llm.evaluate_prior(prompt, self.prior_text)
        log_prob = math.log(score / 10.0)
        return log_prob

    def log_likelihood(self, prompt, data_batch):
        """Estimates the log likelihood p(D|θ) using semantic correctness."""
        total_log_prob = 0.0
        valid_samples = 0
        
        for sample in data_batch:
            # Generate prediction with current prompt
            prediction = self.llm.generate(
                prompt,
                sample["symptom_text"],
                sample["kg_paths"]
            )
            
            # Use semantic similarity instead of exact token probability
            similarity_score = self.llm.evaluate_semantic_similarity(
                prediction, 
                sample["disease_label"]
            )
            
            if similarity_score > 0:  # Valid prediction
                # Convert to log probability (avoid log(0))
                log_prob = math.log(max(similarity_score, 1e-10))
                total_log_prob += log_prob
                valid_samples += 1
        
        if valid_samples == 0:
            return -100.0
        
        avg_log_prob = total_log_prob / valid_samples
        scaled_log_prob = avg_log_prob / BETA
        
        extrapolation_factor = self.num_training_samples / len(data_batch)
        return scaled_log_prob * extrapolation_factor

    def log_g(self, prompt, data_batch):
        """Computes the unnormalized posterior: log(g(θ)) = log(p(D|θ)) + log(p(θ))."""
        ll = self.log_likelihood(prompt, data_batch)
        lp = self.log_prior(prompt)
        
        print(f"  Likelihood: {ll:.2f}, Prior: {lp:.2f}, Total: {ll + lp:.2f}")
        return ll + lp

    def propose(self, current_prompt, force_different=True):
        """Generates a new prompt using TextGrad-style feedback and refinement."""
        print(f"  Current prompt: {current_prompt[:80]}...")
        
        for attempt in range(MAX_RETRIES):
            # Generate TextGrad-style textual gradient using ONLY general context
            textual_gradient = self.llm.generate_textual_gradient(current_prompt)
            print(f"  Textual Gradient: {textual_gradient[:80]}...")
            
            # Apply textual gradient to refine prompt
            force_change = force_different and attempt > 0
            new_prompt = self.llm.apply_textual_gradient(current_prompt, textual_gradient, force_change)
            print(f"  New prompt: {new_prompt[:80]}...")
            
            # Check if the new prompt is significantly different
            if not force_different or self.llm.is_significantly_different(current_prompt, new_prompt):
                return new_prompt
            else:
                print(f"  Prompt too similar, retrying... (attempt {attempt + 1}/{MAX_RETRIES})")
        
        print("  Could not generate significantly different prompt after retries.")
        return current_prompt

    def run_chain_for_initial_prompt(self, initial_prompt):
        """Runs MCMC chain for a single initial prompt to generate multiple refined prompts."""
        current_prompt = initial_prompt
        print(f"\nStarting chain for initial prompt: {initial_prompt[:80]}...")
        
        chain = []
        accepted_count = 0
        unique_prompts = set()

        for i in range(MCMC_STEPS):
            print(f"\n--- Step {i+1}/{MCMC_STEPS} ---")
            
            # Propose a new prompt using TextGrad
            proposed_prompt = self.propose(current_prompt, force_different=True)
            
            # Skip evaluation if proposal is the same as current (after retries)
            if proposed_prompt == current_prompt:
                print("  Proposal identical to current prompt, skipping evaluation")
                chain.append(current_prompt)
                unique_prompts.add(current_prompt)
                continue
            
            # Calculate posterior for both prompts
            data_batch = random.sample(self.train_data, min(MINI_BATCH_SIZE, len(self.train_data)))
            
            print("  Calculating posterior for current prompt...")
            log_g_current = self.log_g(current_prompt, data_batch)
            
            print("  Calculating posterior for proposed prompt...")
            log_g_proposed = self.log_g(proposed_prompt, data_batch)

            # Calculate acceptance probability
            log_acceptance_ratio = log_g_proposed - log_g_current
            acceptance_prob = min(1.0, math.exp(log_acceptance_ratio))
            
            print(f"  Acceptance probability: {acceptance_prob:.3f}")
            
            if random.random() < acceptance_prob:
                current_prompt = proposed_prompt
                accepted_count += 1
                print("  ✅ Proposal ACCEPTED")
            else:
                print("  ❌ Proposal REJECTED")
            
            chain.append(current_prompt)
            unique_prompts.add(current_prompt)

        acceptance_rate = accepted_count / MCMC_STEPS
        print(f"Chain finished. Acceptance rate: {acceptance_rate:.2f}")
        print(f"Unique prompts generated: {len(unique_prompts)}")
        
        # Apply burn-in and thinning to get samples
        post_burn_in = chain[BURN_IN:]
        thinned_samples = post_burn_in[::THINNING]
        
        # Ensure we have unique samples up to NUM_PROMPTS_PER_INITIAL
        final_samples = []
        seen_prompts = set()
        
        for sample in thinned_samples:
            if sample not in seen_prompts:
                final_samples.append(sample)
                seen_prompts.add(sample)
            if len(final_samples) >= NUM_PROMPTS_PER_INITIAL:
                break
        
        # If we don't have enough unique samples, add some from the unique set
        while len(final_samples) < NUM_PROMPTS_PER_INITIAL and unique_prompts:
            prompt = unique_prompts.pop()
            if prompt not in seen_prompts:
                final_samples.append(prompt)
                seen_prompts.add(prompt)
        
        print(f"Generated {len(final_samples)} unique prompt samples from this initial prompt")
        return final_samples

# --- 5. Prompt Selection ---

def select_best_prompts(prompts, llm, train_data, num_best=5):
    """Selects the best prompts based on their posterior scores."""
    print(f"\nEvaluating {len(prompts)} prompts to select best {num_best}...")
    
    prompt_scores = []
    
    for i, prompt in enumerate(prompts):
        print(f"Evaluating prompt {i+1}/{len(prompts)}...")
        
        # Use a larger batch for final evaluation
        eval_batch = random.sample(train_data, min(20, len(train_data)))
        
        # Calculate posterior score
        sampler = MHLPSampler(llm, train_data, "")
        score = sampler.log_g(prompt, eval_batch)
        
        prompt_scores.append((prompt, score))
        print(f"  Prompt score: {score:.2f}")
    
    # Sort by score (higher is better)
    prompt_scores.sort(key=lambda x: x[1], reverse=True)
    
    best_prompts = [prompt for prompt, score in prompt_scores[:num_best]]
    
    print(f"\nSelected best {num_best} prompts with scores:")
    for i, (prompt, score) in enumerate(prompt_scores[:num_best]):
        print(f"  {i+1}. Score: {score:.2f}")
        print(f"     Prompt: {prompt[:100]}...")
    
    return best_prompts

# --- 6. Disease Matching Utility ---

def extract_disease_from_text(text, disease_list):
    """Extracts disease name from model output using fuzzy matching."""
    text_lower = text.lower()
    
    # First, try exact match
    for disease in disease_list:
        if disease.lower() in text_lower:
            return disease
    
    # Try partial matches
    for disease in disease_list:
        disease_words = disease.lower().split()
        if all(word in text_lower for word in disease_words):
            return disease
    
    # Try matching individual words
    text_words = set(text_lower.split())
    for disease in disease_list:
        disease_words = set(disease.lower().split())
        if len(disease_words.intersection(text_words)) >= max(1, len(disease_words) // 2):
            return disease
    
    return None

# --- 7. Aggregation Methods (Textual Bayes Paper Implementation) ---

class AggregationMethods:
    """Implements aggregation methods from the Textual Bayes paper."""
    
    def __init__(self, llm):
        self.llm = llm
    
    def majority_vote(self, predictions):
        """Simple majority voting based on extracted disease names."""
        disease_counts = Counter()
        
        for pred in predictions:
            disease = extract_disease_from_text(pred, DISEASES)
            if disease:
                disease_counts[disease] += 1
        
        if not disease_counts:
            return "Unknown"
        
        return disease_counts.most_common(1)[0][0]
    
    def weighted_semantic_similarity(self, predictions):
        """Weighted aggregation based on semantic similarity between predictions."""
        if not predictions:
            return "Unknown"
        
        # For each prediction, calculate average semantic similarity to other predictions
        similarity_scores = []
        for i, pred1 in enumerate(predictions):
            total_similarity = 0.0
            count = 0
            
            for j, pred2 in enumerate(predictions):
                if i != j:
                    similarity = self.llm.evaluate_semantic_similarity(pred1, pred2)
                    total_similarity += similarity
                    count += 1
            
            avg_similarity = total_similarity / count if count > 0 else 0.0
            similarity_scores.append(avg_similarity)
        
        # Weight predictions by their consensus similarity
        weighted_diseases = {}
        for pred, weight in zip(predictions, similarity_scores):
            disease = extract_disease_from_text(pred, DISEASES)
            if disease:
                if disease not in weighted_diseases:
                    weighted_diseases[disease] = 0.0
                weighted_diseases[disease] += weight
        
        if not weighted_diseases:
            return "Unknown"
        
        # Select disease with highest weighted score
        final_disease = max(weighted_diseases.items(), key=lambda x: x[1])[0]
        return final_disease
    
    def confidence_weighted_voting(self, predictions):
        """Confidence-weighted voting based on prediction certainty."""
        if not predictions:
            return "Unknown"
        
        # Calculate confidence based on how specific and clear the prediction is
        confidence_scores = []
        for pred in predictions:
            # Confidence based on prediction length and specificity
            words = pred.split()
            if len(words) <= 3:  # Very concise predictions are more confident
                confidence = 1.0
            elif len(words) <= 6:
                confidence = 0.8
            else:
                confidence = 0.5
            
            # Boost confidence if prediction contains disease names
            if any(disease.lower() in pred.lower() for disease in DISEASES):
                confidence += 0.2
            
            confidence_scores.append(min(1.0, confidence))
        
        # Weight diseases by confidence scores
        weighted_diseases = {}
        for pred, confidence in zip(predictions, confidence_scores):
            disease = extract_disease_from_text(pred, DISEASES)
            if disease:
                if disease not in weighted_diseases:
                    weighted_diseases[disease] = 0.0
                weighted_diseases[disease] += confidence
        
        if not weighted_diseases:
            return "Unknown"
        
        # Select disease with highest weighted score
        final_disease = max(weighted_diseases.items(), key=lambda x: x[1])[0]
        return final_disease

# --- 8. Evaluation with Aggregation ---

def evaluate_with_aggregation(best_prompts, llm, test_data, aggregation_method="majority"):
    """Evaluates the model using aggregation methods to find accuracy."""
    aggregator = AggregationMethods(llm)
    
    correct_predictions = 0
    total_predictions = 0
    
    print(f"\n--- Starting Evaluation with {aggregation_method} Aggregation ---")
    
    for test_sample in tqdm(test_data, desc="Testing"):
        # Generate predictions from all best prompts
        predictions = []
        for prompt in best_prompts:
            pred = llm.generate(
                system_prompt=prompt,
                symptom_text=test_sample["symptom_text"],
                kg_paths=test_sample["kg_paths"]
            )
            predictions.append(pred)
        
        # Apply aggregation method
        if aggregation_method == "majority":
            final_prediction = aggregator.majority_vote(predictions)
        elif aggregation_method == "weighted_semantic":
            final_prediction = aggregator.weighted_semantic_similarity(predictions)
        elif aggregation_method == "confidence_weighted":
            final_prediction = aggregator.confidence_weighted_voting(predictions)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation_method}")
        
        # Evaluate correctness using semantic similarity
        similarity = llm.evaluate_semantic_similarity(final_prediction, test_sample["disease_label"])
        is_correct = similarity >= 0.7
        
        if is_correct:
            correct_predictions += 1
        
        total_predictions += 1
    
    # Calculate accuracy
    accuracy = (correct_predictions / total_predictions) * 100 if total_predictions > 0 else 0
    
    print(f"\n--- Evaluation Complete ---")
    print(f"Aggregation Method: {aggregation_method}")
    print(f"Accuracy: {accuracy:.2f}% ({correct_predictions}/{total_predictions})")
    
    return accuracy

# --- 9. Terminal Output Capture ---

class TerminalCapture:
    """Captures terminal output to a file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log_file = open(filename, 'w', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()
        
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
        
    def close(self):
        self.log_file.close()

# --- 10. Main Execution ---

def main():
    """Main function to run the entire pipeline."""
    # Start capturing terminal output
    terminal_capture = TerminalCapture("E:/DLprob/terminal_output.txt")
    sys.stdout = terminal_capture
    
    try:
        # Create disease list string for prior text
        disease_list_str = ", ".join(DISEASES)
        
        # Define the prior belief about what makes a good prompt
        prior_text = (
            "1. The prompt must instruct the model to provide accurate medical diagnoses.\n"
            "2. Diagnoses must be derived primarily from the patient note content.\n"
            "3. Knowledge graph paths may be used only as supporting evidence, not as the primary source.\n"
            "4. The prompt must explicitly forbid hallucinating diagnoses not supported by the clinical evidence.\n"
            f"5. The diagnosis must be chosen ONLY from the following 24 categories: {disease_list_str}.\n"
            "6. The prompt MUST be GENERAL and applicable to ALL patients - NO specific symptoms, demographic details, or case examples.\n"
            "7. The prompt should focus on abstract medical reasoning principles that work for any patient presentation."
        )
        
        # Use only 3 initial prompts as requested
        initial_prompts = [
            f"As a doctor, review the patient note and identify the primary diagnosis from the available disease categories. Consider the knowledge graph paths as additional context. Choose only from: {disease_list_str}.",
            f"Diagnose the patient based on their symptoms. The knowledge graph information may help confirm your diagnosis. Select only from these diseases: {disease_list_str}.",
            f"Analyze the patient symptoms and knowledge graph information, then output likely diagnosis from the provided disease list. Select only from these diseases: {disease_list_str}."
        ]

        # Load Data
        print("Loading training data...")
        train_data = load_data(TRAIN_SYMPTOMS_FILE, TRAIN_KG_FILE)
        print("Loading test data...")
        test_data = load_data(TEST_SYMPTOMS_FILE, TEST_KG_FILE)

        if not train_data:
            print("Error: No training data loaded. Check file paths and content.")
            return

        # Display sample data structure
        if train_data:
            sample = train_data[0]
            print(f"\nSample data structure:")
            print(f"ID: {sample['id']}")
            print(f"Symptoms: {sample['symptom_text'][:100]}...")
            print(f"Disease Label: {sample['disease_label']}")
            print(f"KG Paths preview: {sample['kg_paths'][:200]}...")

        # Initialize LLM
        llm = LLMInterface()

        # Run MHLP Sampler for each initial prompt
        sampler = MHLPSampler(llm, train_data, prior_text)
        
        all_sampled_prompts = []
        for i, initial_prompt in enumerate(initial_prompts):
            print(f"\n{'='*60}")
            print(f"Processing initial prompt {i+1}/{len(initial_prompts)}")
            print(f"{'='*60}")
            
            prompts_from_chain = sampler.run_chain_for_initial_prompt(initial_prompt)
            all_sampled_prompts.extend(prompts_from_chain)

        print(f"\nTotal generated prompts: {len(all_sampled_prompts)}")
        
        # Remove duplicates while preserving order
        unique_prompts = []
        seen = set()
        for prompt in all_sampled_prompts:
            if prompt not in seen:
                seen.add(prompt)
                unique_prompts.append(prompt)
        
        print(f"Unique prompts after deduplication: {len(unique_prompts)}")
        
        # Select best 5 prompts from all generated ones
        best_prompts = select_best_prompts(unique_prompts, llm, train_data, num_best=5)
        
        print(f"\nSelected {len(best_prompts)} best prompts for evaluation:")
        for i, prompt in enumerate(best_prompts):
            print(f"  {i+1}. {prompt[:100]}...")

        # Evaluate with different aggregation methods
        aggregation_results = {}
        
        # Method 1: Majority Voting
        print("\n" + "="*80)
        print("EVALUATION WITH MAJORITY VOTING AGGREGATION")
        print("="*80)
        majority_accuracy = evaluate_with_aggregation(best_prompts, llm, test_data, "majority")
        aggregation_results["majority"] = majority_accuracy
        
        # Method 2: Weighted Semantic Similarity
        print("\n" + "="*80)
        print("EVALUATION WITH WEIGHTED SEMANTIC AGGREGATION")
        print("="*80)
        weighted_accuracy = evaluate_with_aggregation(best_prompts, llm, test_data, "weighted_semantic")
        aggregation_results["weighted_semantic"] = weighted_accuracy
        
        # Method 3: Confidence Weighted Voting
        print("\n" + "="*80)
        print("EVALUATION WITH CONFIDENCE WEIGHTED AGGREGATION")
        print("="*80)
        confidence_accuracy = evaluate_with_aggregation(best_prompts, llm, test_data, "confidence_weighted")
        aggregation_results["confidence_weighted"] = confidence_accuracy
        
        # Compare all methods
        print("\n" + "="*80)
        print("AGGREGATION METHODS COMPARISON")
        print("="*80)
        print(f"{'Method':<25} {'Accuracy':<10}")
        print("-" * 40)
        
        for method, accuracy in aggregation_results.items():
            print(f"{method:<25} {accuracy:<10.2f}%")

        # Find the best aggregation method
        best_method = max(aggregation_results.items(), key=lambda x: x[1])
        print(f"\nBest aggregation method: {best_method[0]} with {best_method[1]:.2f}% accuracy")

        # Save comprehensive results
        output_data = {
            "initial_prompts": initial_prompts,
            "all_generated_prompts": all_sampled_prompts,
            "selected_best_prompts": best_prompts,
            "aggregation_results": aggregation_results,
            "best_method": best_method[0],
            "best_accuracy": best_method[1],
            "test_size": len(test_data),
            "disease_labels_used": DISEASES
        }
        
        with open("E:/DLprob/best_prompts_with_aggregation.json", "w") as f:
            json.dump(output_data, f, indent=2)
        print("\nBest prompts with aggregation results saved to E:/DLprob/best_prompts_with_aggregation.json")
        
        # Also save a human-readable version
        with open("E:/DLprob/aggregation_results_readable.txt", "w") as f:
            f.write("=== MEDICAL DIAGNOSIS WITH AGGREGATION RESULTS ===\n\n")
            
            f.write("AGGREGATION METHODS COMPARISON:\n")
            f.write(f"{'Method':<25} {'Accuracy':<10}\n")
            f.write("-" * 40 + "\n")
            
            for method, accuracy in aggregation_results.items():
                f.write(f"{method:<25} {accuracy:<10.2f}%\n")
            
            f.write(f"\nBest aggregation method: {best_method[0]} with {best_method[1]:.2f}% accuracy\n")
            
            f.write("\nSELECTED BEST PROMPTS:\n")
            for i, prompt in enumerate(best_prompts):
                f.write(f"{i+1}. {prompt}\n\n")
        
        print("Readable aggregation results saved to E:/DLprob/aggregation_results_readable.txt")
        
    finally:
        # Restore stdout and close the log file
        sys.stdout = terminal_capture.terminal
        terminal_capture.close()
        print("Terminal output saved to E:/DLprob/terminal_output.txt")

if __name__ == "__main__":
    main()