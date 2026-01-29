🧠 Enhancing LLM Medical Reasoning using GNN and Prompt Engineering

This repository contains the implementation of our research project:

Enhancing LLM Medical Reasoning through Graph Neural Networks and Prompt Optimization

The project proposes a hybrid medical AI framework that improves disease diagnosis accuracy and explainability by integrating Graph Neural Networks (GNNs) with Large Language Models (LLMs) using automated prompt optimization and medical knowledge graphs.

📌 Overview

Large Language Models (LLMs) show promise in medical diagnosis but often suffer from hallucinations and poor reasoning when processing complex clinical data.
To address this, we introduce a system that:

Extracts structured medical knowledge from clinical notes

Uses a Graph Isomorphism Network (GIN) over the UMLS SNOMED CT knowledge graph

Retrieves explainable disease pathways

Optimizes prompts using Metropolis–Hastings through LLM Proposals (MHLP) with TextGrad

Uses 4-bit quantization to enable deployment on resource-constrained systems

🏗️ System Architecture

Pipeline:

Clinical notes → CUI extraction (QuickUMLS)

CUIs → SAPBERT embeddings

Multi-hop traversal on UMLS knowledge graph

Graph Isomorphism Network (GIN) for path scoring

Top disease paths → prompt context

Prompt optimization using MHLP + TextGrad

Diagnosis generation using BioMistral

Final prediction via majority voting

This design enables accurate, explainable, and efficient medical reasoning.

🧬 Key Components
🔹 Graph Neural Network (GIN)

Learns relationships between symptoms, body parts, and diseases

Operates on multi-hop subgraphs extracted from UMLS

Achieves 92% test accuracy in disease path generation

🔹 Prompt Optimization (MHLP + TextGrad)

Automatically refines prompts using Bayesian sampling

Avoids manual prompt engineering

Improves LLM diagnostic accuracy to 98%

🔹 Quantized LLM Inference

Uses 4-bit quantization on BioMistral-7B

Reduces memory usage from 14.5 GB → 7.5 GB

Maintains diagnostic performance

📊 Dataset

Symptom2Disease Dataset

24 diseases

50 symptom descriptions per disease

UMLS Metathesaurus

SNOMED CT relationships

Concept Unique Identifiers (CUIs)

📈 Results
Component	Metric	Performance
GNN Path Generation	Test Accuracy	92%
LLM Diagnosis	Accuracy	98%
Quantization	Memory Reduction	48.3%
Inference Speed	Speedup	~1.2×

The system also provides traceable reasoning paths, enabling clinical interpretability.
