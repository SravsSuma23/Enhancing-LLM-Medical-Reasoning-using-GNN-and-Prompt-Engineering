import os
os.chdir("E:/")
import os

os.environ["HF_HOME"] = "E:/cache"
os.environ["TRANSFORMERS_CACHE"] = "E:/cache"
os.environ["TORCH_HOME"] = "E:/torch_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import time
import requests
from transformers import AutoTokenizer, AutoModel
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging
import numpy as np
import torch
from torch.autograd import Variable 
import torch.nn as nn
import torch.nn.functional as F
import math 
import pandas as pd 
import json
from tqdm import tqdm 
import argparse
import datetime
import random 
import re
from torch.utils.data import Dataset, TensorDataset, DataLoader
import pickle   
import networkx as nx
import faiss 
from mpi4py import MPI  # for parallelization

# ================== DATASET PATHS ==================
DOWNLOADS_PATH = "C:/Users/Admin/Downloads/"  # Define base path for downloads
CUI_AUI_MAPPING_PATH = os.path.join(DOWNLOADS_PATH, "sm_t047_cui_aui_eng.pkl")
SNOMED_GRAPH_PATH = os.path.join(DOWNLOADS_PATH, "SNOMED_CUI_MAJID_Graph_wSelf.pkl")
UMLS_RELATIONS_PATH = os.path.join(DOWNLOADS_PATH, "UMLS_refined_relations_DRKnows.csv")
# ===================================================

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create directories for local backup if they don't exist
os.makedirs("./local_sapbert_tokenizer", exist_ok=True)
os.makedirs("./local_sapbert_model", exist_ok=True)

# Retry configuration with exponential backoff
@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=4, max=60),
       retry=retry_if_exception_type((requests.exceptions.RequestException, OSError, TimeoutError)))
def load_model_with_retry():
    try:
        logger.info("Attempting to download model...")
        return AutoModel.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    except Exception as e:
        logger.error(f"Model download attempt failed: {str(e)}")
        raise

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=4, max=60),
       retry=retry_if_exception_type((requests.exceptions.RequestException, OSError, TimeoutError)))
def load_tokenizer_with_retry():
    try:
        logger.info("Attempting to download tokenizer...")
        return AutoTokenizer.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    except Exception as e:
        logger.error(f"Tokenizer download attempt failed: {str(e)}")
        raise

# Load components with retry
try:
    logger.info("Loading tokenizer...")
    tokenizer = load_tokenizer_with_retry()
    logger.info("Tokenizer loaded successfully from online source!")
    
    # Save tokenizer locally for future use
    tokenizer.save_pretrained("./local_sapbert_tokenizer")
    logger.info("Tokenizer saved to local backup.")
    
    logger.info("Loading model...")
    model = load_model_with_retry()
    logger.info("Model loaded successfully from online source!")
    
    # Save model locally for future use
    model.save_pretrained("./local_sapbert_model")
    logger.info("Model saved to local backup.")
    
except Exception as e:
    logger.error(f"Failed to load from online source after multiple attempts: {e}")
    # Fallback to local files if available
    try:
        logger.info("Attempting to load from local backup...")
        tokenizer = AutoTokenizer.from_pretrained("./local_sapbert_tokenizer")
        model = AutoModel.from_pretrained("./local_sapbert_model")
        logger.info("Successfully loaded from local backup!")
    except Exception as local_e:
        logger.error(f"Failed to load from local backup: {local_e}")
        # Provide detailed instructions for manual download
        logger.error(
            "Please manually download the required files:\n"
            "1. Visit https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext/tree/main\n"
            "2. Download ALL files to './local_sapbert_tokenizer' and './local_sapbert_model'\n"
            "   - Must include: config.json, pytorch_model.bin, special_tokens_map.json, tokenizer_config.json, vocab.txt\n"
            "3. Rerun this script\n"
            "Alternatively, ensure you have a stable internet connection."
        )
        raise RuntimeError("Critical failure: Unable to load model from any source")

from torch.nn.utils.rnn import pad_sequence
from collections import OrderedDict

torch.manual_seed(2023)
random.seed(2023) 

# ==================== MPI UTILS ====================
def sync_networks(network):
    comm = MPI.COMM_WORLD
    flat_params = _get_flat_params_or_grads(network, mode='params')
    comm.Bcast(flat_params, root=0)
    _set_flat_params_or_grads(network, flat_params, mode='params')

def sync_grads(network):
    flat_grads = _get_flat_params_or_grads(network, mode='grads')
    comm = MPI.COMM_WORLD
    global_grads = np.zeros_like(flat_grads)
    comm.Allreduce(flat_grads, global_grads, op=MPI.SUM)
    _set_flat_params_or_grads(network, global_grads, mode='grads')

def _get_flat_params_or_grads(network, mode='params'):
    attr = 'data' if mode == 'params' else 'grad'
    # Get the device of the first parameter to ensure consistency
    device = next(network.parameters()).device
    return np.concatenate([getattr(param, attr).cpu().numpy().flatten() for param in network.parameters() if getattr(param, attr) is not None])

def _set_flat_params_or_grads(network, flat_params, mode='params'):
    attr = 'data' if mode == 'params' else 'grad'
    pointer = 0
    # Get the device of the first parameter to ensure consistency
    device = next(network.parameters()).device
    for param in network.parameters():
        if getattr(param, attr) is not None:  # Only process parameters with gradients
            numel = param.numel()
            if mode == 'params':
                param.data = torch.from_numpy(flat_params[pointer:pointer+numel]).view(param.size()).to(device)
            else:
                param.grad = torch.from_numpy(flat_params[pointer:pointer+numel]).view(param.size()).to(device)
            pointer += numel

# ==================== DATA UTILS ====================
def collate_fn(data):
    keys, input_cui_tks, input_text_tks, cuis_ids, golds, k2_golds, k3_golds = zip(*data)
    input_cui_tks_ids, input_cui_tks_attn = [], [] 
    input_text_tks_ids, input_text_tks_attn = [], [] 

    for i in range(len(data)):
        input_cui_tks_ids.append(input_cui_tks[i]["input_ids"])
        input_cui_tks_attn.append(input_cui_tks[i]["attention_mask"])
        input_text_tks_ids.append(input_text_tks[i]["input_ids"])
        input_text_tks_attn.append(input_text_tks[i]["attention_mask"])

    rst_cui_tks_ids = pad_sequence(input_cui_tks_ids)
    rst_cui_tks_attn = pad_sequence(input_cui_tks_attn)
    rst_text_tks_ids = pad_sequence(input_text_tks_ids)
    rst_text_tks_attn = pad_sequence(input_text_tks_attn)

    return (keys, rst_cui_tks_ids, rst_cui_tks_attn, rst_text_tks_ids, rst_text_tks_attn, cuis_ids, golds, k2_golds, k3_golds)

class PretrainData(Dataset):
    def __init__(self, datapath, tokenizer, cui_vocab, split='train', cui_flag=False, intermediate=True, oracle=False, k=None):
        self.data = json.load(open(datapath, 'r')) 
        self.all_keys = list(self.data.keys())
        # Split data: 90% train, 10% validation
        split_idx = int(len(self.all_keys) * 0.9)
        self.train_keys = self.all_keys[:split_idx]
        self.dev_keys = self.all_keys[split_idx:]
        
        # Use MPI to split data across processes
        mpi_id = MPI.COMM_WORLD.Get_rank()
        mpi_size = MPI.COMM_WORLD.Get_size()
        
        # Use split parameter to determine which keys to use
        if split == 'train':
            keys_to_use = self.train_keys
        else:  # 'dev' or 'val'
            keys_to_use = self.dev_keys
            
        interval = len(keys_to_use) // mpi_size
        start_idx = mpi_id * interval
        end_idx = start_idx + interval if mpi_id < mpi_size - 1 else len(keys_to_use)
        self.process_keys = keys_to_use[start_idx:end_idx]
        
        self.tokenizer = tokenizer 
        self.cui_vocab = cui_vocab 
        self.intermediate = intermediate
        self.cui_flag = cui_flag
        self.k = k
        self.oracle = oracle 

    def __len__(self):
        return len(self.process_keys)

    def __getitem__(self, index):
        k = self.process_keys[index]
        item = self.data[k]
        
        text = item['symptom_text']
        
        # Use symptom_cuis and body_part_cuis as starting nodes
        starting_cuis = item.get('symptom_cuis', []) + item.get('body_part_cuis', [])
        cuis_ids = [self.cui_vocab[i] for i in starting_cuis if i in self.cui_vocab]
        
        # Golds are the disease_cuis
        golds = [self.cui_vocab[i] for i in item['disease_cuis'] if i in self.cui_vocab]
            
        intermediate_golds = [] 
        k2_golds = []
        k3_golds = [] 
        
        # Use symptom terms and body part terms as context
        symptom_terms = item.get('symptom_terms', [])
        body_part_terms = item.get('body_part_terms', [])
        all_terms = symptom_terms + body_part_terms
        
        if self.cui_flag and all_terms:
            concept = " [SEP] ".join(list(set(all_terms)))
        else:
            concept = text 
        
        input_cui_tks = self.tokenizer(
            concept, 
            truncation=True, 
            padding="max_length", 
            max_length=256, 
            return_tensors="pt"
        )
        
        input_text_tks = self.tokenizer(
            text, 
            truncation=True, 
            padding="max_length",
            max_length=256, 
            return_tensors="pt"
        )

        return k, input_cui_tks, input_text_tks, cuis_ids, golds, k2_golds, k3_golds 

class TestSet(Dataset):
    """Test dataset class for your data format"""
    def __init__(self, datapath, tokenizer, cui_vocab, cui_flag=True, intermediate=True, oracle=False, k=None):
        if ".json" in datapath:
            self.data = json.load(open(datapath, 'r'))
        else:
            self.data = pickle.load(open(datapath, 'rb'))

        self.all_keys = list(self.data.keys())
        self.datapath = datapath 
        self.tokenizer = tokenizer 
        self.cui_vocab = cui_vocab 
        self.intermediate = intermediate
        self.cui_flag = cui_flag
        self.k = k
        self.oracle = oracle 

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        k = self.all_keys[index]
        item = self.data[k]
        
        # Extract text
        text = item['symptom_text']
        
        # Use symptom_cuis and body_part_cuis as starting nodes
        starting_cuis = item.get('symptom_cuis', []) + item.get('body_part_cuis', [])
        cuis_ids = [self.cui_vocab[i] for i in starting_cuis if i in self.cui_vocab]
        
        # Golds are the disease_cuis
        golds = [self.cui_vocab[i] for i in item['disease_cuis'] if i in self.cui_vocab]

        # Use symptom terms and body part terms as context
        symptom_terms = item.get('symptom_terms', [])
        body_part_terms = item.get('body_part_terms', [])
        all_terms = symptom_terms + body_part_terms
        
        if self.cui_flag and all_terms:
            concept = " [SEP] ".join(list(set(all_terms)))
        else:
            concept = text 
            
        intermediate_golds = [] 
        k2_golds = []
        k3_golds = [] 
        
        input_cui_tks = self.tokenizer(
            concept, 
            truncation=True, 
            padding="max_length", 
            max_length=256, 
            return_tensors="pt"
        )
        
        input_text_tks = self.tokenizer(
            text, 
            truncation=True, 
            padding="max_length",
            max_length=256, 
            return_tensors="pt"
        )

        return k, input_cui_tks, input_text_tks, cuis_ids, golds, k2_golds, k3_golds 

# ==================== GRAPH UTILS ====================
def retrieve_cuis(text, g, matcher):
    output = matcher.match(text)
    cui_output = [ii['cui'] for i in output for ii in i if ii['cui'] in g.nodes]
    terms = [ii['term'] for i in output for ii in i if ii['cui'] in g.nodes]
    return set(cui_output), output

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
            vp = cui_aui_mappings[tn[0]][0][1]
            phrase_paths[sp].append([vp, tn[1]])
    return phrase_paths

def retrieve_neighbors_paths_no_self(cui_lists, g, prev_candidate_paths_df):
    cui_neighbors = retrieve_subgraphs(cui_lists, g)
    all_neighbors = [] 
    all_paths = [] 
    path_memories = []
    path_buffer = {}
    
    if prev_candidate_paths_df is None: 
        all_neighbors = [vv[0] for k,v in cui_neighbors.items() for vv in v if len(v) !=0]
        all_paths = [[k, vv[0], vv[1]] for k,v in cui_neighbors.items() for vv in v if len(v) !=0]
        path_memories = [[[k], k, vv[0], vv[1]] for k,v in cui_neighbors.items() for vv in v if len(v) !=0]
    else:
        for _ in prev_candidate_paths_df.itertuples():
            src, tgt = _.Src, _.Tgt
            if src == tgt:
                continue 
            if tgt in path_buffer:
                path_buffer[tgt].append(src)
            else:
                path_buffer[tgt] = [src]
                
        for k,v in cui_neighbors.items():
            if len(v) == 0:
                record = [k,k,k,"self"]
                if record not in path_memories:
                    path_memories.append(record)
                continue 
            for vv in v:
                path_memories.append([path_buffer.get(k, [None]), k, vv[0], vv[1]]) 

        all_paths = [pm[1:] for pm in path_memories] 
        all_neighbors = [pm[-2] for pm in path_memories]
        
    return all_paths, all_neighbors, path_memories  

# ==================== GRAPH RETRIEVER UTILS ====================
def project_cui_to_vocab(all_paths_df, cui_vocab):
    vocab_idx = []
    new_srcs = all_paths_df['Tgt']
    for _ in new_srcs:
        vocab_idx.append(cui_vocab[_])
    return vocab_idx 

def sort_visited_paths(indices, all_paths_df, visited_path_embs, prev_visited_paths):
    visited_paths = {}
    new_src_cuis_emb = {}
    
    if len(prev_visited_paths) == 0:
        for _ in indices:
            k = _[0].item() 
            new_src = all_paths_df.iloc[k]['Tgt'] 
            p = all_paths_df.iloc[k]['Src'] + " --> " + all_paths_df.iloc[k]['Edge'] + " --> " + new_src
            visited_paths[new_src] = p
            new_src_cuis_emb[new_src] = visited_path_embs[_[0],:]
    else:
        for _ in indices:
            k = _[0].item()
            new_src = all_paths_df.iloc[k]['Tgt'] 
            if all_paths_df.iloc[k]['Src'] in prev_visited_paths:
                prev_p = prev_visited_paths[all_paths_df.iloc[k]['Src']]
                p = prev_p + " --> " + all_paths_df.iloc[k]['Edge'] + " --> " + new_src 
            else:
                p = all_paths_df.iloc[k]['Src'] + " -->" + all_paths_df.iloc[k]['Edge'] + " --> " + new_src
            visited_paths[new_src] = p
            new_src_cuis_emb[new_src] = visited_path_embs[_[0],:] 

    return visited_paths, new_src_cuis_emb 

def prune_paths(input_text_vec, cand_neighbors_vs, cand_neighbors_list, threshold=0.8):
    tgt_embs = cand_neighbors_vs.detach().numpy()
    xq = input_text_vec.clone().cpu().detach().numpy()
    d = tgt_embs.shape[-1]
    nb = tgt_embs.shape[0]
    k = int(nb * threshold)
    
    index = faiss.IndexFlatIP(d)
    index.add(tgt_embs)
    D, I = index.search(xq,k)
    
    I_sorted = np.sort(I, axis=1)
    new_cand_neighbor_vs = tgt_embs[I_sorted[0]]
    new_cand_neighbors_lists = [cand_neighbors_list[_] for _ in I_sorted[0]]
    
    return new_cand_neighbors_lists, new_cand_neighbor_vs

# ==================== GNN COMPONENTS ====================
class CuiEmbedding:
    def __init__(self, embedding_file):
        self.data = pickle.load(open(embedding_file, 'rb')) 

    def encode(self, cui_lists):
        outputs = [torch.as_tensor(self.data[c]) for c in cui_lists] 
        return torch.stack(outputs).squeeze(1)

    def update(self, cui_idx_dicts, cui_embeddings):
        for _, c in enumerate(cui_idx_dicts):
            self.data[c] = cui_embeddings[_,:].unsqueeze(0).detach().cpu()

class EdgeOneHot:
    def __init__(self, edge_mappings):
        self.edge_mappings = edge_mappings
        self.onehot_mat = F.one_hot(torch.arange(0, len(self.edge_mappings)), num_classes=len(self.edge_mappings))

    def Lookup(self, edge_lists):
        indices = torch.tensor([self.edge_mappings[e] for e in edge_lists])
        vectors = self.onehot_mat[indices]
        return vectors


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.linears = nn.ModuleList()
        self.mlp_layer1 = nn.Linear(input_dim, hidden_dim, bias=False) 
        self.mlp_layer2 = nn.Linear(hidden_dim, output_dim, bias=False) 
        nn.init.xavier_uniform_(self.mlp_layer1.weight)
        nn.init.xavier_uniform_(self.mlp_layer2.weight)
        self.linears.append(self.mlp_layer1)
        self.linears.append(self.mlp_layer2)
        self.batch_norm = nn.BatchNorm1d((hidden_dim))

    def forward(self, x):
        h = x
        if h.shape[0] == 1:
            h = F.relu(self.linears[0](h), inplace=True) 
        else:
            h = F.relu(self.batch_norm(self.linears[0](h)), inplace=True)
        return self.linears[1](h)

class GINStack(nn.Module):
    def __init__(self, dim_h, device):
        super().__init__()
        self.conv1 = NodeAggregateGIN(dim_h, dim_h, dim_h, device)
        self.conv2 = NodeAggregateGIN(dim_h, dim_h, dim_h, device)
        self.conv3 = NodeAggregateGIN(dim_h, dim_h, dim_h, device)
        self.lin1 = nn.Linear(dim_h*3, dim_h)
        self.lin2 = nn.Linear(dim_h, dim_h)
        self.device = device

    def forward(self, paths_srcs, path_tgt_edges_per_src, candidate_paths_df):
        h1, src_dicts1 = self.conv1(paths_srcs, path_tgt_edges_per_src, candidate_paths_df)
        h2, src_dicts2 = self.conv2(paths_srcs, path_tgt_edges_per_src, candidate_paths_df)
        h3, src_dicts3 = self.conv3(paths_srcs, path_tgt_edges_per_src, candidate_paths_df)

        h = torch.cat((h1, h2, h3), dim=1)
        h = self.lin1(h)
        h = h.relu()
        h = F.dropout(h, p=0.5)
        h = self.lin2(h)
        self.src_df_dicts = self.conv1.src_df_dicts 
        return h, src_dicts1 

class NodeAggregateGIN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, device, init_eps=0, learn_eps=False):
        super().__init__()
        self.edge_linear = nn.Linear(hidden_dim+108, hidden_dim)
        self.aggr = MLP(input_dim, hidden_dim, output_dim) 
        self.device = device 
        if learn_eps:
            self.eps = nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps",torch.FloatTensor([init_eps]))

    def message(self, path_tgt_edges_per_src, edge_dicts):
        msgs = F.relu(path_tgt_edges_per_src).to('cuda')
        msgs_dict = {}
        for k, v in edge_dicts.items():
            indices = torch.tensor(v).to(self.device)
            indices = indices.to(torch.device('cuda'))
            msgs_dict[k] = torch.sum(msgs[indices], dim=0).unsqueeze(0)
        return msgs_dict 

    def organize_neighbors(self, candidate_paths_df):
        outputs = {}
        src_dicts = OrderedDict()
        for rowid, item in candidate_paths_df.iterrows():
            src = item[0]
            if src in outputs:
                outputs[src].append(rowid)
            else:
                outputs[src] = [rowid]
                src_dicts[src] = [rowid] 
        return outputs, src_dicts  

    def forward(self, paths_srcs, path_tgt_edges_per_src, candidate_paths_df):
        df_edge_dicts, src_dicts = self.organize_neighbors(candidate_paths_df)
        cand_cuis_mappings = {k: v for v, k in enumerate(set(candidate_paths_df['Src'].to_list()))}
        sorted_cand_cuis_mappings_keys = sorted(list(cand_cuis_mappings.keys()))
        for v, k in enumerate(sorted_cand_cuis_mappings_keys):
            cand_cuis_mappings[k] = v  

        self.src_dicts = src_dicts
        self.src_df_dicts = df_edge_dicts
        msgs_dict = self.message(path_tgt_edges_per_src, df_edge_dicts)
        outputs = [] 
        new_src_dicts = {} 
        count = 0
        
        for k, v in src_dicts.items():
            new_src_dicts[k] = count
            count += 1
            h_src = paths_srcs[cand_cuis_mappings[k]].unsqueeze(0)
            h_msg = self.edge_linear(msgs_dict[k].to(self.device)) 
            h_n_prime = (1 + self.eps) * h_src + h_msg 
            outputs.append(h_n_prime)
            
        raw_feats = torch.cat(outputs) 
        output = self.aggr(raw_feats.squeeze(1))
        return output, new_src_dicts  

class PathEncoder(nn.Module):
    def __init__(self, hdim, path_dim):
        super(PathEncoder, self).__init__() 
        self.d = hdim 
        self.src_weights = nn.Linear(hdim, hdim)
        self.tgt_weights = nn.Linear(path_dim, hdim)  # Fixed the variable name
        self.batch_norm = nn.BatchNorm1d((hdim))
        nn.init.xavier_uniform_(self.src_weights.weight)
        nn.init.xavier_uniform_(self.tgt_weights.weight)

    def forward(self, src, tgt):
        hpath = self.src_weights(src) + self.tgt_weights(tgt)  # Fixed the variable name
        if hpath.shape[0] == 1:
            hpath = F.relu(hpath, inplace=True)
        else:
            hpath = F.relu(self.batch_norm(hpath), inplace=True)
        return hpath

class PathEncoderTransformer(nn.Module):
    def __init__(self, hdim, path_dim):
        super(PathEncoderTransformer, self).__init__() 
        self.d = hdim 
        self.src_weights = nn.Linear(hdim, hdim)
        self.tgt_weights = nn.Linear(path_dim, hdim)
        self.batch_norm = nn.BatchNorm1d((hdim))
        nn.init.xavier_uniform_(self.src_weights.weight)
        nn.init.xavier_uniform_(self.tgt_weights.weight)

    def forward(self, src, tgt):
        htgt = self.tgt_weights(tgt)
        htgt = htgt.view(htgt.shape[0], 1, htgt.shape[-1])
        hpath = self.src_weights(src) + htgt.squeeze(1)
        return hpath

class PathRanker(nn.Module):
    def __init__(self, hdim, nums_of_head, attn_weight_mode="Linear", cui_flag=True):
        super(PathRanker, self).__init__()
        self.attention = nn.MultiheadAttention(4*hdim, nums_of_head)
        self.cui_flag = cui_flag
        self.attn_mode = attn_weight_mode
        self.mid_layer = nn.Linear(4*hdim, hdim)
        self.score = nn.Linear(hdim, 1)
        nn.init.xavier_uniform_(self.mid_layer.weight)
        nn.init.xavier_uniform_(self.score.weight)

    def forward(self, task_inputs, cui_inputs, path_embeddings):
        task_rel = torch.cat((
            task_inputs, 
            path_embeddings, 
            torch.abs(task_inputs - path_embeddings),
            task_inputs * path_embeddings
        ), 1)
        
        if self.cui_flag:
            cui_rel = torch.cat((
                cui_inputs, 
                path_embeddings, 
                torch.abs(cui_inputs - path_embeddings),
                cui_inputs * path_embeddings
            ), 1)
            merge_repr = task_rel * cui_rel 
            attn_output, attn_output_weights = self.attention(merge_repr, merge_repr, merge_repr)
            self.attn_output_weights = attn_output_weights
        else:
            attn_output, attn_output_weights = self.attention(task_rel, task_rel, task_rel)

        scores = self.score(F.relu(self.mid_layer(attn_output)))
        return scores, attn_output, attn_output_weights

# ==================== GRAPH MODEL ====================
class GraphModel(nn.Module):
    def __init__(self, g, cui_embedding, hdim, nums_of_head, edges_dicts, 
                 cui_aui_mappings, nums_of_hops, top_n, device, gnn_update=False, 
                 cui_flag=True, path_encoder_type="Transformer", gnn_type="Stack", prune_thsh=0.8):
        super(GraphModel, self).__init__()
        self.n_encoder = cui_embedding
        self.e_encoder = EdgeOneHot(edges_dicts)
        self.p_encoder_type = path_encoder_type
        
        if self.p_encoder_type == "Transformer":
            self.p_encoder = PathEncoderTransformer(hdim, hdim+108)
        else:
            self.p_encoder = PathEncoder(hdim, hdim+108)
            
        self.p_ranker = PathRanker(hdim, nums_of_head, cui_flag)
        self.g = g
        self.k = nums_of_hops
        self.path_per_batch_size = 128  
        self.top_n = top_n 
        self.logit_loss_mode = "last"
        self.edges_mappings = edges_dicts
        self.visited_paths = {}
        self.src_cui_emb = {}
        self.device = device 
        self.candidate_paths_df = None
        self.gnn_update = gnn_update 
        self.prune_thsh = prune_thsh
        self.gnn_type = gnn_type
        
        if self.gnn_update: 
            if self.gnn_type == "Stack":
                self.gnn = GINStack(hdim, self.device) 
            else:
                self.gnn = NodeAggregateGIN(hdim, hdim, hdim, self.device)

    def one_iteration(self, task_emb, cui_lists, running_k, context_emb=None, stop_flag=False, prune_thsh=0.8):
        candidate_paths, candidate_neighbors, path_memories = retrieve_neighbors_paths_no_self(cui_lists, self.g, self.candidate_paths_df)  
        candidate_paths_df = pd.DataFrame(candidate_paths, columns=['Src', 'Tgt', 'Edge'])
        path_mem_df = pd.DataFrame(path_memories, columns=['Prev','Src', 'Tgt', 'Edge'])
        self.candidate_paths_df = candidate_paths_df
        
        if len(candidate_neighbors) == 0:
            return [], [], [], True  
        else:
            cand_neighbors_mappings = {k: v for v, k in enumerate(set(candidate_neighbors))}
            cand_cuis_mappings = {k: v for v, k in enumerate(set(candidate_paths_df['Src'].to_list()))}
            
            if len(list(cand_neighbors_mappings.keys())) == 0:
                return [], [], [], True

            sorted_cand_neighbors_mappings_keys = sorted(list(cand_neighbors_mappings.keys()))
            for v, k in enumerate(sorted_cand_neighbors_mappings_keys):
                cand_neighbors_mappings[k] = v

            sorted_cand_cuis_mappings_keys = sorted(list(cand_cuis_mappings.keys()))
            for v,k in enumerate(sorted_cand_cuis_mappings_keys):
                cand_cuis_mappings[k] = v

            cand_neighbors_vs = self.n_encoder.encode(sorted_cand_neighbors_mappings_keys)

            if len(cand_neighbors_mappings) > 5000:
                pruned_tgt_idx, pruned_cand_neighbors_vs = prune_paths(
                    task_emb, 
                    cand_neighbors_vs, 
                    sorted_cand_neighbors_mappings_keys,
                    threshold=0.5 if len(cand_neighbors_mappings) > 15000 else prune_thsh
                )
                remove_tgt_list = list(set(sorted_cand_neighbors_mappings_keys).difference(set(pruned_tgt_idx)))
                cand_neighbors_mappings = {v: k for k, v in enumerate(pruned_tgt_idx)} 
                cand_neighbors_vs = torch.from_numpy(pruned_cand_neighbors_vs)
                candidate_paths_df = candidate_paths_df[~candidate_paths_df['Tgt'].isin(remove_tgt_list)]
                candidate_paths_df = candidate_paths_df.reset_index(drop=True)
                self.candidate_paths_df = candidate_paths_df

            # Define cand_cui_vs in the outer scope
            cand_cui_vs = None
            if running_k > 0:
                cand_cui_vs = torch.stack([self.src_cui_emb[v] for v in sorted_cand_cuis_mappings_keys])
            else:
                cand_cui_vs = self.n_encoder.encode(sorted_cand_cuis_mappings_keys).to(self.device)

            prev_srcs = [] 
            if self.p_encoder_type == "Transformer":
                for k, v in cand_cuis_mappings.items():
                    prev_src_repr = self.n_encoder.encode(path_mem_df.iloc[v]['Prev']).to(self.device)
                    if len(cand_cui_vs[v].shape) == 1:
                        cui_vs_repr = torch.cat((prev_src_repr, cand_cui_vs[v].unsqueeze(0)), dim=0)
                    else:
                        cui_vs_repr = torch.cat((prev_src_repr, cand_cui_vs[v]), dim=0)
                    prev_srcs.append(cui_vs_repr)
                prev_srcs_padded = pad_sequence(prev_srcs, batch_first=True)

            all_paths_src, all_paths_tgt_edges = [], [] 

            for i in range(len(candidate_paths_df)):
                v_emb = cand_neighbors_vs[cand_neighbors_mappings[candidate_paths_df.iloc[i]['Tgt']]].unsqueeze(0)
                e_emb = self.e_encoder.onehot_mat[self.edges_mappings[candidate_paths_df.iloc[i]['Edge']]].unsqueeze(0)
                path_emb = torch.cat((v_emb, e_emb), dim=-1)
                all_paths_tgt_edges.append(path_emb)

            paths_tgt_edges = torch.stack(all_paths_tgt_edges)
            
            if self.p_encoder_type == "Transformer":
                all_paths_src = [prev_srcs_padded[cand_cuis_mappings[candidate_paths_df.iloc[i]['Src']]] for i in range(len(candidate_paths_df))]
            elif not self.gnn_update:
                all_paths_src = [cand_cui_vs[cand_cuis_mappings[candidate_paths_df.iloc[i]['Src']]] for i in range(len(candidate_paths_df))]
            else:
                h_gnn_outputs, updated_node_dicts = self.gnn(cand_cui_vs, paths_tgt_edges, candidate_paths_df)
                update_cui_idx_in_hgnn = updated_node_dicts
                all_paths_src = [h_gnn_outputs[update_cui_idx_in_hgnn[candidate_paths_df.iloc[i]['Src']]] for i in range(len(candidate_paths_df))] 
                
            paths_srcs = torch.stack(all_paths_src) 
            B = paths_tgt_edges.shape[0]
            path_scores = [] 
            visited_path_embs = []
            all_indices = torch.arange(0, B).long()
            
            for i in range(0, B, self.path_per_batch_size):
                indices = all_indices[i:i+self.path_per_batch_size]
                src_embs = paths_srcs[indices].to(self.device)
                path_embs = paths_tgt_edges[indices].squeeze(1).to(self.device)
                path_h = self.p_encoder(src_embs, path_embs)
                visited_path_embs.append(path_h)
                exp_task_emb = task_emb.expand(path_h.shape[0], 768)
                
                if context_emb is not None:
                    exp_context_emb = context_emb.expand(path_h.shape[0], 768) 
                    scores, attn, attn_weights = self.p_ranker(exp_task_emb, exp_context_emb, path_h.squeeze(1))
                else:
                    scores, attn, attn_weights = self.p_ranker(exp_task_emb, exp_task_emb, path_h.squeeze(1))
                path_scores.append(scores)

            visited_path_embs = torch.cat(visited_path_embs, dim=0) 
            final_scores = torch.cat(path_scores, dim=0)
            prev_visited_paths = self.visited_paths 
            
            if final_scores.shape[0] < self.top_n:
                vals, pred_indices = torch.topk(final_scores, final_scores.shape[0], dim=0) 
            else:
                vals, pred_indices = torch.topk(final_scores, self.top_n, dim=0)
                
            visited_paths, new_src_cuis_emb = sort_visited_paths(
                pred_indices, 
                candidate_paths_df, 
                visited_path_embs, 
                prev_visited_paths
            )
            
            self.visited_paths = visited_paths 
            self.src_cui_emb = new_src_cuis_emb

            del visited_path_embs, paths_srcs, paths_tgt_edges

        return final_scores, visited_paths, candidate_paths_df, stop_flag

# ==================== TRAINER ====================
class Trainer(nn.Module):
    def __init__(self, tokenizer, encoder, g, vocab_emb_file, hdim, nums_of_head, 
                 all_edge_mappings, cui_aui_mappings, cui_vocab, nums_of_hops,
                 top_n, device, nums_of_epochs, LR, contrastive_learning=True,
                 save_model_path=None, save_cui_embedding_path=None, gnn_update=True, 
                 cui_flag=True, intermediate=False, distance_metric="Cosine",
                 path_encoder_type="Transformer", gnn_type="Stack", prune_thsh=0.8):
        super(Trainer, self).__init__() 

        self.tokenizer = tokenizer 
        self.encoder = encoder
        self.CUI_encoder = CuiEmbedding(vocab_emb_file)
        self.gmodel = GraphModel(
            g, 
            self.CUI_encoder,
            hdim, 
            nums_of_head, 
            all_edge_mappings,
            cui_aui_mappings, 
            nums_of_hops,
            top_n,
            device, 
            gnn_update=gnn_update, 
            cui_flag=cui_flag,
            path_encoder_type=path_encoder_type,
            prune_thsh=prune_thsh,
            gnn_type=gnn_type
        ) 
        
        sync_networks(self.encoder)
        sync_networks(self.gmodel)
        
        self.device = device 
        self.LR = LR 
        self.adam_epsilon = 1e-8
        self.weight_decay = 0.99
        self.nums_of_epochs = nums_of_epochs
        self.vocab_emb_file = vocab_emb_file 
        self.intermediate = intermediate
        self.print_step = 128 
        self.distance_metric = distance_metric
        self.prune_thsh = prune_thsh
        self.mode = 'train' 
        self.g = g 
        self.loss_fn = nn.BCEWithLogitsLoss() 
        self.cui_vocab = cui_vocab
        self.rev_cui_vocab = {v:k for k, v in self.cui_vocab.items()}
        self.batch_loss = torch.tensor(0).float().to(self.device) 
        self.k = nums_of_hops
        self.save_cui_embedding_path = save_cui_embedding_path
        self.save_model_path = save_model_path
        self.contrastive_learning = contrastive_learning 
        self.gnn_update = gnn_update  # Store gnn_update flag

        logger.info("**** ============= **** ")
        exp_setting = (
            f"TRAINER SETUP: SAVE CUI EMBEDDING {save_cui_embedding_path} \n"
            f"NUMS OF HOPS: {nums_of_hops} \n TOP N NODES PER HOP: {top_n} \n"
            f"COMPUTE INTERMEDIATE LOSS: {self.intermediate} \n LEARNING RATE: {LR} \n"
            f"GNN UPDATE: {gnn_update} \n CUI FLAG: {cui_flag} \n"
            f"CONTRASTIVE LEARNING {contrastive_learning} \n"
            f"PATH ENCODER TYPE: {path_encoder_type} TRIPLET LOSS DISTANCE METRIC:{self.distance_metric}"
        )
        logger.info(exp_setting)
        logger.info("**** ============= **** ")

    def create_optimizers(self):
        no_decay = ["bias", "LayerNorm.weight"]
        encoder_params = [p for n, p in self.encoder.named_parameters() if not any(nd in n for nd in no_decay)]
        gmodel_params = list(self.gmodel.parameters())
        
        # Combine all parameters
        all_params = [
            {'params': encoder_params},
            {'params': gmodel_params}
        ]
        
        logger.info(f"LR: {self.LR}")
        
        if type(self.LR) == float:
            self.optimizer = torch.optim.AdamW(
                all_params, 
                lr=self.LR,
                weight_decay=1e-4
            )
        else:
            self.optimizer = torch.optim.AdamW(
                all_params, 
                lr=self.LR[0],
                weight_decay=1e-4
            )

    def compute_triplet_loss(self, task_emb, start_cui_idx, cand_df_tgt, gold_idx, margin=1.0, distance_metric="Cosine"):
        # Only compute triplet loss if GNN is enabled
        if not self.gnn_update:
            return
            
        src_embedding = torch.mean(self.gmodel.n_encoder.encode(start_cui_idx), dim=0).unsqueeze(0).to(self.device)
        anchor_embedding = task_emb * src_embedding
        
        for k, v in self.gmodel.gnn.src_df_dicts.items():
            tgt_cui_labels = [cand_df_tgt[i] for i in v]  # Fixed variable conflict
            tgt_pos_idx = [self.cui_vocab[tgt_cui] for tgt_cui in tgt_cui_labels if self.cui_vocab[tgt_cui] in gold_idx]
            tgt_neg_idx = [self.cui_vocab[tgt_cui] for tgt_cui in tgt_cui_labels if self.cui_vocab[tgt_cui] not in gold_idx]

            if len(tgt_neg_idx) > 128:
                sample_tgt_neg_idx = random.sample(tgt_neg_idx, 128)
            else:
                sample_tgt_neg_idx = tgt_neg_idx

            pos_distance, neg_distance = 0, 0
            for i, t in enumerate(tgt_pos_idx):  # Fixed variable conflict
                pos_emb = self.gmodel.n_encoder.encode([tgt_cui_labels[i]]).to(self.device)
                if distance_metric == "Cosine":
                    pos_distance += torch.sum(nn.CosineSimilarity(dim=1, eps=1e-6)(anchor_embedding, pos_emb), dim=-1) 
                else:
                    pos_distance += torch.sum(F.pairwise_distance(anchor_embedding, pos_emb, p=2), dim=-1)
                    
            if len(sample_tgt_neg_idx) == 0:
                continue 
                
            neg_embs = [] 
            for i, t in enumerate(sample_tgt_neg_idx):  # Fixed variable conflict
                neg_embs.append(self.gmodel.n_encoder.encode([tgt_cui_labels[i]]))
                
            neg_embs = torch.mean(torch.stack(neg_embs).squeeze(1), dim=0).unsqueeze(0).to(self.device)
            if distance_metric == "Cosine":
                neg_distance = torch.sum(nn.CosineSimilarity(dim=1, eps=1e-6)(anchor_embedding, neg_embs), dim=-1) 
            else: 
                neg_distance = torch.sum(F.pairwise_distance(anchor_embedding, neg_embs, p=2), dim=-1) 
                
            loss = torch.max(pos_distance - neg_distance + margin, torch.tensor(0.0).to(self.device))
            self.batch_loss += loss

        del anchor_embedding, neg_embs 

    def proj_to_vocab_compute_loss(self, entire_vocab, cui_idx_tensor, gold_idx_tensor): 
        for k, ele in enumerate(cui_idx_tensor):
            if ele in gold_idx_tensor[0]:
                loss = self.loss_fn(entire_vocab[:, ele], torch.tensor([1.]).to(self.device))
            else:
                 loss = self.loss_fn(entire_vocab[:, ele], torch.tensor([0.]).to(self.device))
            self.batch_loss += loss

    def forward_per_round(self, task_emb, context_emb, cui_lists, labels_idx_per_sample, k2_idx_per_sample,k3_idx_per_sample):
        running_k = 0 
        return_cui_lists = [] 
        init_cui_lists = cui_lists
        self.gmodel.candidate_paths_df = None 
        prev_visited_paths = {}
        prev_final_scores = None 
        prev_cand_cuis = [] 
        prev_cand_path_df = None 
        entire_vocab = torch.zeros(1, len(self.cui_vocab)).to(self.device) 

        for running_k in range(self.k):
            final_scores, visited_paths, candidate_paths_df, stop_flag = self.gmodel.one_iteration(
                task_emb, 
                cui_lists, 
                running_k, 
                context_emb=context_emb,
                prune_thsh=self.prune_thsh
            )  
            cui_lists = list(self.gmodel.src_cui_emb.keys())

            if not stop_flag:
                prev_visited_paths.update(visited_paths)
                prev_final_scores = final_scores 
                prev_cand_path_df = candidate_paths_df

                if running_k == self.k-1: 
                    return_cui_lists = cui_lists

                cand_cuis = candidate_paths_df['Tgt'].tolist()
            else:
                cand_cuis = []

            cui_idx = [self.cui_vocab[k] for k in cand_cuis] 
            cui_idx_tensor = torch.tensor(cui_idx)
            entire_vocab = torch.zeros(1, len(self.cui_vocab)).to(self.device)
            for k, ele in enumerate(cui_idx_tensor):
                entire_vocab[:, ele] += prev_final_scores[k]

            tgtlabels = torch.tensor([labels_idx_per_sample])
            
            if self.intermediate == True:
                if running_k == 0:
                    tgtlabels = torch.tensor([k2_idx_per_sample])
                elif running_k == 1 and self.k == 3:
                     tgtlabels = torch.tensor([k2_idx_per_sample])
             
            self.proj_to_vocab_compute_loss(entire_vocab, cui_idx_tensor, tgtlabels) 
            if self.contrastive_learning and self.mode == "train": 
                self.compute_triplet_loss(task_emb, init_cui_lists, cand_cuis, tgtlabels)

        return prev_visited_paths, prev_cand_cuis, prev_cand_path_df

    def measure_accuracy(self, gold_idx, batch_visited_paths, mode="Recall"):
        B = len(gold_idx)
        accs = []
        for _ in range(B):
            gold_cuis = [self.rev_cui_vocab[i] for i in gold_idx[_]]
            pred_cuis = [i for i in batch_visited_paths[_]]
            if mode == "Precision":
                acc = len(set(gold_cuis).intersection(set(pred_cuis))) / len(set(pred_cuis)) if pred_cuis else 0
            elif mode == "Recall":
                acc = len(set(gold_cuis).intersection(set(pred_cuis))) / len(set(gold_cuis)) if gold_cuis else 0
            else:
                prec = len(set(gold_cuis).intersection(set(pred_cuis))) / len(set(pred_cuis)) if pred_cuis else 0
                rec = len(set(gold_cuis).intersection(set(pred_cuis))) / len(set(gold_cuis)) if gold_cuis else 0
                acc = 2*(prec*rec)/(prec+rec) if (prec+rec) > 1 else 0
            accs.append(acc)
        return np.mean(accs) 

    def forward_per_batch(self, batch):
        keys, rst_cui_tks_ids, rst_cui_tks_attn, rst_text_tks_ids, rst_text_tks_attn, input_cuis_idx, labels_idx, k2_idx, k3_idx  = batch 
        input_task_embs = self.encoder(
            input_ids=rst_text_tks_ids.to(self.device).squeeze(0), 
            attention_mask=rst_text_tks_attn.to(self.device).squeeze(0)
        ).pooler_output
        
        input_cui_embs = self.encoder(
            input_ids=rst_text_tks_ids.to(self.device).squeeze(0), 
            attention_mask=rst_cui_tks_attn.to(self.device).squeeze(0)
        ).pooler_output
        B = input_cui_embs.shape[0]
        self.batch_loss = torch.tensor(0.0).to(self.device)
        batch_visited_paths = {}

        for i in range(B):
            key = keys[i]
            input_cui_lists = [self.rev_cui_vocab[idx] for idx in input_cuis_idx[i]]
            task_embs = input_task_embs[i,:].unsqueeze(0)
            cui_embs = input_cui_embs[i, :].unsqueeze(0)

            visited_paths, cand_cuis, candidate_paths_df = self.forward_per_round(
                task_embs, 
                cui_embs, 
                input_cui_lists, 
                labels_idx[i], 
                k2_idx[i],
                k3_idx[i],
            )
            batch_visited_paths[key] = visited_paths 

        accs = self.measure_accuracy(labels_idx, list(batch_visited_paths.values()))
        del input_task_embs, input_cui_embs, task_embs,  cui_embs
        return self.batch_loss.item(), batch_visited_paths, accs

    def validate(self, dev_data):
        with torch.no_grad():
            ep_loss_dev = [] 
            ep_acc_dev = [] 
            cnt = 0 
            dev_label_dict = {} 
            visited_paths_dev = {} 
            for batch in tqdm(dev_data):
                cnt +=1 
                if cnt > 10:  # Limit for quick validation
                    continue
                    
                keys, rst_cui_tks_ids, rst_cui_tks_attn, rst_text_tks_ids, rst_text_tks_attn, input_cuis_idx, labels_idx, k2_idx, k3_idx  = batch 

                input_task_embs = self.encoder(
                    input_ids=rst_text_tks_ids.to(self.device).squeeze(0), 
                    attention_mask=rst_text_tks_attn.to(self.device).squeeze(0)
                ).pooler_output
                
                input_cui_embs = self.encoder(
                    input_ids=rst_cui_tks_ids.to(self.device).squeeze(0), 
                    attention_mask=rst_cui_tks_attn.to(self.device).squeeze(0)
                ).pooler_output

                B = input_cui_embs.shape[0]
                self.batch_loss = torch.tensor(0.0).to(self.device)
                batch_visited_paths = {} 

                for i in range(B):
                    key = keys[i]
                    input_cui_lists = [self.rev_cui_vocab[idx] for idx in input_cuis_idx[i]]
                    task_embs = input_task_embs[i,:].unsqueeze(0)
                    cui_embs = input_cui_embs[i, :].unsqueeze(0)

                    visited_paths, cand_cuis, candidate_paths_df = self.forward_per_round(
                        task_embs, 
                        cui_embs, 
                        input_cui_lists, 
                        labels_idx[i], 
                        k2_idx[i],
                        k3_idx[i]
                    )
                    batch_visited_paths[key] = visited_paths
                    dev_label_dict[key] = labels_idx[i]

                accs = self.measure_accuracy(labels_idx, list(batch_visited_paths.values()))
                visited_paths_dev.update(batch_visited_paths)
                batch_loss = self.batch_loss.item()
                ep_loss_dev.append(batch_loss)
                ep_acc_dev.append(accs)
                
            this_ep_loss_dev = np.mean(ep_loss_dev)
            this_ep_acc_dev = np.mean(ep_acc_dev)
            del input_task_embs, input_cui_embs
            
        return this_ep_loss_dev, this_ep_acc_dev, dev_label_dict, visited_paths_dev

    def generate_outputs(self, data_loader, output_path):
        """Generate and save outputs (paths) for a dataset"""
        # Use nn.Module's eval method properly
        self.encoder.eval()
        self.gmodel.eval()
        
        all_labels = {}
        all_paths = {}
        
        with torch.no_grad():
            for batch in tqdm(data_loader):
                keys, rst_cui_tks_ids, rst_cui_tks_attn, rst_text_tks_ids, rst_text_tks_attn, input_cuis_idx, labels_idx, k2_idx, k3_idx = batch
                
                input_task_embs = self.encoder(
                    input_ids=rst_text_tks_ids.to(self.device).squeeze(0),
                    attention_mask=rst_text_tks_attn.to(self.device).squeeze(0)
                ).pooler_output
                
                input_cui_embs = self.encoder(
                    input_ids=rst_cui_tks_ids.to(self.device).squeeze(0),
                    attention_mask=rst_cui_tks_attn.to(self.device).squeeze(0)
                ).pooler_output
                
                B = input_cui_embs.shape[0]
                batch_visited_paths = {}
                
                for i in range(B):
                    key = keys[i]
                    input_cui_lists = [self.rev_cui_vocab[idx] for idx in input_cuis_idx[i]]
                    task_embs = input_task_embs[i, :].unsqueeze(0)
                    cui_embs = input_cui_embs[i, :].unsqueeze(0)
                    
                    visited_paths, _, _ = self.forward_per_round(
                        task_embs, cui_embs, input_cui_lists,
                        labels_idx[i], k2_idx[i], k3_idx[i]
                    )
                    batch_visited_paths[key] = visited_paths
                    all_labels[key] = labels_idx[i]
                
                all_paths.update(batch_visited_paths)
        
        # Save outputs in the required format
        output_data = {}
        for key in all_paths.keys():
            # Convert the paths dictionary to list of path strings
            path_strings = list(all_paths[key].values())
            output_data[key] = path_strings
        
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        
        return all_labels, all_paths

    def train_model(self, train_data, dev_data, lr_scheduler): 
        if not self.optimizer:
            self.create_optimizers()

        all_epoch_loss = [] 
        min_epoch_loss = 1000 
        min_epoch_loss_train = min_epoch_loss 
        update_step = 4
        evaluate_step = max(1, int(len(train_data) / 2))

        for ep in range(self.nums_of_epochs): 
            lr_scheduler.step() 
            ep_loss_train = []
            cnt = 0
            ep_acc_train = [] 
            
            for batch in tqdm(train_data):
                batch_loss, batch_visited_paths, accs = self.forward_per_batch(batch)
                self.batch_loss = self.batch_loss / update_step
                self.batch_loss.backward()
                
                # Sync gradients for both models
                sync_grads(self.encoder)
                sync_grads(self.gmodel)
                
                cnt +=1  
                
                if cnt % update_step == 0:
                    # Clip gradients for both models
                    parameters = list(self.encoder.parameters()) + list(self.gmodel.parameters())
                    torch.nn.utils.clip_grad_norm_(parameters, 3.0)
                    
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.batch_loss = 0 

                ep_loss_train.append(batch_loss)
                ep_acc_train.append(accs)

                if cnt % self.print_step == 0 and MPI.COMM_WORLD.Get_rank() == 0:
                    step_loss = np.mean(ep_loss_train)
                    step_acc = np.mean(ep_acc_train)
                    logger.info(f"EPOCH {ep} Training Step {cnt} Loss: {step_loss:.4f} Acc: {step_acc:.4f}")  

                if cnt % evaluate_step == 0 and MPI.COMM_WORLD.Get_rank() == 0:
                    this_ep_loss_dev, this_ep_acc_dev, dev_label_idx, visited_paths_dev = self.validate(dev_data)
                    logger.info(f"STEP {cnt} VAL Loss: {this_ep_loss_dev:.4f} VAL Acc: {this_ep_acc_dev:.4f}")
                    
                    if this_ep_loss_dev < min_epoch_loss:
                        min_epoch_loss = this_ep_loss_dev
                        if self.save_model_path:
                            torch.save(self.gmodel.state_dict(), self.save_model_path)
                            torch.save(self.encoder.state_dict(), self.save_model_path[:self.save_model_path.rfind("/")]+"/encoder.pth")
                            with open(self.save_cui_embedding_path,'wb') as outf:
                                pickle.dump(self.gmodel.n_encoder.data, outf) 
                            # Save dev outputs in the required format
                            dev_output_path = self.save_model_path[:self.save_model_path.rfind("/")]+"/dev_output.json"
                            dev_output_data = {}
                            for key in visited_paths_dev.keys():
                                dev_output_data[key] = list(visited_paths_dev[key].values())
                            with open(dev_output_path,"w") as outf:
                                json.dump(dev_output_data, outf, indent=2)

            if MPI.COMM_WORLD.Get_rank() == 0:
                logger.info(f'epoch={ep}, learning rate={self.optimizer.state_dict()["param_groups"][0]["lr"]:.5f}')
                this_ep_loss_train = np.mean(ep_loss_train)
                this_ep_loss_dev, this_ep_acc_dev, dev_label_idx, visited_paths_dev = self.validate(dev_data)

                if this_ep_loss_dev < min_epoch_loss:
                    min_epoch_loss = this_ep_loss_dev
                    torch.save(self.gmodel.state_dict(), self.save_model_path)
                    with open(self.save_cui_embedding_path,'wb') as outf:
                        pickle.dump(self.gmodel.n_encoder.data, outf) 
                        torch.save(self.encoder.state_dict(), self.save_model_path[:self.save_model_path.rfind("/")]+"/encoder.pth")
                    # Save dev outputs in the required format
                    dev_output_path = self.save_model_path[:self.save_model_path.rfind("/")]+"/dev_output.json"
                    dev_output_data = {}
                    for key in visited_paths_dev.keys():
                        dev_output_data[key] = list(visited_paths_dev[key].values())
                    with open(dev_output_path,"w") as outf:
                        json.dump(dev_output_data, outf, indent=2)

                all_epoch_loss.append(this_ep_loss_dev)
                logger.info(f"Epoch {ep} Training loss {this_ep_loss_train:.4f} Val Loss {this_ep_loss_dev:.4f} Val Acc {this_ep_acc_dev*100:.4f}") 

        # Generate train_output.json after training completes
        if MPI.COMM_WORLD.Get_rank() == 0:
            logger.info("Generating training outputs...")
            # Load the best model for final output generation
            if os.path.exists(self.save_model_path):
                self.gmodel.load_state_dict(torch.load(self.save_model_path))
                self.encoder.load_state_dict(torch.load(self.save_model_path[:self.save_model_path.rfind("/")]+"/encoder.pth"))
                logger.info("Loaded best model for training output generation")
            
            # Create training dataset and loader
            train_dataset = PretrainData(
                "E:/DLprob/Medical_Concepts_Extraction/train_medical_concepts.json", 
                self.tokenizer, 
                self.cui_vocab, 
                split='train',
                intermediate=args.intermediate,
                cui_flag=True,
                oracle=False
            )
            train_loader = DataLoader(
                train_dataset,
                collate_fn=collate_fn, 
                batch_size=1, 
                shuffle=False
            )
            
            # Generate training outputs in the required format
            train_output_path = self.save_model_path[:self.save_model_path.rfind("/")] + "/train_output.json"
            train_labels, train_paths = self.generate_outputs(train_loader, train_output_path)
            logger.info(f"Training outputs saved to {train_output_path}")

# ==================== TEST FUNCTION ====================
def test_model():
    """Function to test the model with the provided test setup"""
    # Test configuration
    nums_of_hops = 2
    top_n = 6
    gnn_update = True
    intermediate = False
    batch_size = 1 
    cui_flag = True
    path_encoder_type = "MLP" 
    oracle = False  # if it is an oracle experiment

    pretrain_vocab_embedding = os.path.join(DOWNLOADS_PATH, "GraphModel_SNOMED_CUI_Embedding.pkl") 
    distance_metric = "Cosine"
    
    # Update paths to use DOWNLOADS_PATH
    cui_aui_mappings = pickle.load(open(CUI_AUI_MAPPING_PATH, "rb")) 
    g = pickle.load(open(SNOMED_GRAPH_PATH, "rb"))
    
    # Process edge labels for all_edge_mappings
    edge_labels = []
    for edges in list(g.edges()):
        edge_label = g.get_edge_data(*edges)['label']
        edge_labels.append(edge_label)
    all_edge_mappings = {k: v for v, k in enumerate(sorted(list(set(edge_labels))))}
    
    # Create cui_vocab from graph nodes
    node_labels = list(g.nodes())
    cui_vocab = {k: v for v, k in enumerate(set(node_labels))} 

    # Change input data path and output data name 
    data_path = "E:/DLprob/Medical_Concepts_Extraction/test_medical_concepts.json"  # Updated path
    output_name = "Summ_test_notes_output"  # Train: Summ_train_notes_output, Dev: Summ_dev_notes_output, Test: Summ_test_notes_output  

    trainer = Trainer(
        tokenizer, 
        model, 
        g, 
        pretrain_vocab_embedding, 
        768, 
        3, 
        all_edge_mappings, 
        cui_aui_mappings, 
        cui_vocab, 
        nums_of_hops, 
        top_n, 
        torch.device('cuda'), 
        1,
        1e-4, 
        intermediate=intermediate,
        cui_flag=cui_flag, 
        gnn_update=True, 
        path_encoder_type=path_encoder_type,
        distance_metric=distance_metric,
        prune_thsh=0.8
    )

    trainer.to(torch.device('cuda'))

    # Load pre-trained model if available
    pretrained_model_path = "MIMIC_Models/k2_N8_H3_CL_V4_CosinewBERT_TRATTN_Stack_Flat_Oracle24-04-23-14/"
    if os.path.exists(pretrained_model_path + "gmodel.pth"):
        trainer.gmodel.load_state_dict(torch.load(pretrained_model_path + "gmodel.pth"))
        trainer.encoder.load_state_dict(torch.load(pretrained_model_path + "encoder.pth"))
        print(f"Loading previous checkpoints from {pretrained_model_path}")

    # Create test dataset and loader
    dataset = TestSet(data_path, tokenizer, cui_vocab, intermediate=False, k=2, oracle=oracle)
    loader = DataLoader(dataset, collate_fn=collate_fn, batch_size=1, shuffle=False) 

    trainer.mode = "test"
    dev_label_idx, visited_paths_dev = trainer.validate(loader)
    
    # Save results in the required format
    output_path = pretrained_model_path + output_name + str(oracle) + "_K_" + str(nums_of_hops) + "_N_" + str(top_n) + "_stackgnn.json"
    
    # Format output in the required format
    output_data = {}
    for key in visited_paths_dev.keys():
        output_data[key] = list(visited_paths_dev[key].values())
    
    with open(output_path, "w") as outf:
        json.dump(output_data, outf, indent=2)
    
    print(f"Test results saved to {output_path}")

# ==================== MAIN ====================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="SNOMED KG CONTRASTIVE LEARNING + Pruning Diagnosis Generation Config")
    parser.add_argument('--lr', dest="lr", type=float, default=1e-5)
    parser.add_argument('--max_k', dest="nums_of_hops", type=int, default=2)
    parser.add_argument('--top_n', dest="top_n", type=int, default=8)
    parser.add_argument('--device', dest="device", type=str, default="cuda")
    parser.add_argument('--epoch', dest="epoch", type=int, default=5)
    parser.add_argument('--gnn_update', dest="gnn_update", action='store_true', help="Enable GNN updates")
    parser.add_argument('--gnn_type', dest="gnn_type", type=str, default='Stack')
    parser.add_argument('--train_data', dest="train_data", type=str, default="E:/DLprob/Medical_Concepts_Extraction/train_medical_concepts.json")
    parser.add_argument('--dev_data', dest="dev_data", type=str, default="E:/DLprob/Medical_Concepts_Extraction/test_medical_concepts.json")
    parser.add_argument('--test_data', dest="test_data", type=str, default="E:/DLprob/Medical_Concepts_Extraction/test_medical_concepts.json")
    parser.add_argument('--intermediate', dest="intermediate", action='store_true', help="Compute intermediate loss")
    parser.add_argument('--output_path', dest="output_path",type=str, default="MIMIC_Models/")
    parser.add_argument('--nums_of_head', dest="nums_of_head", type=int, default=3)
    parser.add_argument('--batch_size', dest="batch_size", type=int, default=1)
    parser.add_argument('--path_encoder_type', dest="path_encoder_type", type=str, default="MLP")
    parser.add_argument('--oracle', dest="oracle", action='store_true', help="Use oracle starting nodes") 
    parser.add_argument('--pretrain_model_path', dest="pretrain_model_path",type=str, default=None)
    parser.add_argument('--pretrain_vocab_embedding', dest="pretrain_vocab_embedding", type=str, 
                        default=os.path.join(DOWNLOADS_PATH, "GraphModel_SNOMED_CUI_Embedding.pkl"))
    parser.add_argument('--distance_metric', dest="distance_metric", type=str, default="Cosine")
    parser.add_argument('--prune_threshold', dest="prune_threshold", type=float, default=0.8)
    parser.add_argument('--test', dest="test", action='store_true', help="Run in test mode")

    # Handle Jupyter kernel arguments
    args, unknown = parser.parse_known_args()

    # If test flag is set, run test function
    if args.test:
        test_model()
    else:
        # Original training code
        # Load datasets
        cui_aui_mappings = pickle.load(open(CUI_AUI_MAPPING_PATH, "rb")) 
        g = pickle.load(open(SNOMED_GRAPH_PATH, "rb"))
        
        # Process edge labels
        edge_labels = []
        for edges in list(g.edges()):
            edge_label = g.get_edge_data(*edges)['label']
            edge_labels.append(edge_label)

        all_edge_mappings = {k: v for v, k in enumerate(sorted(list(set(edge_labels))))}
        node_labels = list(g.nodes())

        exp_name = "k"+str(args.nums_of_hops)+"_N"+str(args.top_n)+"_H"+str(args.nums_of_head)+"_CL"+"V4_"+args.distance_metric+"wBERT"
        
        if args.gnn_type == "Stack":
            exp_name += "_stack"

        if args.path_encoder_type == "Transformer":
            exp_name += "_TR"

        if args.oracle:
            exp_name += "_Oracle"

        exp_prefix = datetime.datetime.now().strftime('%d-%m-%y-%H-%M') 
        finetune_path = args.output_path + exp_name + "-".join(exp_prefix.split("-")[:4]) + "/"

        if not os.path.isdir(finetune_path):
            os.makedirs(finetune_path)

        save_model_path = finetune_path + "gmodel.pth"
        save_embedding_path = finetune_path + "node_embedding.pth" 

        logging.basicConfig(filename=finetune_path+"train.log", level=logging.INFO)
        logger.info(f"GRAPH CL V4 TRAINER CREATED: {datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
        logger.info(f"ARGPASE: {args}") 
        logger.info("V4: 1. Compute intermediate loss on each iteration \n2. Change workflow of Graph Representation and Graph Reasoner \n3. Save sapbert checkpoints")

        cui_vocab = {k: v for v, k in enumerate(set(node_labels))} 
        
        trainer = Trainer(
            tokenizer, 
            model, 
            g, 
            args.pretrain_vocab_embedding, 
            768, 
            args.nums_of_head, 
            all_edge_mappings, 
            cui_aui_mappings, 
            cui_vocab, 
            args.nums_of_hops, 
            args.top_n, 
            torch.device(args.device), 
            args.epoch,
            args.lr, 
            intermediate=args.intermediate,
            save_model_path=save_model_path,
            save_cui_embedding_path=save_embedding_path,
            cui_flag=True, 
            gnn_update=args.gnn_update, 
            path_encoder_type=args.path_encoder_type,
            distance_metric=args.distance_metric,
            prune_thsh=args.prune_threshold
        )

        trainer.to(torch.device(args.device))

        if args.pretrain_model_path:
            trainer.gmodel.load_state_dict(torch.load(args.pretrain_model_path)) 
            logger.info(f"Loading previous checkpoints from {args.pretrain_model_path}")

        trainer.create_optimizers()
        lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=3, gamma=0.6)

        # Use the medical concepts dataset for training
        train_dataset = PretrainData(
            args.train_data, 
            tokenizer, 
            cui_vocab, 
            split='train',
            intermediate=args.intermediate,
            cui_flag=True,
            oracle=False
        )
        
        train_loader = DataLoader(
            train_dataset,
            collate_fn=collate_fn, 
            batch_size=args.batch_size, 
            shuffle=True, 
            num_workers=2, 
            pin_memory=True
        ) 
        
        val_dataset = PretrainData(
            args.train_data,  # Use the same file but with dev split
            tokenizer, 
            cui_vocab, 
            split='dev',
            intermediate=args.intermediate,
            cui_flag=True,
            oracle=False
        )
        
        val_loader = DataLoader(
            val_dataset,
            collate_fn=collate_fn, 
            batch_size=1, 
            shuffle=False
        ) 
        
        logger.info(f"TRAINING DATA PATH {args.train_data}, DEV DATA PATH {args.train_data} (with 90/10 split)")
        trainer.train_model(train_loader, val_loader, lr_scheduler)
        
        # After training, automatically run testing
        if MPI.COMM_WORLD.Get_rank() == 0:
            logger.info("Training completed. Starting testing...")
            
            # Load the best model
            if os.path.exists(save_model_path):
                trainer.gmodel.load_state_dict(torch.load(save_model_path))
                trainer.encoder.load_state_dict(torch.load(finetune_path + "encoder.pth"))
                logger.info("Loaded best model for testing")
            
            # Create test dataset and loader
            test_dataset = TestSet(
                args.test_data,
                tokenizer, 
                cui_vocab, 
                intermediate=args.intermediate,
                cui_flag=True,
                oracle=False
            )
            test_loader = DataLoader(
                test_dataset,
                collate_fn=collate_fn, 
                batch_size=1, 
                shuffle=False
            )
            
            # Run testing
            trainer.mode = "test"
            test_loss, test_acc, test_labels, test_paths = trainer.validate(test_loader)
            logger.info(f"TEST RESULTS - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
            
            # Save test results in the required format
            test_output_path = finetune_path + "test_output.json"
            
            # Format output in the required format
            test_output_data = {}
            for key in test_paths.keys():
                test_output_data[key] = list(test_paths[key].values())
            
            with open(test_output_path, "w") as f:
                json.dump(test_output_data, f, indent=2)
            logger.info(f"Test results saved to {test_output_path}")

            # Generate train_output.json
            logger.info("Generating training outputs...")
            train_output_path = finetune_path + "train_output.json"
            train_labels, train_paths = trainer.generate_outputs(train_loader, train_output_path)
            logger.info(f"Training outputs saved to {train_output_path}")