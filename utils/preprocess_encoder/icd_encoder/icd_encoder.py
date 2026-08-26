"""
icd_encoder.py - ICD Code Encoder using GRAM (Graph-based Attention Model)
OPTIMIZED FOR SPEED - Batched forward passes
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from functools import reduce
import os

torch.manual_seed(0)


# ============================================================================
# Utility Functions
# ============================================================================

def find_ancestors_simple(icdcode):
    """Find ancestors for ICD-10 code (e.g., C67.5 → C67 → C6 → C)"""
    ancestors = []
    code = icdcode[:]
    
    while len(code) > 1:
        code = code[:-1]
        if code and code[-1] == '.':
            code = code[:-1]
        if len(code) >= 1:
            ancestors.append(code)
    
    return ancestors


def build_icdcode2ancestor_dict_from_list(all_icd_codes):
    """Build ancestor dictionary for all ICD codes"""
    icdcode2ancestor = {}
    
    for code in all_icd_codes:
        if code == 'None' or code == '':
            continue
        ancestors = find_ancestors_simple(code)
        icdcode2ancestor[code] = ancestors
    
    return icdcode2ancestor


def collect_all_codes_and_ancestors(icdcode2ancestor):
    """Collect all codes including ancestors for vocabulary"""
    all_codes = set(icdcode2ancestor.keys())
    
    ancestor_lists = list(icdcode2ancestor.values())
    if ancestor_lists:
        all_ancestors = set(reduce(lambda x, y: x + y, ancestor_lists))
        all_codes = all_codes.union(all_ancestors)
    
    return all_codes


# ============================================================================
# Neural Network Modules
# ============================================================================

class Highway(nn.Module):
    def __init__(self, size, num_layers):
        super(Highway, self).__init__()
        self.num_layers = num_layers
        self.nonlinear = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])
        self.linear = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])
        self.gate = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])
        self.f = F.relu

    def forward(self, x):
        for layer in range(self.num_layers):
            gate = torch.sigmoid(self.gate[layer](x))
            nonlinear = self.f(self.nonlinear[layer](x))
            linear = self.linear[layer](x)
            x = gate * nonlinear + (1 - gate) * linear
        return x


class GRAM(nn.Module):
    """
    GRAM: Graph-based Attention Model for ICD codes
    Uses hierarchical ICD structure with attention mechanism
    OPTIMIZED: Batched forward passes for speed
    """
    
    def __init__(self, embedding_dim, icdcode2ancestor, device='cuda'):
        super(GRAM, self).__init__()
        
        self.icdcode2ancestor = icdcode2ancestor
        self.embedding_dim = embedding_dim
        self.device = device
        
        # Build vocabulary
        self.all_code_lst = list(collect_all_codes_and_ancestors(icdcode2ancestor))
        self.code_num = len(self.all_code_lst)
        self.maxlength = 5
        
        # Code <-> Index mappings
        self.code2index = {code: idx for idx, code in enumerate(self.all_code_lst)}
        self.index2code = {idx: code for idx, code in enumerate(self.all_code_lst)}
        
        # Pre-compute padding and mask matrices
        self.padding_matrix = torch.zeros(self.code_num, self.maxlength).long()
        self.mask_matrix = torch.zeros(self.code_num, self.maxlength)
        
        for idx in range(self.code_num):
            code = self.index2code[idx]
            ancestor_code_lst = self.icdcode2ancestor.get(code, [])
            
            ancestor_idx_lst = [idx] + [self.code2index[c] for c in ancestor_code_lst 
                                        if c in self.code2index]
            ancestor_idx_lst = ancestor_idx_lst[:self.maxlength]
            
            ancestor_mask_lst = [1] * len(ancestor_idx_lst) + \
                               [0] * (self.maxlength - len(ancestor_idx_lst))
            
            ancestor_idx_lst = ancestor_idx_lst + \
                              [0] * (self.maxlength - len(ancestor_idx_lst))
            
            self.padding_matrix[idx, :] = torch.LongTensor(ancestor_idx_lst)
            self.mask_matrix[idx, :] = torch.FloatTensor(ancestor_mask_lst)
        
        # Learnable parameters
        self.embedding = nn.Embedding(self.code_num, self.embedding_dim)
        self.attention_model = nn.Linear(2 * embedding_dim, 1)
        
        # Move to device
        self.to(device)
        # CRITICAL: Keep matrices on GPU for speed
        self.padding_matrix = self.padding_matrix.to(device)
        self.mask_matrix = self.mask_matrix.to(device)
    
    @property
    def embedding_size(self):
        return self.embedding_dim
    
    def forward_code_lst(self, code_lst):
        """
        OPTIMIZED: Forward for list of ICD codes (batched processing)
        
        Args:
            code_lst: List[str] - List of ICD codes
        Returns:
            torch.Tensor [len(code_lst), embedding_dim]
        """
        # Convert codes to indices (filter invalid)
        idx_lst = [self.code2index[code] for code in code_lst 
                   if code in self.code2index]
        
        if not idx_lst:
            return torch.zeros(1, self.embedding_dim).to(self.device)
        
        # Batched lookup (MUCH faster than loop)
        idx_tensor = torch.LongTensor(idx_lst).to(self.device)
        ancestor_mat = self.padding_matrix[idx_tensor, :]  # [batch, maxlength]
        mask_mat = self.mask_matrix[idx_tensor, :]  # [batch, maxlength]
        
        # Embed ancestors
        embeded = self.embedding(ancestor_mat)  # [batch, maxlength, embed_dim]
        
        # Current code embeddings
        current_vec = self.embedding(idx_tensor)  # [batch, embed_dim]
        current_vec = current_vec.unsqueeze(1).expand(-1, self.maxlength, -1)  # [batch, maxlength, embed_dim]
        
        # Attention computation (all batched)
        attention_input = torch.cat([embeded, current_vec], dim=2)  # [batch, maxlength, 2*embed_dim]
        attention_weight = self.attention_model(attention_input).squeeze(-1)  # [batch, maxlength]
        attention_weight = torch.exp(attention_weight)
        
        # Masked attention
        attention_output = attention_weight * mask_mat
        attention_output = attention_output / (torch.sum(attention_output, dim=1, keepdim=True) + 1e-10)
        attention_output = attention_output.unsqueeze(-1)  # [batch, maxlength, 1]
        
        # Weighted sum
        output = embeded * attention_output
        output = torch.sum(output, dim=1)  # [batch, embed_dim]
        
        return output
    
    def forward_code_lst2(self, code_lst_lst):
        """Forward for trial with multiple disease groups"""
        code_lst = reduce(lambda x, y: x + y, code_lst_lst)
        code_embed = self.forward_code_lst(code_lst)
        code_embed = torch.mean(code_embed, dim=0, keepdim=True)
        return code_embed
    
    def forward_code_lst3(self, code_lst_lst_lst):
        """
        Forward for batch of trials (main inference interface)
        
        Input: List[List[List[str]]]
            Batch → Trials → Disease groups → ICD codes
        Output: [batch_size, embedding_dim]
        """
        code_embed_lst = [self.forward_code_lst2(code_lst_lst) 
                         for code_lst_lst in code_lst_lst_lst]
        code_embed = torch.cat(code_embed_lst, dim=0)
        return code_embed
    
    def save(self, save_path):
        """Save encoder state"""
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        torch.save({
            'state_dict': self.state_dict(),
            'config': {
                'embedding_dim': self.embedding_dim,
                'code_num': self.code_num,
                'all_code_lst': self.all_code_lst,
                'code2index': self.code2index,
                'icdcode2ancestor': self.icdcode2ancestor
            }
        }, save_path)
        print(f"ICD encoder saved to {save_path}")
    
    @staticmethod
    def load(load_path, device='cuda'):
        """Load encoder state"""
        checkpoint = torch.load(load_path, map_location=device)
        config = checkpoint['config']
        
        model = GRAM(
            embedding_dim=config['embedding_dim'],
            icdcode2ancestor=config['icdcode2ancestor'],
            device=device
        )
        
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        
        print(f"ICD encoder loaded from {load_path}")
        return model