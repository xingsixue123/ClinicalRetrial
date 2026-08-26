"""
admet_encoder.py - Clean encoder classes only (SPEED OPTIMIZED & ALIGNED)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

torch.manual_seed(0)
np.random.seed(0)


# ============================================================================
# Utility Functions
# ============================================================================

def create_var(tensor, requires_grad=None):
    if requires_grad is None:
        return torch.autograd.Variable(tensor)
    else:
        return torch.autograd.Variable(tensor, requires_grad=requires_grad)

def index_select_ND(source, dim, index):
    index_size = index.size()
    suffix_dim = source.size()[1:]
    final_size = index_size + suffix_dim
    target = source.index_select(dim, index.view(-1))
    return target.view(final_size)

# Cache RDKit mol objects for repeated SMILES
@lru_cache(maxsize=10000)
def get_mol_cached(smiles):
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: 
            return None
        Chem.Kekulize(mol)
        return mol
    except:
        return None

def get_mol(smiles):
    return get_mol_cached(smiles)

ELEM_LIST = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'Al', 'I', 'B', 'K', 'Se', 'Zn', 'H', 'Cu', 'Mn', 'unknown']
ATOM_FDIM = len(ELEM_LIST) + 6 + 5 + 4 + 1
BOND_FDIM = 5 + 6
MAX_NB = 6

def onek_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

def atom_features(atom):
    return torch.Tensor(onek_encoding_unk(atom.GetSymbol(), ELEM_LIST) 
            + onek_encoding_unk(atom.GetDegree(), [0,1,2,3,4,5]) 
            + onek_encoding_unk(atom.GetFormalCharge(), [-1,-2,1,2,0])
            + onek_encoding_unk(int(atom.GetChiralTag()), [0,1,2,3])
            + [atom.GetIsAromatic()])

def bond_features(bond):
    from rdkit import Chem
    bt = bond.GetBondType()
    stereo = int(bond.GetStereo())
    fbond = [bt == Chem.rdchem.BondType.SINGLE, bt == Chem.rdchem.BondType.DOUBLE, bt == Chem.rdchem.BondType.TRIPLE, bt == Chem.rdchem.BondType.AROMATIC, bond.IsInRing()]
    fstereo = onek_encoding_unk(stereo, [0,1,2,3,4,5])
    return torch.Tensor(fbond + fstereo)

def smiles2mpnnfeature(smiles):
    padding = torch.zeros(ATOM_FDIM + BOND_FDIM)
    fatoms, fbonds = [], [padding] 
    in_bonds, all_bonds = [], [(-1,-1)] 
    mol = get_mol(smiles)
    if mol is not None:
        n_atoms = mol.GetNumAtoms()
        for atom in mol.GetAtoms():
            fatoms.append(atom_features(atom))
            in_bonds.append([])

        for bond in mol.GetBonds():
            a1 = bond.GetBeginAtom()
            a2 = bond.GetEndAtom()
            x = a1.GetIdx() 
            y = a2.GetIdx()

            b = len(all_bonds)
            all_bonds.append((x,y))
            fbonds.append(torch.cat([fatoms[x], bond_features(bond)], 0))
            in_bonds[y].append(b)

            b = len(all_bonds)
            all_bonds.append((y,x))
            fbonds.append(torch.cat([fatoms[y], bond_features(bond)], 0))
            in_bonds[x].append(b)

        total_bonds = len(all_bonds)
        fatoms = torch.stack(fatoms, 0) 
        fbonds = torch.stack(fbonds, 0) 
        agraph = torch.zeros(n_atoms, MAX_NB).long()
        bgraph = torch.zeros(total_bonds, MAX_NB).long()
        for a in range(n_atoms):
            for i, b in enumerate(in_bonds[a]):
                agraph[a,i] = b

        for b1 in range(1, total_bonds):
            x, y = all_bonds[b1]
            for i, b2 in enumerate(in_bonds[x]):
                if all_bonds[b2][0] != y:
                    bgraph[b1,i] = b2
    else: 
        fatoms = torch.zeros(0, 39)
        fbonds = torch.zeros(0, 50)
        agraph = torch.zeros(0, 6)
        bgraph = torch.zeros(0, 6)
    Natom, Nbond = fatoms.shape[0], fbonds.shape[0]
    shape_tensor = torch.Tensor([Natom, Nbond]).view(1, -1)
    return [fatoms.float(), fbonds.float(), agraph.float(), bgraph.float(), shape_tensor]


# OPTIMIZED: Parallel feature extraction
def smiles_list_to_features_parallel(smiles_lst, num_workers=4):
    """Extract features for multiple SMILES in parallel"""
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        features = list(executor.map(smiles2mpnnfeature, smiles_lst))
    return features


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


class MPNN(nn.Module):
    def __init__(self, mpnn_hidden_size, mpnn_depth, device):
        super(MPNN, self).__init__()
        self.mpnn_hidden_size = mpnn_hidden_size
        self.mpnn_depth = mpnn_depth 

        self.W_i = nn.Linear(ATOM_FDIM + BOND_FDIM, self.mpnn_hidden_size, bias=False)
        self.W_h = nn.Linear(self.mpnn_hidden_size, self.mpnn_hidden_size, bias=False)
        self.W_o = nn.Linear(ATOM_FDIM + self.mpnn_hidden_size, self.mpnn_hidden_size)

        self.device = device
        self.to(self.device)

    @property
    def embedding_size(self):
        return self.mpnn_hidden_size 

    def feature_forward(self, feature):
        """OPTIMIZED: Move all to device at once, then slice"""
        fatoms, fbonds, agraph, bgraph, atoms_bonds = feature
        
        # Move ALL data to device ONCE
        fatoms = fatoms.to(self.device)
        fbonds = fbonds.to(self.device)
        agraph = agraph.long().to(self.device)
        bgraph = bgraph.long().to(self.device)
        atoms_bonds = atoms_bonds.long()
        
        batch_size = atoms_bonds.shape[0]
        N_atoms, N_bonds = 0, 0 
        embeddings = []
        
        for i in range(batch_size):
            n_a = atoms_bonds[i,0].item()
            n_b = atoms_bonds[i,1].item()
            if n_a == 0:
                embed = torch.zeros(1, self.mpnn_hidden_size, device=self.device)
                embeddings.append(embed)
                continue 
            
            # Slice (already on device - no transfer!)
            sub_fatoms = fatoms[N_atoms:N_atoms+n_a,:]
            sub_fbonds = fbonds[N_bonds:N_bonds+n_b,:]
            sub_agraph = agraph[N_atoms:N_atoms+n_a,:]
            sub_bgraph = bgraph[N_bonds:N_bonds+n_b,:]
            
            embed = self.single_feature_forward(sub_fatoms, sub_fbonds, sub_agraph, sub_bgraph)
            embeddings.append(embed)
            N_atoms += n_a
            N_bonds += n_b
        
        if len(embeddings) == 0:
            return None 
        else:
            return torch.cat(embeddings, 0)

    def single_feature_forward(self, fatoms, fbonds, agraph, bgraph):
        """OPTIMIZED: Assume inputs already on device"""
        if fatoms.shape[0] == 0:
            return torch.zeros(1, self.mpnn_hidden_size, device=self.device)
        
        agraph = agraph.long()
        bgraph = bgraph.long()

        binput = self.W_i(fbonds)
        message = F.relu(binput)
        for i in range(self.mpnn_depth - 1):
            nei_message = index_select_ND(message, 0, bgraph)
            nei_message = nei_message.sum(dim=1)
            nei_message = self.W_h(nei_message)
            message = F.relu(binput + nei_message)

        nei_message = index_select_ND(message, 0, agraph)
        nei_message = nei_message.sum(dim=1)
        ainput = torch.cat([fatoms, nei_message], dim=1)
        atom_hiddens = F.relu(self.W_o(ainput))
        return torch.mean(atom_hiddens, 0).view(1, -1)

    def forward_single_smiles(self, smiles):
        """Forward single SMILES"""
        fatoms, fbonds, agraph, bgraph, _ = smiles2mpnnfeature(smiles)
        
        # Move to device once
        fatoms = fatoms.to(self.device)
        fbonds = fbonds.to(self.device)
        agraph = agraph.to(self.device)
        bgraph = bgraph.to(self.device)
        
        embed = self.single_feature_forward(fatoms, fbonds, agraph, bgraph).view(1, -1)
        return embed 

    def forward_smiles_lst(self, smiles_lst):
        """OPTIMIZED: Parallel feature extraction + batched processing"""
        if len(smiles_lst) == 1:
            return self.forward_single_smiles(smiles_lst[0])
        
        # Extract features in parallel (CPU-bound operation)
        features = smiles_list_to_features_parallel(smiles_lst, num_workers=4)
        
        # Batch process
        embeddings = []
        for feature_list in features:
            fatoms, fbonds, agraph, bgraph, _ = feature_list
            
            # Move to device
            fatoms = fatoms.to(self.device)
            fbonds = fbonds.to(self.device)
            agraph = agraph.to(self.device)
            bgraph = bgraph.to(self.device)
            
            embed = self.single_feature_forward(fatoms, fbonds, agraph, bgraph)
            embeddings.append(embed)
        
        return torch.cat(embeddings, 0)

    def forward_smiles_lst_average(self, smiles_lst): 
        """Forward and average multiple SMILES"""
        embed_all = self.forward_smiles_lst(smiles_lst)
        embed_avg = torch.mean(embed_all, 0).view(1, -1)
        return embed_avg

    def forward_smiles_lst_lst(self, smiles_lst_lst): 
        """OPTIMIZED: Flatten, batch process, then reshape"""
        if not smiles_lst_lst:
            return torch.zeros(0, self.mpnn_hidden_size, device=self.device)
        
        # Flatten all SMILES
        all_smiles = []
        group_sizes = []
        for smiles_group in smiles_lst_lst:
            all_smiles.extend(smiles_group)
            group_sizes.append(len(smiles_group))
        
        # Process all at once
        if not all_smiles:
            return torch.zeros(len(smiles_lst_lst), self.mpnn_hidden_size, device=self.device)
        
        all_embeds = self.forward_smiles_lst(all_smiles)
        
        # Split back into groups and average
        embeddings = []
        start_idx = 0
        for size in group_sizes:
            if size == 0:
                embeddings.append(torch.zeros(1, self.mpnn_hidden_size, device=self.device))
            else:
                group_embeds = all_embeds[start_idx:start_idx+size]
                avg_embed = torch.mean(group_embeds, 0, keepdim=True)
                embeddings.append(avg_embed)
                start_idx += size
        
        return torch.cat(embeddings, 0)


class ADMET_Encoder(nn.Module):
    def __init__(self, mpnn_hidden_size, global_embed_size, highway_num, device):
        super(ADMET_Encoder, self).__init__()
        
        self.mpnn_hidden_size = mpnn_hidden_size
        self.global_embed_size = global_embed_size
        self.highway_num = highway_num
        self.device = device
        
        self.admet_branches = nn.ModuleList()
        for i in range(5):
            admet_fc = nn.Linear(mpnn_hidden_size, global_embed_size)
            admet_highway = Highway(global_embed_size, highway_num)
            self.admet_branches.append(nn.ModuleList([admet_fc, admet_highway]))
        
        self.pk_fc = nn.Linear(global_embed_size * 5, global_embed_size)
        self.pk_highway = Highway(global_embed_size, highway_num)
        
        self.f = F.relu
        self.to(device)
    
    @property
    def embedding_size(self):
        return self.global_embed_size
    
    def forward(self, molecule_embed):
        admet_embeddings = []
        for idx in range(5):
            x = self.admet_branches[idx][0](molecule_embed)
            x = self.f(x)
            x = self.admet_branches[idx][1](x)
            x = self.f(x)
            admet_embeddings.append(x)
        
        pk_input = torch.cat(admet_embeddings, dim=1)
        pk_embed = self.pk_fc(pk_input)
        pk_embed = self.f(pk_embed)
        pk_embed = self.pk_highway(pk_embed)
        pk_embed = self.f(pk_embed)
        
        return pk_embed


class SMILES_to_ADMET_Encoder(nn.Module):
    """Complete SMILES to ADMET embedding pipeline"""
    def __init__(self, mpnn_hidden_size, mpnn_depth, global_embed_size, highway_num, device):
        super(SMILES_to_ADMET_Encoder, self).__init__()
        
        self.device = device
        self.mpnn_encoder = MPNN(mpnn_hidden_size=mpnn_hidden_size, mpnn_depth=mpnn_depth, device=device)
        self.admet_encoder = ADMET_Encoder(mpnn_hidden_size=mpnn_hidden_size, 
                                          global_embed_size=global_embed_size,
                                          highway_num=highway_num, 
                                          device=device)
        self.to(device)
    
    @property
    def embedding_size(self):
        return self.admet_encoder.embedding_size
    
    def forward_smiles_lst_lst(self, smiles_lst_lst):
        """Forward pass: SMILES lists -> MPNN -> ADMET -> embeddings"""
        molecule_embed = self.mpnn_encoder.forward_smiles_lst_lst(smiles_lst_lst)
        admet_embed = self.admet_encoder(molecule_embed)
        return admet_embed
    
    def save(self, save_path):
        """Save complete encoder state"""
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        torch.save({
            'mpnn_state_dict': self.mpnn_encoder.state_dict(),
            'admet_state_dict': self.admet_encoder.state_dict(),
            'config': {
                'mpnn_hidden_size': self.mpnn_encoder.mpnn_hidden_size,
                'mpnn_depth': self.mpnn_encoder.mpnn_depth,
                'global_embed_size': self.admet_encoder.global_embed_size,
                'highway_num': self.admet_encoder.highway_num
            }
        }, save_path)
        print(f"✅ ADMET encoder saved to {save_path}")
    
    @staticmethod
    def load(load_path, device='cuda'):
        """Load complete encoder state - NO extra config needed!"""
        checkpoint = torch.load(load_path, map_location=device)
        config = checkpoint['config']
        
        model = SMILES_to_ADMET_Encoder(
            mpnn_hidden_size=config['mpnn_hidden_size'],
            mpnn_depth=config['mpnn_depth'],
            global_embed_size=config['global_embed_size'],
            highway_num=config['highway_num'],
            device=device
        )
        
        model.mpnn_encoder.load_state_dict(checkpoint['mpnn_state_dict'])
        model.admet_encoder.load_state_dict(checkpoint['admet_state_dict'])
        model.eval()
        
        print(f"✅ ADMET encoder loaded from {load_path}")
        return model


# ============================================================================
# Dataset and Collate Function
# ============================================================================

class ADMET_Dataset(Dataset):
    def __init__(self, txt_file):
        self.data = []
        with open(txt_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) == 2:
                    smiles, label = parts
                    self.data.append((smiles, int(label)))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        smiles, label = self.data[idx]
        return smiles, label


def admet_collate_fn(batch):
    smiles_lst = [item[0] for item in batch]
    labels = torch.FloatTensor([item[1] for item in batch])
    return smiles_lst, labels