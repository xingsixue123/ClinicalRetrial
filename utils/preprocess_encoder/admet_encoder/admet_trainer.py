"""
admet_train.py - Train ADMET encoder with early stopping (ALIGNED)
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
from copy import deepcopy
import sys


cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)
from admet_encoder.admet_encoder import MPNN, ADMET_Encoder, Highway, ADMET_Dataset, admet_collate_fn

torch.manual_seed(0)
np.random.seed(0)


class TrainableADMET(nn.Sequential):
    """
    Trainable ADMET model with property-specific prediction heads
    Architecture: MPNN -> ADMET_Encoder -> Property-specific highways -> Prediction
    """
    def __init__(self, mpnn_encoder, admet_encoder, num_properties, device, 
                 epoch=20, lr=1e-3, weight_decay=0, patience=3, min_delta=1e-4):
        super(TrainableADMET, self).__init__()
        
        self.mpnn_encoder = mpnn_encoder
        self.admet_encoder = admet_encoder
        self.num_properties = num_properties
        self.embedding_size = self.admet_encoder.embedding_size
        
        # Property-specific prediction heads
        self.highway_nn_lst = nn.ModuleList([
            Highway(size=self.embedding_size, num_layers=2) 
            for i in range(num_properties)
        ])
        
        self.fc_output_lst = nn.ModuleList([
            nn.Linear(self.embedding_size, 1) 
            for i in range(num_properties)
        ])
        
        self.f = nn.functional.relu
        self.loss = nn.BCEWithLogitsLoss()
        
        self.epoch = epoch
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.min_delta = min_delta
        
        self.device = device
        self.to(device)
    
    def forward_smiles_lst_embedding(self, smiles_lst, idx):
        """Forward: SMILES -> MPNN -> ADMET -> Property-specific highway"""
        # Get MPNN embeddings
        molecule_embed = self.mpnn_encoder.forward_smiles_lst(smiles_lst)
        # Pass through ADMET encoder
        admet_embed = self.admet_encoder(molecule_embed)
        # Property-specific highway
        output = self.highway_nn_lst[idx](admet_embed)
        return output
    
    def forward_embedding_to_pred(self, embeded, idx):
        """Forward: embedding -> prediction"""
        return self.fc_output_lst[idx](embeded)
    
    def forward_smiles_lst_pred(self, smiles_lst, idx):
        """Complete forward: SMILES -> prediction"""
        embeded = self.forward_smiles_lst_embedding(smiles_lst, idx)
        fc_output = self.forward_embedding_to_pred(embeded, idx)
        return fc_output
    
    def test(self, dataloader_lst, property_names):
        """Evaluate on all properties"""
        self.eval()
        loss_dict = {}
        
        with torch.no_grad():
            for idx in range(self.num_properties):
                single_loss_lst = []
                for smiles_lst, label_vec in dataloader_lst[idx]:
                    output = self.forward_smiles_lst_pred(smiles_lst, idx).view(-1)
                    loss = self.loss(output, label_vec.to(self.device).float())
                    single_loss_lst.append(loss.item())
                
                avg_loss = np.mean(single_loss_lst) if single_loss_lst else 0.0
                loss_dict[property_names[idx]] = avg_loss
        
        self.train()
        return loss_dict
    
    def train_model(self, train_loader_lst, valid_loader_lst, property_names):
        """Train with early stopping and progress tracking"""
        opt = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        
        # Initial validation
        valid_losses = self.test(valid_loader_lst, property_names)
        best_valid_loss = np.mean(list(valid_losses.values()))
        best_epoch = 0
        patience_counter = 0
        best_model_state = deepcopy(self.state_dict())
        
        print(f"\nInitial Validation Loss: {best_valid_loss:.4f}")
        for prop, loss in valid_losses.items():
            print(f"  {prop}: {loss:.4f}")
        
        print("\n" + "="*70)
        print("Starting Training...")
        print("="*70)
        
        for ep in range(self.epoch):
            self.train()
            
            # Create data iterators
            data_iterator_lst = [iter(train_loader_lst[idx]) for idx in range(self.num_properties)]
            
            # Calculate total batches (use max length across properties)
            max_batches = max(len(loader) for loader in train_loader_lst)
            
            # Training loop with progress bar
            epoch_losses = []
            pbar = tqdm(range(max_batches), desc=f"Epoch {ep+1}/{self.epoch}")
            
            for batch_idx in pbar:
                batch_loss = 0.0
                count = 0
                
                for idx in range(self.num_properties):
                    try:
                        smiles_lst, label_vec = next(data_iterator_lst[idx])
                        output = self.forward_smiles_lst_pred(smiles_lst, idx).view(-1)
                        loss = self.loss(output, label_vec.float().to(self.device))
                        
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        
                        batch_loss += loss.item()
                        count += 1
                    except StopIteration:
                        continue
                
                if count > 0:
                    epoch_losses.append(batch_loss / count)
                    if batch_idx % 10 == 0:
                        pbar.set_postfix({'loss': f'{np.mean(epoch_losses):.4f}'})
            
            # Validation after epoch
            valid_losses = self.test(valid_loader_lst, property_names)
            avg_valid_loss = np.mean(list(valid_losses.values()))
            avg_train_loss = np.mean(epoch_losses) if epoch_losses else 0.0
            
            # Print epoch summary
            print(f"\n{'='*70}")
            print(f"Epoch {ep+1}/{self.epoch} Summary:")
            print(f"  Training Loss: {avg_train_loss:.4f}")
            print(f"  Validation Loss: {avg_valid_loss:.4f}")
            print(f"  Per-property validation:")
            for prop, loss in valid_losses.items():
                print(f"    {prop}: {loss:.4f}")
            
            # Early stopping check
            if avg_valid_loss < best_valid_loss - self.min_delta:
                improvement = best_valid_loss - avg_valid_loss
                print(f"  ✅ New best validation loss! (improved by {improvement:.4f})")
                best_valid_loss = avg_valid_loss
                best_epoch = ep + 1
                patience_counter = 0
                best_model_state = deepcopy(self.state_dict())
            else:
                patience_counter += 1
                print(f"  ⚠️  No improvement (patience: {patience_counter}/{self.patience})")
                
                if patience_counter >= self.patience:
                    print(f"\n{'='*70}")
                    print(f"Early stopping triggered at epoch {ep+1}")
                    print(f"Best validation loss: {best_valid_loss:.4f} at epoch {best_epoch}")
                    print(f"{'='*70}")
                    break
            
            print(f"{'='*70}\n")
        
        # Restore best model
        print(f"Restoring best model from epoch {best_epoch}...")
        self.load_state_dict(best_model_state)
        
        return self


def train_admet_encoder(
    admet_data_dir='admet_cooked',
    properties=['absorption'],
    mpnn_hidden_size=100,
    mpnn_depth=3,
    global_embed_size=100,
    highway_num=2,
    batch_size=64,
    epoch=20,
    lr=1e-3,
    patience=3,
    min_delta=1e-4,
    device='cuda',
    save_path='admet_encoder.pt'
):
    """
    Train ADMET encoder with flexible property selection
    
    Args:
        properties: List of properties to train on
            ['absorption'] - Original config
            ['absorption', 'distribution', 'metabolism', 'excretion', 'toxicity'] - All 5
        mpnn_hidden_size: MPNN hidden layer size
        global_embed_size: ADMET encoder embedding size (output dimension)
        highway_num: Number of highway layers in ADMET encoder
    """
    device = device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Validate properties
    valid_properties = ['absorption', 'distribution', 'metabolism', 'excretion', 'toxicity']
    for prop in properties:
        if prop not in valid_properties:
            raise ValueError(f"Invalid property: {prop}. Must be one of {valid_properties}")
    
    num_properties = len(properties)
    print(f"\nTraining on {num_properties} properties: {properties}")
    
    # Load datasets
    print("\nLoading ADMET datasets...")
    train_loaders = []
    valid_loaders = []
    
    for prop in properties:
        train_file = os.path.join(admet_data_dir, f'{prop}_train.txt')
        valid_file = os.path.join(admet_data_dir, f'{prop}_valid.txt')
        
        if not os.path.exists(train_file):
            raise FileNotFoundError(f"Missing: {train_file}")
        if not os.path.exists(valid_file):
            raise FileNotFoundError(f"Missing: {valid_file}")
        
        train_dataset = ADMET_Dataset(train_file)
        valid_dataset = ADMET_Dataset(valid_file)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size,
            shuffle=True, 
            collate_fn=admet_collate_fn
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=admet_collate_fn
        )
        
        train_loaders.append(train_loader)
        valid_loaders.append(valid_loader)
        
        print(f"  ✅ {prop}: {len(train_dataset)} train, {len(valid_dataset)} valid")
    
    # Initialize MPNN encoder
    print(f"\nInitializing MPNN encoder (hidden={mpnn_hidden_size}, depth={mpnn_depth})...")
    mpnn_encoder = MPNN(
        mpnn_hidden_size=mpnn_hidden_size,
        mpnn_depth=mpnn_depth,
        device=device
    )
    
    # Initialize ADMET encoder
    print(f"Initializing ADMET encoder (global_embed_size={global_embed_size}, highway_num={highway_num})...")
    admet_encoder = ADMET_Encoder(
        mpnn_hidden_size=mpnn_hidden_size,
        global_embed_size=global_embed_size,
        highway_num=highway_num,
        device=device
    )
    
    # Save initial encoder (before training)
    initial_save_path = save_path.replace('.pt', '_initial.pt')
    torch.save({
        'mpnn_state_dict': mpnn_encoder.state_dict(),
        'admet_state_dict': admet_encoder.state_dict(),
        'config': {
            'mpnn_hidden_size': mpnn_hidden_size,
            'mpnn_depth': mpnn_depth,
            'global_embed_size': global_embed_size,
            'highway_num': highway_num,
            'num_properties': num_properties,
            'properties': properties
        }
    }, initial_save_path)
    print(f"  ✅ Initial (random) encoder saved to: {initial_save_path}")
    
    # Initialize trainable ADMET model
    print(f"Initializing trainable model (properties={num_properties})...")
    admet_model = TrainableADMET(
        mpnn_encoder=mpnn_encoder,
        admet_encoder=admet_encoder,
        num_properties=num_properties,
        device=device,
        epoch=epoch,
        lr=lr,
        weight_decay=0,
        patience=patience,
        min_delta=min_delta
    )
    
    # Train
    print(f"\nTraining for up to {epoch} epochs (patience={patience})...")
    admet_model = admet_model.train_model(train_loaders, valid_loaders, properties)
    
    # Save final trained encoder
    print(f"\nSaving trained encoder to {save_path}...")
    torch.save({
        'mpnn_state_dict': admet_model.mpnn_encoder.state_dict(),
        'admet_state_dict': admet_model.admet_encoder.state_dict(),
        'config': {
            'mpnn_hidden_size': mpnn_hidden_size,
            'mpnn_depth': mpnn_depth,
            'global_embed_size': global_embed_size,
            'highway_num': highway_num,
            'num_properties': num_properties,
            'properties': properties
        }
    }, save_path)
    
    print("="*70)
    print("✅ ADMET ENCODER TRAINING COMPLETE!")
    print(f"✅ Initial (random) encoder: {initial_save_path}")
    print(f"✅ Trained encoder: {save_path}")
    print(f"   - Properties trained: {properties}")
    print(f"   - MPNN hidden size: {mpnn_hidden_size}")
    print(f"   - ADMET embedding size: {global_embed_size}")
    print("="*70)
    
    return admet_model


"Example: Train on all 5 properties"
# if __name__ == "__main__":
#     print("="*70)
#     print("ADMET ENCODER PRETRAINING")
#     print("="*70)
    
#     # Example: Train on all 5 properties
#     trained_model = train_admet_encoder(
#         admet_data_dir='admet_cooked',
#         properties=['absorption', 'distribution', 'metabolism', 'excretion', 'toxicity'],
#         #properties=['absorption'],
#         mpnn_hidden_size=100,
#         mpnn_depth=3,
#         global_embed_size=100,
#         highway_num=2,
#         batch_size=64,
#         epoch=100,
#         lr=1e-3,
#         patience=3,
#         min_delta=1e-4,
#         device='cuda',
#         save_path='admet_encoder.pt'
#     )