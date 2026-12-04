import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.readouts import build_readout
from transformers import AutoModel, AutoTokenizer

class chemBERTadataset(Dataset):
    def __init__(self, frame, folder, targets):
        self.frame, self.folder = frame.reindex(columns=["SMILES"]).to_numpy(dtype=str).flatten(), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
    
    def __len__(self):
        return len(self.frame)
    
    def __getitem__(self, i):
        return self.frame[i], torch.tensor(self.y[i])

class chemBERTa(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint)
        self.encoder = AutoModel.from_pretrained(cfg.checkpoint).to(device)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.config.hidden_size, n_targets).to(device)
        
        
    @property
    def device(self):
        return self.encoder.device
    
    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self
    
    def fit_preprocessing(self, train):
        pass
    
    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(chemBERTadataset(frame, self.folder, targets), batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.collate, num_workers=0)
    
    def collate(self, batch):
        smiles = []
        Ys = []
        for smile, y in batch:
            smiles.append(smile)
            Ys.append(y)
        tokens = self.tokenizer(smiles, return_tensors="pt", padding=True, truncation=True)
        return {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"], "y": torch.stack(Ys)}
    
    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups
    
    def forward(self, batch):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        return self.readout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :])