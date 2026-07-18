# model.py
# Unified MultiTaskNet architecture for consistency across notebooks

import torch
import torch.nn as nn

class MultiTaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoders
        self.clin_encoder = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64)
        )
        self.gen_encoder = nn.Sequential(
            nn.Linear(20, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64)
        )
        
        # Shared Representation
        self.shared = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Task Heads
        self.head_rec = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Sigmoid applied in loss/eval
        )
        
        self.head_surv = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Linear output h(x)
        )
        
        # 4-Class Subtype Head (LumA, LumB, HER2, TNBC)
        self.head_subtype = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4) # 4 output nodes
        )

    def forward(self, x_clin, x_gen):
        e_clin = self.clin_encoder(x_clin)
        e_gen = self.gen_encoder(x_gen)
        
        merged = torch.cat([e_clin, e_gen], dim=1)
        shared_rep = self.shared(merged)
        
        out_rec = self.head_rec(shared_rep)
        out_surv = self.head_surv(shared_rep)
        out_subtype = self.head_subtype(shared_rep)
        
        return out_rec, out_surv, out_subtype
