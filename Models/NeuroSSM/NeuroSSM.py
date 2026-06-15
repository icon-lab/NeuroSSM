from torch import nn
import torch.nn.functional as F
from Models.NeuroSSM.MSD_SSB import MSD_SSB 


class NeuroSSM(nn.Module):
    def __init__(self, hyperParams, details):
        super().__init__()

        # Hyperparameters
        dim_scale_list = hyperParams.dim_scale_list
        d_state = hyperParams.d_state
        d_conv = hyperParams.d_conv
        expand = hyperParams.expand
        nOfLayers = hyperParams.nOfLayers
        dim = details.dim
        nOfClasses = details.nOfClasses
        use_difference_signal = hyperParams.use_difference_signal

        # Create the blocks
        blocks = []
        for _ in range(nOfLayers):
            blocks.append(MSD_SSB(dim, d_state, d_conv, expand, dim_scale_list, use_difference_signal))
        
        # Convert the list of blocks to a module list
        self.blocks = nn.ModuleList(blocks)

        # Classifier
        self.classifier = nn.Linear(dim, nOfClasses)

    def forward(self, x):
        x = x.permute(0, 2, 1)         # [batch_size, seq_len, dim]
        
        for i, block in enumerate(self.blocks):
            x = block(x)               # [batch_size, seq_len//2**i, dim*2**i]

        out = x.mean(dim=1)            # [batch_size, dim*2**depth]

        logits = self.classifier(out)  # [batch_size, n_classes]

        return logits