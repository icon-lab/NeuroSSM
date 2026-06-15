import torch
from Models.NeuroSSM.DualSSM import DualSSM
from torch import nn
import math
from functools import reduce

class MSD_SSB(nn.Module):
    def __init__(self, dim, d_state, d_conv, expand, dim_scale_list, use_difference_signal):
        super().__init__()
        self.dim_scale_list = dim_scale_list
        self.use_difference_signal = use_difference_signal
        
        # Normalization layers
        self.norm_init = nn.LayerNorm(dim)
        self.norm_out = nn.LayerNorm(dim)
    
        # Activation function
        self.activation = nn.GELU()

        # Multi-scale DualSSM layers
        dual_ssm_layers = []
        for dim_scale in self.dim_scale_list:
            dual_ssm_layers.append(DualSSM(d_model=dim * dim_scale, d_state=d_state, d_conv=d_conv, expand=expand))
        self.dual_ssm_layers = nn.ModuleList(dual_ssm_layers)

        # Analysis 
        self._analysis_enabled = False
        self._analysis_cache = None
        self._ablate = None  # None or ("raw"/"diff", scale_idx)

    # Analysis helpers
    def enable_analysis(self, enabled = True):
        self._analysis_enabled = bool(enabled)

    def clear_cache(self):
        self._analysis_cache = None

    def get_cache(self):
        return self._analysis_cache

    def set_ablation(self, branch=None, scale_idx=None):
        if branch is None:
            self._ablate = None
        else:
            assert branch in ("raw", "diff")
            self._ablate = (branch, int(scale_idx))

    def set_stream_mask(self, mask):
        if mask is None:
            self._stream_mask = None
            return
        if not torch.is_tensor(mask):
            mask = torch.tensor(mask)
        self._stream_mask = mask.detach()

    # Core logic
    def cut(self, x, dim_scale_list):
        def lcm(a, b):
            return a * b // math.gcd(a, b)

        def lcm_list(numbers):
            return reduce(lcm, numbers, 1)

        # Compute the LCM of your scale factors
        l = lcm_list(dim_scale_list)

        # Crop x so that its sequence length is divisible by l
        _, seq_len, _ = x.shape
        remainder = seq_len % l
        if remainder != 0:
            x = x[:, :seq_len - remainder, :]
        return x

    def forward(self, x):
        # Cut the input sequence length to be divisible by the LCM of the scale factors
        x = self.cut(x, self.dim_scale_list)

        # Normalization layer at the beginning
        x = self.norm_init(x)    # [B, T, N]

        # Apply Multi-scale DualSSM layers
        batch_size, seq_len, dim = x.shape
        multiscale_x = []

        # Initialize analysis cache if enabled
        if self._analysis_enabled:
            self._analysis_cache = {
                "dim_scale_list": list(self.dim_scale_list),
                "raw": [],
                "diff": [] if self.use_difference_signal else None,
                "seq_len": seq_len,
                "dim": dim,
            }
        else:
            self._analysis_cache = None

        for i, dual_ssm_layer in enumerate(self.dual_ssm_layers):
            # Get the scale factor
            dim_scale = self.dim_scale_list[i]

            # Group the input tokens
            x_group = x.reshape(batch_size, seq_len // dim_scale, dim * dim_scale)

            # Diff input in grouped space
            x_diff_in = torch.cat([torch.zeros(x_group.size(0), 1, x_group.size(2), device=x_group.device), x_group[:, 1:, :] - x_group[:, :-1, :]], dim=1)

            # Raw stream
            x_raw_group = dual_ssm_layer(x_group)
            x_raw = x_raw_group.reshape(batch_size, seq_len, dim)  # back to ROI space

            # Diff stream
            x_diff = None
            if self.use_difference_signal:
                x_diff_group = dual_ssm_layer(x_diff_in)
                x_diff = x_diff_group.reshape(batch_size, seq_len, dim)

            # cache + retain grads (only when analysis enabled)
            if self._analysis_enabled:
                x_raw.retain_grad()
                self._analysis_cache["raw"].append(x_raw)
                if self.use_difference_signal:
                    x_diff.retain_grad()
                    self._analysis_cache["diff"].append(x_diff)

            # Ablation for analysis
            if self._ablate is not None:
                branch, sidx = self._ablate
                if sidx == i:
                    if branch == "raw":
                        x_raw = torch.zeros_like(x_raw)
                    elif branch == "diff" and self.use_difference_signal:
                        x_diff = torch.zeros_like(x_diff)

            # Combine raw/diff per-scale
            if self.use_difference_signal:
                x_out = x_raw + x_diff
            else:
                x_out = x_raw

            multiscale_x.append(x_out)

        # Sum across scales
        x = torch.stack(multiscale_x, dim=-1).sum(dim=-1)    # [B, T, N]

        # Normalize + activation
        x = self.norm_out(x)
        x = self.activation(x)
        return x