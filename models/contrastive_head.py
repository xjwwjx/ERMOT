import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from .deformable_transformer_plus import FeatureResizer


class ContrastiveHead(nn.Module):
    """Contrastive learning head for computing similarity between visual and text features.
    
    Projects visual features into the text embedding space before computing
    CLIP-style contrastive similarity with temperature scaling.
    Supports per-layer visual projections for multi-layer decoders.
    """
    def __init__(self, 
                 embed_dim: int = 256,
                 num_layers: int = 1,
                 max_text_len: int = 256,
                 temperature: float = 0.07):
        super().__init__()
        self.max_text_len = max_text_len
        
        if num_layers <= 1:
            self.visual_proj = FeatureResizer(embed_dim, embed_dim, dropout=True)
        else:
            self.visual_proj = nn.ModuleList([
                FeatureResizer(embed_dim, embed_dim, dropout=True)
                for _ in range(num_layers)
            ])
        self.num_layers = num_layers
        
        self.temperature = nn.Parameter(
            torch.tensor(1.0 / temperature), requires_grad=True)
    
    def forward(self, visual_feat: Tensor, text_feat: Tensor,
                text_token_mask: Tensor = None, layer_idx: int = 0) -> Tensor:
        """Compute contrastive similarity scores.
        
        Args:
            visual_feat: [B, N, D] - visual query features
            text_feat: [B, D] or [B, S, D] - text features
            text_token_mask: [B, S] - mask for valid text tokens (optional)
            layer_idx: which decoder layer's projection to use (default: 0)
            
        Returns:
            scores: [B, N, 1] or [B, N, S] - similarity scores
        """
        if isinstance(self.visual_proj, nn.ModuleList):
            visual_feat = self.visual_proj[layer_idx](visual_feat)
        else:
            visual_feat = self.visual_proj(visual_feat)
        
        if text_feat.dim() == 2:
            text_feat = text_feat.unsqueeze(1)
        
        visual_norm = F.normalize(visual_feat, dim=-1)
        text_norm = F.normalize(text_feat, dim=-1)
        
        res = torch.bmm(visual_norm, text_norm.transpose(-1, -2))
        
        res = res * self.temperature
        
        if text_token_mask is not None:
            res.masked_fill_(~text_token_mask.unsqueeze(1), float('-inf'))
        
        return res
