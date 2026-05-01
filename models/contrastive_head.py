import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ContrastiveHead(nn.Module):
    """Contrastive learning head for computing similarity between visual and text features.
    
    Uses temperature scaling similar to CLIP-style contrastive learning.
    """
    def __init__(self, 
                 max_text_len: int = 256,
                 temperature: float = 0.07):
        super().__init__()
        self.max_text_len = max_text_len
        
        # temperature parameter (CLIP-style)
        # Initialize to 1/temperature so that self.temperature starts at 1/0.07 ≈ 14.3
        self.temperature = nn.Parameter(
            torch.tensor(1.0 / temperature), requires_grad=True)
    
    def forward(self, visual_feat: Tensor, text_feat: Tensor,
                text_token_mask: Tensor = None) -> Tensor:
        """Compute contrastive similarity scores.
        
        Args:
            visual_feat: [B, N, D] - visual query features
            text_feat: [B, D] or [B, S, D] - text features
            text_token_mask: [B, S] - mask for valid text tokens (optional)
            
        Returns:
            scores: [B, N, 1] or [B, N, S] - similarity scores
        """
        # Handle different input shapes
        if text_feat.dim() == 2:
            # text_feat: [B, D] -> [B, 1, D] for matrix multiplication
            text_feat = text_feat.unsqueeze(1)  # [B, 1, D]
        
        # L2 normalize features
        visual_norm = F.normalize(visual_feat, dim=-1)  # [B, N, D]
        text_norm = F.normalize(text_feat, dim=-1)      # [B, S, D] or [B, 1, D]
        
        # Compute similarity: [B, N, D] @ [B, D, S] -> [B, N, S]
        res = torch.bmm(visual_norm, text_norm.transpose(-1, -2))  # [B, N, S]
        
        # Apply temperature scaling
        res = res * self.temperature
        
        # Apply text token mask if provided
        if text_token_mask is not None:
            # text_token_mask: [B, S] -> [B, 1, S]
            res.masked_fill_(~text_token_mask.unsqueeze(1), float('-inf'))
        
        return res
