import math,torch,numpy as np

def ts2tsemb1d(ts, num_pos_feats=128, temperature=10000):
    scale = 2 * math.pi
    ts = ts * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=ts.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)
    pos = ts[..., 0, None] / dim_t
    posemb = torch.stack((pos[..., 0::2].sin(), pos[..., 1::2].cos()), dim=-1).flatten(-2)
    return posemb

def time_position_embedding(batch_size, track_num, frame_num, embed_dims, device):
    if frame_num > 1:
        ts = torch.linspace(0, 1, steps=frame_num, dtype=torch.float32, device=device)
    else:
        ts = torch.zeros(1, dtype=torch.float32, device=device)
    ts = ts.view(1, 1, frame_num).expand(batch_size, track_num, frame_num)
    ts_embed = ts2tsemb1d(ts.reshape(batch_size * track_num * frame_num, 1), num_pos_feats=embed_dims)
    ts_embed = ts_embed.view(batch_size, track_num, frame_num, embed_dims)
    
    return ts_embed