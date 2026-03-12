import torch
import torch.nn as nn
from .backbone_mapping import remap_backbone_key

def load_rtdetr_weights(model, ckpt_path):
    """
    Loads RT-DETR weights from a checkpoint into the TransRMOT model.
    Handles key mapping between the Paddle-converted checkpoint and the TransRMOT structure.
    """
    print(f"Loading RT-DETR weights from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    if 'ema' in ckpt:
        state_dict = ckpt['ema']['module']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt

    model_state_dict = model.state_dict()
    new_state_dict = {}
    
    for k, v in state_dict.items():
        new_k = k
        
        # --- Backbone Mapping ---
        if k.startswith('backbone.'):
            new_k = remap_backbone_key(k)
        
        # --- Encoder Mapping ---
        elif k.startswith('encoder.'):
            new_k = k.replace('encoder.', 'transformer.encoder.')
            
        # --- Decoder Mapping ---
        elif k.startswith('decoder.'):
            new_k = k.replace('decoder.', 'transformer.decoder.')
            
        # --- Query Embeddings ---
        elif 'query_pos_head' in k:
             pass
             
        # Filter keys that don't exist in model
        if new_k in model_state_dict:
            if v.shape == model_state_dict[new_k].shape:
                new_state_dict[new_k] = v
            else:
                print(f"Skipping {new_k} due to shape mismatch: Ckpt {v.shape} vs Model {model_state_dict[new_k].shape}")

    return new_state_dict

