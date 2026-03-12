# ------------------------------------------------------------------------
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------

import random
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from typing import Optional, List
import torchvision

from util import box_ops
from util.misc import inverse_sigmoid
from models.structures import Boxes, Instances, pairwise_iou


class QueryInteractionBase(nn.Module):
    def __init__(self, args, dim_in, hidden_dim, dim_out):
        super().__init__()
        self.args = args
        self._build_layers(args, dim_in, hidden_dim, dim_out)
        self._reset_parameters()

    def _build_layers(self, args, dim_in, hidden_dim, dim_out):
        raise NotImplementedError()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _select_active_tracks(self, data: dict) -> Instances:
        raise NotImplementedError()

    def _update_track_embedding(self, track_instances):
        raise NotImplementedError()


class FFN(nn.Module):
    def __init__(self, d_model, d_ffn, dropout=0):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = nn.ReLU(True)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt):
        tgt2 = self.linear2(self.dropout1(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm(tgt)
        return tgt


class QueryInteractionModule(QueryInteractionBase):
    def __init__(self, args, dim_in, hidden_dim, dim_out):
        super().__init__(args, dim_in, hidden_dim, dim_out)
        self.random_drop = args.random_drop
        self.fp_ratio = args.fp_ratio
        self.update_query_pos = args.update_query_pos

    def _build_layers(self, args, dim_in, hidden_dim, dim_out):
        dropout = args.merger_dropout

        self.self_attn = nn.MultiheadAttention(dim_in, 8, dropout)
        self.linear1 = nn.Linear(dim_in, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden_dim, dim_in)

        if args.update_query_pos:
            self.linear_pos1 = nn.Linear(dim_in, hidden_dim)
            self.linear_pos2 = nn.Linear(hidden_dim, dim_in)
            self.dropout_pos1 = nn.Dropout(dropout)
            self.dropout_pos2 = nn.Dropout(dropout)
            self.norm_pos = nn.LayerNorm(dim_in)

        self.linear_feat1 = nn.Linear(dim_in, hidden_dim)
        self.linear_feat2 = nn.Linear(hidden_dim, dim_in)
        self.dropout_feat1 = nn.Dropout(dropout)
        self.dropout_feat2 = nn.Dropout(dropout)
        self.norm_feat = nn.LayerNorm(dim_in)

        self.norm1 = nn.LayerNorm(dim_in)
        self.norm2 = nn.LayerNorm(dim_in)
        if args.update_query_pos:
            self.norm3 = nn.LayerNorm(dim_in)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        if args.update_query_pos:
            self.dropout3 = nn.Dropout(dropout)
            self.dropout4 = nn.Dropout(dropout)

        self.activation = nn.ReLU(True)
    def _select_active_tracks(self, data: dict) -> Instances:
        track_instances: Instances = data['track_instances']
        if self.training:
            active_idxes = (track_instances.obj_idxes >= 0) | (track_instances.scores > 0.5)
            active_track_instances = track_instances[active_idxes]
            active_track_instances.obj_idxes[active_track_instances.iou <= 0.5] = -1
        else:
            active_track_instances = track_instances[track_instances.obj_idxes >= 0]

        return active_track_instances

    def _update_track_embedding(self, track_instances: Instances) -> Instances:
        if len(track_instances) == 0:
            return track_instances
        
        is_pos = track_instances.scores > 0.5
        track_instances.ref_pts[is_pos] = inverse_sigmoid(track_instances.pred_boxes[:, :2].detach().clone()[is_pos])

        dim = track_instances.query_pos.shape[1]
        out_embed = track_instances.output_embedding
        query_pos = track_instances.query_pos[:, :dim // 2]
        query_feat = track_instances.query_pos[:, dim//2:]
        q = k = query_pos + out_embed

        tgt = out_embed
        tgt2 = self.self_attn(q[:, None], k[:, None], value=tgt[:, None])[0][:, 0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        if self.update_query_pos:
            query_pos2 = self.linear_pos2(self.dropout_pos1(self.activation(self.linear_pos1(tgt))))
            query_pos = query_pos + self.dropout_pos2(query_pos2)
            query_pos = self.norm_pos(query_pos)
            track_instances.query_pos[:, :dim // 2][is_pos] = query_pos[is_pos]

        query_feat2 = self.linear_feat2(self.dropout_feat1(self.activation(self.linear_feat1(tgt))))
        query_feat = query_feat + self.dropout_feat2(query_feat2)
        query_feat = self.norm_feat(query_feat)
        track_instances.query_pos[:, dim//2:][is_pos] = query_feat[is_pos]
        return track_instances

    def forward(self, data) -> Instances:      
        init_track_instances = data['init_track_instances'] # [B, N_new]
        track_instances = data['track_instances'] # [B, N_old]
        
        batch_size = len(init_track_instances)
        new_track_instances_list = []
        
        for i in range(batch_size):
            # 1. Select active tracks for this image 
            tracks_i = Instances(track_instances.image_size)
            for k, v in track_instances._fields.items():
                tracks_i.set(k, v[i])
            active_tracks_i = self._select_active_tracks({'track_instances': tracks_i})

            # 2. Update embeddings for these active tracks
            active_tracks_i = self._update_track_embedding(active_tracks_i)
            
            # 3. Get new empty queries for this image
            # new_tracks_i = init_track_instances[i]
            new_tracks_i = Instances(init_track_instances.image_size)
            for k, v in init_track_instances._fields.items():
                new_tracks_i.set(k, v[i])

            # 4. Concatenate
            merged_i = Instances.cat([new_tracks_i, active_tracks_i])
            new_track_instances_list.append(merged_i)
            
        # Helper to stack instances with padding
        max_len = max(len(x) for x in new_track_instances_list)
        
        fields = new_track_instances_list[0]._fields.keys()
        batch_fields = {}
        
        # Define padding value mapping for different field types
        pad_value_map = {
            'obj_idxes': -1,
            'matched_gt_idxes': -1,
            'hist_padding_masks': 1,
            'mem_padding_mask': 1,
            'iou': 1 
        }
        
        for key in fields:
            # Assume all fields are tensors
            tensors = [x.get(key) for x in new_track_instances_list]
            # tensors is a list of [N_i, ...]
            
            # Validate tensor shapes are consistent (except for first dimension)
            if len(tensors) > 1:
                base_shape = tensors[0].shape[1:]  # Exclude first dimension
                for i, t in enumerate(tensors[1:], 1):
                    if t.shape[1:] != base_shape:
                        raise ValueError(f"Inconsistent tensor shapes for field '{key}': "
                                       f"{t.shape[1:]} vs {base_shape} at index {i}")
            
            # Pad all tensors to max_len in a vectorized manner
            padded_tensors = []
            for t in tensors:
                current_len = t.shape[0]
                pad_len = max_len - current_len
                
                if pad_len > 0:
                    # Create padding tensor with appropriate value
                    pad_shape = (pad_len,) + t.shape[1:]
                    pad_value = pad_value_map.get(key, 0)  # Default to 0 if not specified
                    pad_tensor = torch.full(pad_shape, pad_value, dtype=t.dtype, device=t.device)
                    
                    padded_t = torch.cat([t, pad_tensor], dim=0)
                else:
                    padded_t = t
                padded_tensors.append(padded_t)
            
            # Stack: [B, N_max, ...]
            batch_fields[key] = torch.stack(padded_tensors)
            
        merged_track_instances = Instances(track_instances.image_size, **batch_fields)
        
        return merged_track_instances


def build(args, layer_name, dim_in, hidden_dim, dim_out):
    interaction_layers = {
        'QIM': QueryInteractionModule,
    }
    assert layer_name in interaction_layers, 'invalid query interaction layer: {}'.format(layer_name)
    return interaction_layers[layer_name](args, dim_in, hidden_dim, dim_out)