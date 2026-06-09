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

class FFN(nn.Module):
    def __init__(self, d_model, d_ffn, dropout=0):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = nn.ReLU(True)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt, residual=None):
        tgt2 = self.linear2(self.dropout1(self.activation(self.linear1(tgt))))
        if residual is None:
            residual = tgt
        out = residual + self.dropout2(tgt2)
        out = self.norm(out)
        return out

class TransformerLayer(nn.Module):
    def __init__(self, d_model, d_ffn, nhead=8, dropout=0):
        super().__init__()
        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = nn.ReLU(True)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def _forward_self_attn(self, tgt, query_pos):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, tgt)[0]
        tgt = tgt + self.dropout1(tgt2)
        return self.norm1(tgt)

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout2(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm2(tgt)
        return tgt

    def forward(self, tgt, query_pos=None):
        # tgt: (N, D) - N tracks in a single frame
        # unsqueeze for MultiheadAttention: (N, D) -> (N, 1, D), N as seq_len
        tgt = tgt.unsqueeze(1)
        qp = query_pos.unsqueeze(1) if query_pos is not None else None
        tgt = self._forward_self_attn(tgt, qp)
        tgt = tgt.squeeze(1)
        tgt = self.forward_ffn(tgt)
        return tgt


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




class QueryInteractionModule(QueryInteractionBase):
    def __init__(self, args, dim_in, hidden_dim, dim_out):
        super().__init__(args, dim_in, hidden_dim, dim_out)
        self.random_drop = args.random_drop
        self.fp_ratio = args.fp_ratio
        self.update_query_pos = args.update_query_pos

    def _build_layers(self, args, dim_in, hidden_dim, dim_out):
        dropout = args.merger_dropout

        self.transformer_layers = nn.ModuleList([TransformerLayer(dim_in, hidden_dim, dropout=dropout) for _ in range(2)])

        if args.update_query_pos:
            self.pos_refine = FFN(dim_in, hidden_dim, dropout)

        self.feat_refine = FFN(dim_in, hidden_dim, dropout)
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

        tgt = out_embed
        for layer in self.transformer_layers:
            tgt = layer(tgt, query_pos)

        if self.update_query_pos:
            query_pos = self.pos_refine(tgt, residual=query_pos)
            track_instances.query_pos[:, :dim // 2][is_pos] = query_pos[is_pos]

        query_feat = self.feat_refine(tgt, residual=query_feat)
        track_instances.query_pos[:, dim//2:][is_pos] = query_feat[is_pos]
        return track_instances

    def forward(self, data) -> Instances:      
        init_track_instances = data['init_track_instances']
        track_instances = data['track_instances']
        
        batch_size = len(init_track_instances)
        new_track_instances_list = []
        
        for i in range(batch_size):
            tracks_i = Instances(track_instances.image_size, **{k: v[i] for k, v in track_instances._fields.items()})
            
            active_tracks_i = self._select_active_tracks({'track_instances': tracks_i})
            active_tracks_i = self._update_track_embedding(active_tracks_i)
            
            new_tracks_i = Instances(init_track_instances.image_size, **{k: v[i] for k, v in init_track_instances._fields.items()})

            merged_i = Instances.cat([new_tracks_i, active_tracks_i])
            new_track_instances_list.append(merged_i)
            
        pad_value_map = {
            'obj_idxes': -1,
            'matched_gt_idxes': -1,
            'hist_padding_masks': True,
            'mem_padding_mask': True,
            'iou': 1.0,
        }
        
        fields = new_track_instances_list[0]._fields.keys()
        batch_fields = {}
        
        for key in fields:
            tensors = [x.get(key) for x in new_track_instances_list]
            batch_fields[key] = torch.nn.utils.rnn.pad_sequence(
                tensors, batch_first=True, padding_value=pad_value_map.get(key, 0))
            
        merged_track_instances = Instances(track_instances.image_size, **batch_fields)
        
        return merged_track_instances


def build(args, layer_name, dim_in, hidden_dim, dim_out):
    interaction_layers = {
        'QIM': QueryInteractionModule,
    }
    assert layer_name in interaction_layers, 'invalid query interaction layer: {}'.format(layer_name)
    return interaction_layers[layer_name](args, dim_in, hidden_dim, dim_out)