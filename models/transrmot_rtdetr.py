# ------------------------------------------------------------------------
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

"""
DETR model and criterion classes.
"""
import copy
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from typing import List
from collections import OrderedDict
from util import box_ops, checkpoint
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate, get_rank,
                       is_dist_avail_and_initialized, inverse_sigmoid)

from models.structures import Instances, Boxes, pairwise_iou, matched_boxlist_iou
from einops import rearrange, repeat
from transformers import RobertaModel, RobertaTokenizerFast

from .backbone import build_backbone
from .matcher import build_matcher
from .rtdetrv2_encoder import build_RTDetrEncoderv2
from .rtdetrv2_decoder import build_RTDetrDecoderv2
from .deformable_transformer_plus import FeatureResizer, VisionLanguageFusionModule
from .qim_pro import build as build_query_interaction_layer
from .memory_bank import build_memory_bank
from .deformable_detr import SetCriterion, MLP
from .segmentation import sigmoid_focal_loss
from .position_encoding import PositionEmbeddingSine1D
from .spatial_temporal_reason import SpatialTemporalReasoner
from .utils import bias_init_with_prob

os.environ["TOKENIZERS_PARALLELISM"] = "false"  # this disables a huggingface tokenizer warning (printed every epoch)


class CrossFrameAttention(nn.Module):
    """Cross-frame attention module for temporal consistency.
    
    Uses cross-frame queries (Q) to attend to current frame features (K, V),
    enabling temporal information propagation across frames.
    """
    
    def __init__(self, hidden_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, cross_queries, current_features):
        """
        Args:
            cross_queries: Tensor [B, N, D] - historical queries from previous frames
            current_features: Tensor [B, N, D] - current frame features from decoder
        
        Returns:
            updated_queries: Tensor [B, N, D] - updated cross-frame queries
        """
        # cross_queries: [B, N, D] -> [N, B, D] for MultiheadAttention
        # current_features: [B, N, D] -> [N, B, D]
        q = cross_queries.transpose(0, 1)
        k = current_features.transpose(0, 1)
        v = current_features.transpose(0, 1)
        
        # Cross attention: Q from historical, K,V from current frame
        attn_out, _ = self.cross_attn(q, k, v)
        
        # [N, B, D] -> [B, N, D]
        attn_out = attn_out.transpose(0, 1)
        
        # Residual connection and normalization
        cross_queries = self.norm1(cross_queries + attn_out)
        
        # Feed-forward network
        ffn_out = self.ffn(cross_queries)
        
        # Residual connection and normalization
        updated_queries = self.norm2(cross_queries + ffn_out)
        
        return updated_queries


class ClipMatcher(SetCriterion):
    def __init__(self, num_classes,
                        matcher,
                        weight_dict,
                        losses):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the related losses, and as values the relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__(num_classes, matcher, weight_dict, losses)
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_loss = True
        self.losses_dict = {}

    def initialize_for_single_clip(self, gt_instances: List[List[Instances]], dataset_name=None):
        # Transpose gt_instances: from (sample_length, batch_size) to (batch_size, sample_length)
        if isinstance(gt_instances[0], Instances):
            gt_instances = [gt_instances]
        self.gt_instances = [list(batch_frames) for batch_frames in zip(*gt_instances)]
        self.num_samples = 0
        self.sample_device = None
        self._current_frame_idx = 0
        self.losses_dict = {}
        self.dataset_name = dataset_name

    def _step(self):
        self._current_frame_idx += 1

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        """get_cdn_matched_indices
        """
        dn_positive_idx, dn_num_group = dn_meta["dn_positive_idx"], dn_meta["dn_num_group"]

        num_gts = [len(t) for t in targets]
        device = targets[0].boxes.device
        # num_gts = [len(t['labels']) for t in targets]
        # device = targets[0]['labels'].device

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                dn_match_indices.append((torch.zeros(0, dtype=torch.int64, device=device),
                    torch.zeros(0, dtype=torch.int64, device=device)))

        return dn_match_indices

    def calc_loss_for_track_scores(self, track_instances: Instances):
        frame_id = self._current_frame_idx - 1
        gt_instances = self.gt_instances[frame_id]
        outputs = {
            'pred_logits': track_instances.track_scores,
        }
        device = track_instances.track_scores.device

        # Fix: Iterate over batch to construct indices correctly
        batch_size, num_queries = track_instances.track_scores.shape
        indices = []
        for i in range(batch_size):
            src_idx = torch.arange(num_queries, dtype=torch.long, device=device)
            tgt_idx = track_instances.matched_gt_idxes[i]  # [N]
            indices.append((src_idx, tgt_idx))

        track_losses = self.get_loss('labels',
                                     outputs=outputs,
                                     gt_instances=gt_instances,
                                     indices=indices,
                                     num_boxes=1)
        self.losses_dict.update(
            {'frame_{}_track_'.format(frame_id, key): value for key, value in
             track_losses.items()})

    def get_num_boxes(self, num_samples):
        num_boxes = torch.as_tensor(num_samples, dtype=torch.float, device=self.sample_device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()
        return num_boxes

    def get_loss(self, loss, outputs, gt_instances, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'boxes': self.loss_boxes,
            'refers': self.loss_refers,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, gt_instances, indices, num_boxes, **kwargs)

    def _filter_indices(self, indices, gt_instances):
        filtered_idx = []
        for src_per_img, tgt_per_img in indices:
            # Filter out unmatched targets (tgt_idx == -1)
            valid_mask = (tgt_per_img != -1)
            src_filtered = src_per_img[valid_mask]
            tgt_filtered = tgt_per_img[valid_mask]
            filtered_idx.append((src_filtered, tgt_filtered))
        return filtered_idx

    def loss_boxes(self, outputs, gt_instances, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, h, w), normalized by the image size.
        """
        # We ignore the regression loss of the track-disappear slots.
        #TODO: Make this filter process more elegant.
        indices = self._filter_indices(indices, gt_instances)
        
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        
        target_boxes_list = [gt_per_img.boxes[i] for gt_per_img, (_, i) in zip(gt_instances, indices)]
        target_obj_ids_list = [gt_per_img.obj_ids[i] for gt_per_img, (_, i) in zip(gt_instances, indices)]

        loss_bbox = torch.tensor(0.0, device=src_boxes.device)
        loss_giou = torch.tensor(0.0, device=src_boxes.device)

        if len(target_boxes_list) > 0:
            target_boxes = torch.cat(target_boxes_list, dim=0)
            # Since _filter_indices already removed tgt_idx == -1, no need for mask
            src_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(src_boxes)
            target_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(target_boxes)
            loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none').sum()
            loss_giou = (1 - torch.diag(box_ops.generalized_box_iou(
                src_boxes_xyxy, target_boxes_xyxy))).sum()

        losses = {}
        losses['loss_bbox'] = loss_bbox / num_boxes
        losses['loss_giou'] = loss_giou / num_boxes

        return losses

    def loss_labels(self, outputs, gt_instances, indices, num_boxes, log=False):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        src_logits = outputs['pred_logits']

        indices = self._filter_indices(indices, gt_instances)
        idx = self._get_src_permutation_idx(indices)
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        
        labels = [gt_per_img.labels[tgt_idx] for gt_per_img, (_, tgt_idx) in zip(gt_instances, indices)]
        target_obj_ids_list = [gt_per_img.obj_ids[tgt_idx] for gt_per_img, (_, tgt_idx) in zip(gt_instances, indices)]

        if len(labels) > 0:
            target_classes_o = torch.cat(labels)
            target_obj_ids = torch.cat(target_obj_ids_list)
            
            # Since _filter_indices already removed tgt_idx == -1, no need for mask
            batch_idx, src_idx = idx
            target_classes[batch_idx, src_idx] = target_classes_o

        if self.focal_loss:
            gt_labels_target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[:, :, :-1]  # no loss for the last (background) class
            gt_labels_target = gt_labels_target.to(src_logits)
            loss_ce = sigmoid_focal_loss(src_logits.flatten(1),
                                             gt_labels_target.flatten(1),
                                             alpha=0.25,
                                             gamma=2,
                                             num_boxes=num_boxes, mean_in_dim1=False)
        else:
            loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {'loss_ce': loss_ce}

        if log and target_classes_o is not None:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]

        return losses

    def loss_refers(self,  outputs, gt_instances, indices, num_boxes):

        indices = self._filter_indices(indices, gt_instances)
        idx = self._get_src_permutation_idx(indices)
        src_refs = outputs['pred_refers'][idx]
        
        target_refs_list = [gt_per_img.is_ref[tgt_idx] for gt_per_img, (_, tgt_idx) in zip(gt_instances, indices)]
        target_obj_ids_list = [gt_per_img.obj_ids[tgt_idx] for gt_per_img, (_, tgt_idx) in zip(gt_instances, indices)]
                
        target_refs = torch.cat(target_refs_list, dim=0)
        target_obj_ids = torch.cat(target_obj_ids_list, dim=0)
        mask = (target_obj_ids != -1)

        target_refs = target_refs.float()
        gt_labels_target = target_refs.view(src_refs.size()[0], src_refs.size()[1])

        if self.focal_loss:
            # Safety check for shape mismatch
            if src_refs.shape[0] == gt_labels_target.shape[0] and src_refs.shape[0] == mask.shape[0]:
                loss_ce = sigmoid_focal_loss(src_refs[mask].flatten(1),
                                             gt_labels_target[mask].flatten(1),
                                             alpha=0.25,
                                             gamma=2,
                                             num_boxes=num_boxes, mean_in_dim1=False)
            else:
                loss_ce = torch.tensor(0.0, device=src_refs.device)
        else:
            loss_ce = F.cross_entropy(src_refs[mask].transpose(1, 2), gt_labels_target[mask], self.empty_weight)
        losses = {'loss_refer': loss_ce}

        return losses

    def match_for_single_frame(self, outputs: dict):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'enc_aux_outputs' and k != 'dn_aux_outputs' and k!='dn_meta'}

        gt_instances_i = self.gt_instances[self._current_frame_idx]  # gt instances of i-th image.
        track_instances: Instances = outputs_without_aux['track_instances']
        pred_logits_i = outputs_without_aux['pred_logits']  # predicted logits of i-th image.
        pred_boxes_i = outputs_without_aux['pred_boxes']  # predicted boxes of i-th image.
        pred_refers_i = outputs_without_aux['pred_refers'] # predicted refer scores of i-th image
        
        obj_idxes_list = [gt_instance_i.obj_ids.detach().cpu().numpy().tolist()
                    for gt_instance_i in gt_instances_i]

        obj_idx_to_gt_idx = [
            {obj_idx: gt_idx for gt_idx, obj_idx in enumerate(batch_obj_ids)}
            for batch_obj_ids in obj_idxes_list
        ]

        outputs_i = {
            'pred_logits': pred_logits_i, 
            'pred_boxes': pred_boxes_i, 
            'pred_refers': pred_refers_i, 
        }


        # step1. inherit and update previous tracks.
        valid_mask = track_instances.obj_idxes >= 0
        num_disappear_track = 0

        for i in range(len(track_instances)):
            batch_valid_mask = valid_mask[i]
            if batch_valid_mask.any():
                obj_ids = track_instances.obj_idxes[i, batch_valid_mask]
                gt_idxes = torch.tensor(
                    [obj_idx_to_gt_idx[i].get(obj_id.item(), -1) for obj_id in obj_ids],
                    dtype=torch.long, device=pred_logits_i.device
                )
                track_instances.matched_gt_idxes[i, batch_valid_mask] = gt_idxes
                num_disappear_track += (gt_idxes == -1).sum().item()

        matched_indices_per_image = self._match_queries_to_targets(
            pred_logits=pred_logits_i,
            pred_boxes=pred_boxes_i,
            pred_refers=pred_refers_i,
            gt_instances=gt_instances_i,
            track_instances=track_instances,
            valid_mask=valid_mask,
            update_track_instances=True
        )

        num_gts = sum(len(gt) for gt in gt_instances_i)
        self.num_samples += num_gts + num_disappear_track
        
        self.sample_device = pred_logits_i.device
        losses = ['labels', 'boxes', 'refers']
        main_num_boxes = sum((tgt_idx >= 0).sum().item() for _, tgt_idx in matched_indices_per_image)
        for loss in losses:
            new_track_loss = self.get_loss(loss,
                                           outputs=outputs_i,
                                           gt_instances=gt_instances_i,
                                           indices=matched_indices_per_image,
                                           num_boxes=main_num_boxes if main_num_boxes > 0 else 1)
            self.losses_dict.update(
                {'frame_{}_{}'.format(self._current_frame_idx, key): value for key, value in new_track_loss.items()})

        if 'aux_outputs' in outputs:
            for i_aux, aux_outputs in enumerate(outputs['aux_outputs']):
                aux_matched_indices_per_image = self._match_queries_to_targets(
                    pred_logits=aux_outputs['pred_logits'],
                    pred_boxes=aux_outputs['pred_boxes'],
                    pred_refers=None,
                    gt_instances=gt_instances_i,
                    track_instances=track_instances,
                    valid_mask=None,
                    update_track_instances=False
                )
                
                for loss in losses:
                    if loss == 'refers':
                        continue
                    aux_num_boxes = sum((tgt_idx >= 0).sum().item() for _, tgt_idx in aux_matched_indices_per_image)
                    l_dict = self.get_loss(loss,
                                           aux_outputs,
                                           gt_instances=gt_instances_i,
                                           indices=aux_matched_indices_per_image,
                                           num_boxes=aux_num_boxes if aux_num_boxes > 0 else 1, )
                    self.losses_dict.update(
                        {'frame_{}_aux{}_{}'.format(self._current_frame_idx, i_aux, key): value for key, value in
                         l_dict.items()})
        
        if 'enc_aux_outputs' in outputs:
            for i_enc, enc_aux_outputs in enumerate(outputs['enc_aux_outputs']):
                enc_matched_indices_per_image = self._match_queries_to_targets(
                    pred_logits=enc_aux_outputs['pred_logits'],
                    pred_boxes=enc_aux_outputs['pred_boxes'],
                    pred_refers=None,
                    gt_instances=gt_instances_i,
                    track_instances=track_instances,
                    valid_mask=None,
                    update_track_instances=False
                )
                
                for loss in losses:
                    if loss == 'refers':
                        continue
                    enc_num_boxes = sum((tgt_idx >= 0).sum().item() for _, tgt_idx in enc_matched_indices_per_image)
                    l_dict = self.get_loss(loss,
                                           enc_aux_outputs,
                                           gt_instances=gt_instances_i,
                                           indices=enc_matched_indices_per_image,
                                           num_boxes=enc_num_boxes if enc_num_boxes > 0 else 1, )
                    self.losses_dict.update(
                        {'frame_{}_enc{}_{}'.format(self._current_frame_idx, i_enc, key): value for key, value in
                         l_dict.items()})

        if 'dn_aux_outputs' in outputs and outputs['dn_meta'] is not None:
            dn_num_group_val = outputs['dn_meta']['dn_num_group']
            dn_num_group = int(dn_num_group_val.item()) if isinstance(dn_num_group_val, torch.Tensor) else int(dn_num_group_val)
            dn_matched_indices = self.get_cdn_matched_indices(outputs['dn_meta'], gt_instances_i)
            dn_num_boxes = sum(len(gt) for gt in gt_instances_i) * dn_num_group
            dn_num_boxes = dn_num_boxes if dn_num_boxes > 0 else 1

            for i_dn, dn_aux_outputs in enumerate(outputs['dn_aux_outputs']):
                for loss in losses:
                    if loss == 'refers':
                        continue
                    l_dict = self.get_loss(loss,
                                           dn_aux_outputs,
                                           gt_instances=gt_instances_i,
                                           indices=dn_matched_indices,
                                           num_boxes=dn_num_boxes,
                                           )
                    self.losses_dict.update(
                        {'frame_{}_dn{}_{}'.format(self._current_frame_idx, i_dn, key): value for key, value in
                         l_dict.items()})

        self._step()
        return track_instances


    def loss_hist_reasoning(self,track_instances:Instances):
        
        frame_id = self._current_frame_idx-1
        gt_instances_i = self.gt_instances[frame_id]
        pred_logits_i = track_instances.cache_pred_logits  
        pred_boxes_i = track_instances.cache_pred_boxes  
        pred_refers_i = track_instances.cache_pred_refers 
        
        outputs_i = {
            'pred_logits': pred_logits_i, 
            'pred_boxes': pred_boxes_i, 
            'pred_refers': pred_refers_i, 
        }

        batch_size, num_queries = pred_logits_i.shape[:2]
        device = pred_logits_i.device
        
        indices = []
        for i in range(batch_size):
            src_idx = torch.arange(num_queries, dtype=torch.long, device=device)
            tgt_idx = track_instances.matched_gt_idxes[i]
            indices.append((src_idx, tgt_idx))

        losses = ['labels', 'boxes', 'refers']
        for loss in losses:
            new_track_loss = self.get_loss(loss,
                                           outputs=outputs_i,
                                           gt_instances=gt_instances_i,
                                           indices=indices,
                                           num_boxes=1)
            self.losses_dict.update(
                {'frame_{}_temporal_{}'.format(frame_id, key): value for key, value in new_track_loss.items()})
        return
    
    def calc_iou(self,track_instances:Instances):
        frame_id = self._current_frame_idx-1
        gt_instances_i = self.gt_instances[frame_id]
        
        # Iterate over batch to calculate IoU per image
        for i in range(len(gt_instances_i)):
            gt_instances_per_img = gt_instances_i[i]
            track_instances = self._compute_iou_single(track_instances, i, gt_instances_per_img)
                
        return track_instances

    def _match_queries_to_targets(self, pred_logits, pred_boxes, pred_refers, gt_instances, track_instances, valid_mask=None, update_track_instances=False):
        matched_indices_per_image = []
        use_valid_mask = valid_mask is not None
        
        for i in range(len(gt_instances)):
            gt_instances_per_img = gt_instances[i]
            if use_valid_mask:
                batch_valid_mask = valid_mask[i]
                active_query_indices = torch.nonzero(batch_valid_mask, as_tuple=False).squeeze(1)
                active_gt_indices = track_instances.matched_gt_idxes[i, active_query_indices]
                
                prev_src_idx = active_query_indices
                prev_tgt_idx = active_gt_indices
                
                matched_gt_idxes_clean = active_gt_indices[active_gt_indices != -1]
                is_tracked_mask = torch.zeros(len(gt_instances_per_img), dtype=torch.bool, device=pred_logits.device)
                if len(matched_gt_idxes_clean) > 0:
                    is_tracked_mask[matched_gt_idxes_clean] = True
                
                untracked_gt_indexes = torch.arange(len(gt_instances_per_img), device=pred_logits.device)[~is_tracked_mask]
                untracked_gt_instances = gt_instances_per_img[untracked_gt_indexes]
                
                unmatched_query_indices = torch.nonzero(~batch_valid_mask, as_tuple=False).squeeze(1)
                
                new_src_idx = torch.tensor([], dtype=torch.long, device=pred_logits.device)
                new_tgt_idx = torch.tensor([], dtype=torch.long, device=pred_logits.device)
                
                if len(untracked_gt_instances) > 0 and len(unmatched_query_indices) > 0:
                    unmatched_outputs = {
                        'pred_logits': pred_logits[i, unmatched_query_indices].unsqueeze(0),
                        'pred_boxes': pred_boxes[i, unmatched_query_indices].unsqueeze(0),
                        'pred_refers': pred_refers[i, unmatched_query_indices].unsqueeze(0),
                    }
                    matches = self.matcher(unmatched_outputs, [untracked_gt_instances])
                    m_src, m_tgt = matches[0]
                    
                    new_src_idx = unmatched_query_indices[m_src]
                    new_tgt_idx = untracked_gt_indexes[m_tgt]
                    
                    if update_track_instances:
                        track_instances.obj_idxes[i, new_src_idx] = gt_instances_per_img.obj_ids[new_tgt_idx].long()
                        track_instances.matched_gt_idxes[i, new_src_idx] = new_tgt_idx
                
                combined_src = torch.cat([prev_src_idx, new_src_idx])
                combined_tgt = torch.cat([prev_tgt_idx, new_tgt_idx])

                # Fixed: Remove incorrect inner loop that shadowed variable 'i' and caused redundant computation
                self._compute_iou_single(pred_boxes[i], track_instances, i, gt_instances[i])
            else:
                num_queries = pred_logits.shape[1]
                all_query_indices = torch.arange(num_queries, dtype=torch.long, device=pred_logits.device)
                
                all_outputs = {
                    'pred_logits': pred_logits[i].unsqueeze(0),
                    'pred_boxes': pred_boxes[i].unsqueeze(0),
                }
                if pred_refers is not None:
                    all_outputs['pred_refers'] = pred_refers[i].unsqueeze(0)
                
                matches = self.matcher(all_outputs, [gt_instances_per_img])
                m_src, m_tgt = matches[0]
                
                combined_src = all_query_indices[m_src]
                combined_tgt = m_tgt.to(combined_src.device)
                
            
            matched_indices_per_image.append((combined_src, combined_tgt))
        
        return matched_indices_per_image
    
    def _compute_iou_single(self, pred_boxes_i, track_instances, i, gt_instances_per_img):
        active_mask = (track_instances.obj_idxes[i] >= 0) & (track_instances.matched_gt_idxes[i] >= 0)
        active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
        
        if len(active_indices) > 0:
            active_pred_boxes = pred_boxes_i[active_indices]
            # active_track_boxes = track_instances.cache_pred_boxes[i, active_indices]
            gt_boxes = gt_instances_per_img.boxes[track_instances.matched_gt_idxes[i, active_indices]]
            
            active_pred_boxes = box_ops.box_cxcywh_to_xyxy(active_pred_boxes)
            gt_boxes = box_ops.box_cxcywh_to_xyxy(gt_boxes)
            
            track_instances.iou[i, active_indices] = matched_boxlist_iou(Boxes(active_pred_boxes), Boxes(gt_boxes))
        return track_instances

    def forward(self, outputs, input_data: dict):
        # losses of each frame are calculated during model's forwarding and are outputted by model as outputs['losses_dict].
        losses = outputs.pop("losses_dict")
        return losses


class RuntimeTrackerBase(object):
    def __init__(self, score_thresh=0.6, filter_score_thresh=0.5, miss_tolerance=10):
        self.score_thresh = score_thresh
        self.filter_score_thresh = filter_score_thresh
        self.miss_tolerance = miss_tolerance
        self.max_obj_id = 0

    def clear(self):
        self.max_obj_id = 0

    def update(self, track_instances: Instances):
        device = track_instances.obj_idxes.device

        track_instances.disappear_time[track_instances.scores >= self.score_thresh] = 0
        new_obj = (track_instances.obj_idxes == -1) & (track_instances.scores >= self.score_thresh)
        disappeared_obj = (track_instances.obj_idxes >= 0) & (track_instances.scores < self.filter_score_thresh)
        num_new_objs = new_obj.sum().item()

        track_instances.obj_idxes[new_obj] = self.max_obj_id + torch.arange(num_new_objs, device=device)
        self.max_obj_id += num_new_objs

        track_instances.disappear_time[disappeared_obj] += 1
        to_del = disappeared_obj & (track_instances.disappear_time >= self.miss_tolerance)
        track_instances.obj_idxes[to_del] = -1


class TrackerPostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, track_instances: Instances, target_size) -> Instances:
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits = track_instances.pred_logits
        out_bbox = track_instances.pred_boxes
        out_refers = track_instances.pred_refers

        # prob = out_logits.sigmoid()
        # prob = out_logits[...,:1].sigmoid()
        scores = out_logits[..., 0].sigmoid()
        # scores, labels = prob.max(-1)
        refers = out_refers.sigmoid().max(-1)[0]

        # convert to [x0, y0, x1, y1] format
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_size
        scale_fct = torch.Tensor([img_w, img_h, img_w, img_h]).to(boxes)
        boxes = boxes * scale_fct[None, :]

        track_instances.boxes = boxes
        track_instances.scores = scores
        track_instances.labels = torch.full_like(scores, 0)
        track_instances.refers = refers
        track_instances.remove('pred_logits')
        track_instances.remove('pred_boxes')
        track_instances.remove('pred_refers')
        return track_instances


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class TransRMOT(nn.Module):
    def __init__(self, backbone, encoder, decoder, text_encoder, tokenizer, num_classes, num_queries, num_denoising, num_feature_levels, in_channels, criterion, track_embed,
                 aux_loss=True, memory_bank=None, use_checkpoint=False, training=True, hist_len=4):
    
        super().__init__()
        # self.tracking = tracking
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.hist_len = hist_len
        self.training = training
        self.backbone = backbone
        self.encoder = encoder # RT-DETRv2 encoder
        self.decoder = decoder # RT-DETRv2 decoder
        # self.track_embed = track_embed # QIM
        self.hidden_dim = decoder.hidden_dim  
        self.class_embed = nn.Linear(self.hidden_dim, num_classes)
        self.bbox_embed = MLP(self.hidden_dim, self.hidden_dim, 4, 3)
        self.refer_embed = nn.Linear(self.hidden_dim, 1) # this is referring branch
        self.num_feature_levels = num_feature_levels
        self.num_denoising = num_denoising

        self.use_checkpoint = use_checkpoint
        
        # Temporal Enhancement Module
        # self.STReasoner = SpatialTemporalReasoner(hist_len=hist_len)
        # self.hist_len = hist_len
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            self.input_proj.append(
                nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, self.hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(self.hidden_dim))
                ]))
            )
        # Custom initialization for extra feature levels
        # if num_feature_levels > len(in_channels):
        #     # Add layer for C5 -> P6
        #     self.input_proj.append(nn.Sequential(
        #         nn.Conv2d(in_channels[-1], self.hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
        #         nn.BatchNorm2d(self.hidden_dim)
        #     ))
        #     # Add layers for P6 -> P7, etc.
        #     for _ in range(num_feature_levels - len(in_channels) - 1):
        #         self.input_proj.append(nn.Sequential(
        #             nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
        #             nn.BatchNorm2d(self.hidden_dim)
        #         ))

        self.aux_loss = aux_loss # true

        # self.init_params_and_layers(hidden_dim)
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder

        self.txt_proj = FeatureResizer(
            input_feat_size=self.text_encoder.config.hidden_size,
            output_feat_size=self.hidden_dim,
            dropout=True,
        )

        self.fusion_module = VisionLanguageFusionModule(d_model=self.hidden_dim, nhead=8)
        self.text_pos = PositionEmbeddingSine1D(self.hidden_dim, normalize=True)

        # prior_prob = 0.01 # positive prior probability
        # bias_value = -math.log((1 - prior_prob) / prior_prob)
        # self.class_embed.bias.data = torch.ones(num_classes) * bias_value
        # nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        # nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
        # self.refer_embed.bias.data = torch.ones(1) * bias_value

        # num_pred = decoder.num_layers
        # nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)
        # self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
        # self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])

        # self.query_embed = nn.Embedding(num_queries, hidden_dim) #(300,512)
        # self.query_pos_embed = nn.Embedding(num_queries, hidden_dim) #(300,512)
        # self.ref_pts_embed = nn.Embedding(num_queries, 4)  # Learnable reference points [cx, cy, w, h]
        
        # if with_box_refine:
        #     self.transformer.decoder.bbox_embed = self.bbox_embed
        # else:
        #     self.transformer.decoder.bbox_embed = None
        
        # self.refer_embed = nn.ModuleList([self.refer_embed for _ in range(num_pred)])
        self.post_process = TrackerPostProcess()
        self.track_base = RuntimeTrackerBase()
        self.criterion = criterion
        self.memory_bank = memory_bank
        self.mem_bank_len = 0 if memory_bank is None else memory_bank.max_his_length
        
        # Cross-frame attention for temporal consistency
        self.cross_frame_attn = CrossFrameAttention(self.hidden_dim, num_heads=8)
        self.cross_frame_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        bias = bias_init_with_prob(0.02)
        """Initialize prediction heads and other modules."""
        nn.init.normal_(self.class_embed.weight, std=0.01)
        nn.init.constant_(self.class_embed.bias, bias)
        
        for layer in self.bbox_embed.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].weight, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias, 0)
        
        nn.init.normal_(self.refer_embed.weight, std=0.01)
        nn.init.constant_(self.refer_embed.bias, bias)
        
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight)
            if proj[0].bias is not None:
                nn.init.constant_(proj[0].bias, 0)
    
        if isinstance(self.cross_frame_attn, nn.Module):
            for p in self.cross_frame_attn.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        
        if isinstance(self.cross_frame_proj, nn.Linear):
            # Change to Zero Init to preserve pretrained features at the beginning
            nn.init.zeros_(self.cross_frame_proj.weight)
            nn.init.constant_(self.cross_frame_proj.bias, 0)

    def _generate_empty_tracks(self, batch_size=1):
        track_instances = Instances((1, 1))
        num_queries = self.num_queries
        dim = self.hidden_dim  # (300, 256)
        device = self.refer_embed.weight.device
        # query_embeds = self.query_embed.weight
        # query_pos_embeds = self.query_pos_embed.weight
        # ref_pts = self.ref_pts_embed.weight

        """Detection queries 3,3"""
        # track_instances.query_pos_embed = query_pos_embeds.clone().unsqueeze(0).repeat(batch_size, 1, 1)
        # track_instances.ref_pts = ref_pts.unsqueeze(0).repeat(batch_size, 1, 1).sigmoid()  # Learnable ref_pts, sigmoid to [0, 1]
        # track_instances.query_embed = query_embeds.clone().unsqueeze(0).repeat(batch_size, 1, 1) 

        """Tracking information 3,4"""
        track_instances.obj_idxes = torch.full((batch_size, num_queries), -1, dtype=torch.long, device=device) # id for tracks
        track_instances.matched_gt_idxes = torch.full((batch_size, num_queries), -1, dtype=torch.long, device=device)# matched gt indexes, for loss computation
        track_instances.disappear_time = torch.zeros((batch_size, num_queries), dtype=torch.long, device=device)# life cycle management
        track_instances.track_query_mask = torch.zeros((batch_size, num_queries), dtype=torch.bool, device=device)
        
        """Current frame information """   
        track_instances.iou = torch.ones((batch_size, num_queries), dtype=torch.float, device=device)
        track_instances.scores = torch.zeros((batch_size, num_queries), dtype=torch.float, device=device)
        track_instances.pred_boxes = torch.zeros((batch_size, num_queries, 4), dtype=torch.float, device=device)
        track_instances.pred_logits = torch.zeros((batch_size, num_queries, self.num_classes), dtype=torch.float, device=device)
        track_instances.pred_refers = torch.zeros((batch_size, num_queries, 1), dtype=torch.float, device=device)
        # track_instances.track_scores = torch.zeros((batch_size, num_queries), dtype=torch.float, device=device)
        """Cache for current frame information, loading temporary data for qim"""
        track_instances.cache_scores = torch.zeros((batch_size, num_queries), dtype=torch.float, device=device)
        track_instances.cache_pred_boxes = torch.zeros((batch_size, num_queries, 4), dtype=torch.float, device=device)
        track_instances.cache_pred_logits = torch.zeros((batch_size, num_queries, self.num_classes), dtype=torch.float, device=device)
        track_instances.cache_pred_refers = torch.zeros((batch_size, num_queries, 1), dtype=torch.float, device=device)

        # embedding 
        track_instances.hist_embeds = torch.zeros(
            (batch_size, num_queries, self.hist_len, dim), dtype=torch.float, device=device)
        # padding mask, follow MultiHeadAttention, 1 indicates padded
        track_instances.hist_padding_masks = torch.ones(
            (batch_size, num_queries, self.hist_len), dtype=torch.bool, device=device)

        track_instances.output_embedding = torch.zeros((batch_size, num_queries, dim), device=device)

        if self.memory_bank is not None:
            mem_bank_len = self.mem_bank_len
            track_instances.mem_bank = torch.zeros((batch_size, num_queries, mem_bank_len, dim), dtype=torch.float, device=device)
            track_instances.mem_padding_mask = torch.ones((batch_size, num_queries, mem_bank_len), dtype=torch.bool, device=device)

        track_instances.save_period = torch.zeros((batch_size, num_queries), dtype=torch.float, device=device)
        
        # Cross-frame queries for temporal consistency
        track_instances.cross_frame_queries = torch.zeros((batch_size, num_queries, dim), dtype=torch.float, device=device)
        track_instances.is_first_frame = torch.ones(batch_size, dtype=torch.bool, device=device)

        return track_instances

    def clear(self):
        self.track_base.clear()

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
            return [{'pred_logits': a, 'pred_boxes': b}
                    for a, b in zip(outputs_class, outputs_coord)]

    # MobileClipv2
    # def forward_text(self, text_queries, device):
        
    #     tokenized_queries = self.tokenizer(text_queries).to(device)
    #     x = self.text_encoder.token_embedding(tokenized_queries)
    #     x = x + self.text_encoder.positional_embedding[:x.size(1)]
    #     x = x.permute(1, 0, 2)  # NLD -> LND
    #     x = self.text_encoder.transformer(x)
    #     x = self.text_encoder.ln_final(x)
    #     text_features = x.permute(1, 0, 2)  # LND -> NLD
        
    #     text_features = self.txt_proj(text_features)
    #     text_pad_mask = tokenized_queries.eq(0).bool() # 0 is usually eot or pad in CLIP

    #     return text_features, text_pad_mask
    
    def forward_text(self, text_queries, device):
        tokenized_queries = self.tokenizer.batch_encode_plus(text_queries, padding="longest", return_tensors='pt').to(device)
        # with torch.inference_mode(mode=self.freeze_text_encoder):
        encoded_text = self.text_encoder(**tokenized_queries)
        # Transpose memory because pytorch's attention expects sequence first
        text_features = encoded_text.last_hidden_state.clone()
        text_features = self.txt_proj(text_features)  # change text embeddings dim to model dim
        text_pad_mask = tokenized_queries.attention_mask.ne(1).bool()  # [B, S]

        return text_features, text_pad_mask

    def _forward_single_image(self, samples, gt_instances_i = None, track_instances = None, text_features_inputs = None):
        features, pos = self.backbone(samples)
        
        # Extract linguistic features
        text_word_features, text_word_mask = text_features_inputs
        
        text_pos = self.text_pos(NestedTensor(text_word_features, text_word_mask)).permute(2, 0, 1)
        text_word_features = text_word_features.permute(1, 0, 2)

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src_proj_l = self.input_proj[l](feat.tensors)
            
            # vision and language fusion
            n, c, h, w = src_proj_l.shape
            src_proj_l = rearrange(src_proj_l, 'b c h w -> (h w) b c')
            src_proj_l = self.fusion_module(tgt=src_proj_l,
                                            memory=text_word_features,
                                            memory_key_padding_mask=text_word_mask,
                                            pos=text_pos,
                                            query_pos=None
                                            )
            src_proj_l = rearrange(src_proj_l, '(h w) b c -> b c h w', h=h, w=w)
            srcs.append(src_proj_l)
            masks.append(feat.mask)

        # if self.num_feature_levels > len(srcs):
        #     _len_srcs = len(srcs)
        #     for l in range(_len_srcs, self.num_feature_levels):
        #         if l == _len_srcs:
        #             src = self.input_proj[l](features[-1].tensors)
        #         else:
        #             src = self.input_proj[l](srcs[-1])
                
        #         n, c, h, w = src.shape
        #         src = rearrange(src, 'b c h w -> (h w) b c')
        #         src = self.fusion_module(tgt=src,
        #                                  memory=text_word_features,
        #                                  memory_key_padding_mask=text_word_mask,
        #                                  pos=text_pos,
        #                                  query_pos=None
        #                                  )
        #         src = rearrange(src, '(h w) b c -> b c h w', h=h, w=w)

        #         srcs.append(src)
        #         masks.append(torch.zeros((h, w), dtype=torch.bool, device=feat.device))

        # RT-DETRv2 style: anchor-based detection without reference points refinement
        memories = self.encoder(srcs)
        # queries, ref_pts_last, dec_out_bboxes, dec_out_logits, enc_topk_bboxes_list, enc_topk_logits_list = self.decoder(memories)
        transformer_outs = self.decoder(memories, gt_instances_i)
        cross_query = track_instances.cross_frame_queries
        
        # Determine Reference Points based on frame index
        if track_instances.is_first_frame[0] :
            track_instances.is_first_frame = torch.zeros_like(
                track_instances.is_first_frame, dtype=torch.bool, device=memories[0].device)
            cross_query = transformer_outs['queries'][-1]
            reference_points = transformer_outs['ref_pts_last']
        else:
            cross_query = self.cross_frame_attn(cross_query, transformer_outs['queries'][-1])
            # Use previous frame's predicted boxes as reference points for the current frame
            # We detach to prevent gradients from flowing into the reference points (stabilize training)
            reference_points = track_instances.pred_boxes.detach()

        cross_query = cross_query + self.cross_frame_proj(cross_query)
        output_logits = self.class_embed(cross_query)
        bbox_offsets = self.bbox_embed(cross_query)
        if reference_points.shape[-1] == 4:
            output_coords = F.sigmoid(bbox_offsets + inverse_sigmoid(reference_points))
        elif reference_points.shape[-1] == 2:
            # If reference points are 2D (cx, cy), only adjust the first 2 coordinates
            bbox_offsets[..., :2] += inverse_sigmoid(reference_points)
            output_coords = F.sigmoid(bbox_offsets)
        else:
            # Fallback (should not happen in RT-DETR usually)
            output_coords = F.sigmoid(bbox_offsets)

        output_refers = F.sigmoid(self.refer_embed(cross_query))
        # outputs_classes = []
        # outputs_coords = []
        # outputs_refers = []
        # out_logit = 
        # for lvl in range(queries.shape[0]):
        #     outputs_refer = self.refer_embed[lvl](queries[lvl]).sigmoid()
        #     # outputs_classes.append(outputs_class)
        #     # outputs_coords.append(outputs_coord)
        #     outputs_refers.append(outputs_refer)
        
        # outputs_class = torch.stack(outputs_classes) 
        # outputs_coord = torch.stack(outputs_coords) 
        # outputs_refer = torch.stack(outputs_refers)
        # if init_reference.shape[-1] == 4:
        #     ref_pts_all = torch.cat([init_reference[None], inter_references], dim=0)
        # else:
        #     ref_pts_all = torch.cat([init_reference[None], inter_references[:, :, :, :2]], dim=0)

        # last_query_embeds = track_instances.query_embeds.clone()
        out = {
            'pred_logits': output_logits,
            'pred_boxes': output_coords,
            'pred_refers': output_refers,
            'ref_pts': transformer_outs['ref_pts_last'],
            'query_feats': cross_query,
            'text_word_features': text_word_features,
            'text_word_mask': text_word_mask,
            'text_pos': text_pos
        }
        # out['pred_refers'] = outputs_refer[-1]
        # out['queries'] = queries[-1]
        # out['ref_pts'] = ref_pts_last[-1]

        if self.training and self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(transformer_outs['dec_out_logits'], transformer_outs['dec_out_bboxes'])
            out['enc_aux_outputs'] = self._set_aux_loss(transformer_outs['enc_topk_logits_list'], transformer_outs['enc_topk_bboxes_list'])
            if 'dn_out_logits' in transformer_outs:
                out['dn_aux_outputs'] = self._set_aux_loss(transformer_outs['dn_out_logits'], transformer_outs['dn_out_bboxes'])
            else:
                out['dn_aux_outputs'] = []
            out['dn_meta'] = transformer_outs.get('dn_meta', None)
        
        # out['text_word_mask'] = text_word_mask 
        # out['text_pos'] = text_pos 
        # out['text_word_features'] = text_word_features 
        return out


    def _post_process_single_image(self, frame_res, track_instances, is_last):
        # frame_res['track_instances'] = track_instances
        # text_result = {
        #     'text_word_mask':frame_res.pop('text_word_mask'),
        #     'text_pos':frame_res.pop('text_pos'),
        #     'text_word_features':frame_res.pop('text_word_features')
        # }
        if self.training:
            # track id will be assigned by the mather.
            # Loss computation for detection
            frame_res['track_instances'] = track_instances
            self.criterion.match_for_single_frame(frame_res)
        
        # if self.memory_bank is not None: #False
        #     track_instances = self.memory_bank(track_instances)
        #     if self.training:
        #         self.criterion.calc_loss_for_track_scores(track_instances)
        
        if self.training:
            # self.STReasoner(track_instances,text_result,training=True)
            # self.criterion.calc_iou(track_instances)
            # self.criterion.loss_hist_reasoning(track_instances)
            self.frame_summarization(track_instances, tracking=False)
            # frame_res['pred_logits'] = track_instances.pred_logits
            # frame_res['pred_boxes'] = track_instances.pred_boxes
            # frame_res['pred_refers'] = track_instances.pred_refers
        else:
            # self.STReasoner(track_instances,text_result,training=False)
            self.frame_summarization(track_instances,tracking=True)
            self.track_base.update(track_instances)
        
        # tmp = {}
        # tmp['init_track_instances'] = self._generate_empty_tracks(len(track_instances))
        # tmp['track_instances'] = track_instances
        # if not is_last:
        #     out_track_instances = self.track_embed(tmp)
        #     frame_res['track_instances'] = out_track_instances
        # else:
        #     frame_res['track_instances'] = None
        return frame_res

    @torch.no_grad()
    def inference_single_image(self, img, sentence, ori_img_size, track_instances=None):
        if not isinstance(img, NestedTensor):
            img = nested_tensor_from_tensor_list(img)
        if track_instances is None:
            track_instances = self._generate_empty_tracks()
        
        # Optimization: Compute text features once
        text_features_inputs = self.forward_text(sentence, img.tensors.device)
        res = self._forward_single_image(img, track_instances=track_instances, text_features_inputs=text_features_inputs)
        track_instances = self.load_detection_output_into_cache(track_instances,res)
        res = self._post_process_single_image(res, track_instances, False)

        track_instances = res['track_instances']
        
        # Fix: Clone track_instances for post-processing to avoid modifying state for next frame
        # We need to keep 'track_instances' intact for the next frame iteration.
        import copy
        output_track_instances = copy.deepcopy(track_instances)
        output_track_instances = self.post_process(output_track_instances, ori_img_size)
        
        ret = {'track_instances': output_track_instances, 'track_instances_state': track_instances}
        
        if 'ref_pts' in res:
            ref_pts_normalized = res['ref_pts']
            img_h, img_w = ori_img_size
            scale_fct = torch.Tensor([img_w, img_h]).to(ref_pts_normalized)
            ref_pts_pixel = ref_pts_normalized * scale_fct[None]
            ret['ref_pts'] = ref_pts_pixel
        return ret

    # def init_params_and_layers(self,hidden_dim):
    #     """Generate the instances for tracking, especially the object queries
    #     """
    #     # query initialization for detection
    #     # reference points, mapping fourier encoding to embed_dims
    #     if self.tracking:
    #         self.query_feat_embedding = nn.Embedding(self.num_queries,hidden_dim)
    #         nn.init.zeros_(self.query_feat_embedding.weight)
    
    def load_detection_output_into_cache(self, track_instances:Instances, out):
        """ Load the output of the detection head into the track_instances cache (inplace)
        """
        query_feats = out.pop('query_feats')
        # query_embeds = out.pop('query_embeds')
        track_scores = out['pred_logits'].sigmoid().max(dim=-1).values
        track_instances.cross_frame_queries = query_feats.clone() 
        track_instances.cache_scores = track_scores.clone()
        track_instances.cache_pred_logits = out['pred_logits'].clone() 
        track_instances.cache_pred_boxes = out['pred_boxes'].clone() 
        track_instances.cache_pred_refers = out['pred_refers'].clone()
        return track_instances

    def frame_summarization(self, track_instances, tracking=True):
        """ Load the results after spatial-temporal reasoning into track instances
        """
        track_instances.scores = track_instances.cache_scores
        track_instances.pred_logits = track_instances.cache_pred_logits
        track_instances.pred_refers = track_instances.cache_pred_refers 
        track_instances.pred_boxes = track_instances.cache_pred_boxes
        return track_instances

    # @autocast()
    def forward(self, data: dict):
        # data_dict = copy.deepcopy(data)
        if self.training:
            self.criterion.initialize_for_single_clip(data['gt_instances'], data['dataset_name'])
        frames = data['imgs']  # list of Tensor.
        sentences = data['sentences']
        # self.sentences_len = len(sentences)
        outputs = {
            'pred_logits': [],
            'pred_boxes': [],
            'pred_refers': [],
        }

        if not isinstance(sentences, list):
            sentences = [sentences]
            frames = [frame if isinstance(frame, list) else [frame] for frame in frames]
        else:
            frames = [list(frame_batch) for frame_batch in zip(*frames)]
        
        batch_size = len(frames[0])
        track_instances = self._generate_empty_tracks(batch_size)
        
        # Optimization: Compute text features once for the whole clip/batch
        # Assuming sentences are the same for the whole clip or handled per batch
        # If sentences vary per frame, this needs adjustment, but typically for RMOT they are per-clip.
        # We use the device of the first frame's tensor
        device = frames[0][0].device if isinstance(frames[0][0], torch.Tensor) else frames[0].tensors.device
        text_features_inputs = self.forward_text(sentences, device)

        keys = list(track_instances._fields.keys())
        for frame_index, frame in enumerate(frames):
            # frame.requires_grad = False
            is_last = frame_index == len(frames) - 1
            if self.use_checkpoint and frame_index < len(frames) - 1:
                def fn(*args, frame_index=frame_index):
                    frame_list = args[:batch_size]
                    instance_args = args[batch_size:batch_size + len(keys)]
                    text_args = args[batch_size + len(keys):]

                    frame = nested_tensor_from_tensor_list(list(frame_list))
                    tmp = Instances((1, 1), **dict(zip(keys, instance_args)))
                    gt_instances_for_batch = [data['gt_instances'][batch_idx][frame_index] for batch_idx in range(batch_size)]
                    frame_res = self._forward_single_image(frame, gt_instances_for_batch, tmp, text_args)
                    
                    return_values = [
                        frame_res['pred_logits'],
                        frame_res['pred_boxes'],
                        frame_res['pred_refers'],
                        frame_res['ref_pts'],
                        frame_res['query_feats'],
                        frame_res['text_word_mask'],
                        frame_res['text_pos'],
                        frame_res['text_word_features'],
                    ]
                    
                    if self.training and self.aux_loss:
                        aux_outputs = frame_res.get('aux_outputs', [])
                        enc_aux_outputs = frame_res.get('enc_aux_outputs', [])
                        dn_aux_outputs = frame_res.get('dn_aux_outputs', [])
                        dn_meta = frame_res.get('dn_meta', None)
                        
                        dn_valid_flag = torch.tensor(1.0 if dn_meta is not None else 0.0, device=frame_res['pred_logits'].device)
                        return_values.append(dn_valid_flag)

                        if dn_meta is not None:
                            for idx in dn_meta['dn_positive_idx']:
                                return_values.append(idx)
                            return_values.append(dn_meta['dn_num_group'])
                        
                        for enc_aux in enc_aux_outputs:
                            return_values.extend([enc_aux['pred_logits'], enc_aux['pred_boxes']])
                        
                        for aux in aux_outputs:
                            return_values.extend([aux['pred_logits'], aux['pred_boxes']])
                        
                        for dn_aux in dn_aux_outputs:
                            return_values.extend([dn_aux['pred_logits'], dn_aux['pred_boxes']])
                    
                    return tuple(return_values)

                args = frame + [track_instances.get(k) for k in keys] + list(text_features_inputs)
                params = tuple((p for p in self.parameters() if p.requires_grad))
                tmp = checkpoint.CheckpointFunction.apply(fn, len(args), *args, *params)
                
                base_idx = 8
                
                if self.training and self.aux_loss:

                    dn_valid_flag = tmp[base_idx]
                    base_idx += 1
                    is_dn_valid = (dn_valid_flag.item() > 0.5)

                    if self.num_denoising > 0 and is_dn_valid:
                        dn_positive_idx = []
                        for batch_idx in range(batch_size):
                            dn_positive_idx.append(tmp[base_idx])
                            base_idx += 1
                        dn_num_group = tmp[base_idx]
                        base_idx += 1
                        dn_meta = {
                            'dn_positive_idx': dn_positive_idx,
                            'dn_num_group': dn_num_group,
                        }
                    else:
                        dn_meta = None

                    enc_aux_outputs = []
                    enc_aux_len = self.encoder.num_encoder_layers
                    for i in range(enc_aux_len):
                        enc_aux_outputs.append({
                            'pred_logits': tmp[base_idx + i*2],
                            'pred_boxes': tmp[base_idx + i*2 + 1]
                        })
                    base_idx += enc_aux_len * 2
                
                    aux_outputs = []
                    aux_len = self.decoder.num_layers
                    for i in range(aux_len):
                        aux_outputs.append({
                            'pred_logits': tmp[base_idx + i*2],
                            'pred_boxes': tmp[base_idx + i*2 + 1],
                        })
                    base_idx += aux_len * 2
                
                    dn_aux_outputs = []
                    if self.num_denoising > 0 and is_dn_valid:
                        dn_aux_len = self.decoder.num_layers
                        for i in range(dn_aux_len):
                            dn_aux_outputs.append({
                                'pred_logits': tmp[base_idx + i*2],
                                'pred_boxes': tmp[base_idx + i*2 + 1],
                            })
                
                frame_res = {
                    'pred_logits': tmp[0],
                    'pred_boxes': tmp[1],
                    'pred_refers': tmp[2],
                    'ref_pts': tmp[3],
                    'query_feats': tmp[4],
                    'text_word_mask': tmp[5],
                    'text_pos': tmp[6],
                    'text_word_features': tmp[7],
                    'enc_aux_outputs': enc_aux_outputs,
                    'aux_outputs': aux_outputs,
                    'dn_aux_outputs': dn_aux_outputs,
                    'dn_meta': dn_meta,
                }
            else:
                frame = nested_tensor_from_tensor_list(frame)
                gt_instances_for_batch = [data['gt_instances'][batch_idx][frame_index] for batch_idx in range(batch_size)]
                frame_res = self._forward_single_image(frame, gt_instances_for_batch, track_instances, text_features_inputs)

            track_instances = self.load_detection_output_into_cache(track_instances, frame_res)
            frame_res = self._post_process_single_image(frame_res, track_instances, is_last)

            track_instances = frame_res['track_instances']
            outputs['pred_logits'].append(frame_res['pred_logits'])
            outputs['pred_boxes'].append(frame_res['pred_boxes'])
            outputs['pred_refers'].append(frame_res['pred_refers'])

        if not self.training:
            outputs['track_instances'] = track_instances
        else:
            outputs['losses_dict'] = self.criterion.losses_dict
        return outputs


def build(args):
    dataset_to_num_classes = {
        'e2e_rmot': 1,
        'e2e_dance': 1,
        'e2e_t2t': 1,
        'e2e_rvs': 1,
    }
    assert args.dataset_file in dataset_to_num_classes
    num_classes = dataset_to_num_classes[args.dataset_file]
    device = torch.device(args.device)

    # Build backbone using build_backbone() function
    backbone = build_backbone(args)

    encoder = build_RTDetrEncoderv2(args)
    decoder = build_RTDetrDecoderv2(args)
    # transformer = build_rtdetr_transformer(args)

    # Use MobileCLIP2-B with local weights
    # model_name = 'MobileCLIP2-B'
    # checkpoint_path = '/home/xjw/TempRMOT/MobileCLIP2-B/open_clip_pytorch_model.bin'
    
    # # Load model and then load local weights
    # clip_model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=checkpoint_path)
    # text_encoder = clip_model.text
    
    # tokenizer = open_clip.get_tokenizer(model_name)
    # text_dim = 512 # MobileCLIP2-B text dimension is also 512

    # freeze_text_encoder = True
    # if freeze_text_encoder:
    #     for p in text_encoder.parameters():
    #         p.requires_grad_(False)
    tokenizer = RobertaTokenizerFast.from_pretrained('./roberta-base', local_files_only=True)
    text_encoder = RobertaModel.from_pretrained('./roberta-base', local_files_only=True)
    freeze_text_encoder = True
    if freeze_text_encoder:
        for p in text_encoder.parameters():
            p.requires_grad_(False)


    hidden_dim = args.hidden_dim
    d_model = hidden_dim
    query_interaction_layer = build_query_interaction_layer(args, args.query_interaction_layer, hidden_dim, hidden_dim, hidden_dim*2)

    img_matcher = build_matcher(args)
    num_frames_per_batch = max(args.sampler_lengths) 
    weight_dict = {}
    for i in range(num_frames_per_batch):
        weight_dict.update({"frame_{}_loss_ce".format(i): args.cls_loss_coef,
                            'frame_{}_loss_bbox'.format(i): args.bbox_loss_coef,
                            'frame_{}_loss_giou'.format(i): args.giou_loss_coef,
                            'frame_{}_loss_refer'.format(i): args.refer_loss_coef,
                            # "frame_{}_temporal_loss_ce".format(i): args.cls_loss_coef,
                            # 'frame_{}_temporal_loss_bbox'.format(i): args.bbox_loss_coef,
                            # 'frame_{}_temporal_loss_giou'.format(i): args.giou_loss_coef,
                            # 'frame_{}_temporal_loss_refer'.format(i): args.refer_loss_coef,
                            })

    # TODO this is a hack
    if args.aux_loss:
        for i in range(num_frames_per_batch):
            for j in range(args.dec_layers):
                weight_dict.update({"frame_{}_aux{}_loss_ce".format(i, j): args.cls_loss_coef,
                                    'frame_{}_aux{}_loss_bbox'.format(i, j): args.bbox_loss_coef,
                                    'frame_{}_aux{}_loss_giou'.format(i, j): args.giou_loss_coef,
                                    'frame_{}_aux{}_loss_refer'.format(i, j): args.refer_loss_coef,
                                    })
            
        for i in range(num_frames_per_batch):
            for j in range(args.enc_layers):
                weight_dict.update({"frame_{}_enc{}_loss_ce".format(i, j): args.cls_loss_coef,
                                    'frame_{}_enc{}_loss_bbox'.format(i, j): args.bbox_loss_coef,
                                    'frame_{}_enc{}_loss_giou'.format(i, j): args.giou_loss_coef,
                                    })
            
        if args.num_denoising > 0:
            for i in range(num_frames_per_batch):
                for j in range(args.dec_layers):
                    weight_dict.update({"frame_{}_dn{}_loss_ce".format(i, j): args.cls_loss_coef,
                                        'frame_{}_dn{}_loss_bbox'.format(i, j): args.bbox_loss_coef,
                                        'frame_{}_dn{}_loss_giou'.format(i, j): args.giou_loss_coef,
                                        })
    if args.memory_bank_type is not None and len(args.memory_bank_type) > 0:
        memory_bank = build_memory_bank(args, d_model, hidden_dim, d_model * 2)
        for i in range(num_frames_per_batch):
            weight_dict.update({"frame_{}_track_loss_ce".format(i): args.cls_loss_coef})
    else:
        memory_bank = None
    losses = ['labels', 'boxes', 'refers']
    criterion = ClipMatcher(num_classes, matcher=img_matcher, weight_dict=weight_dict, losses=losses)
    criterion.to(device)
    postprocessors = {}
    model = TransRMOT(
        backbone,
        encoder,
        decoder,
        text_encoder,
        tokenizer,
        training=args.training,
        track_embed=query_interaction_layer,
        num_feature_levels=args.num_feature_levels,
        in_channels=[512, 1024, 2048],
        num_classes=num_classes,
        num_queries=args.num_queries,
        num_denoising=args.num_denoising,
        aux_loss=args.aux_loss,
        criterion=criterion,
        memory_bank=memory_bank,
        use_checkpoint=args.use_checkpoint,
        hist_len = args.hist_len,
    )
    return model, criterion, postprocessors
