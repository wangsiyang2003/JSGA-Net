import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


def dice_loss(inputs, targets, num_boxes):
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_boxes

def weighted_sigmoid_ce_loss(inputs, targets, num_boxes, *, foreground_weight=1.1, background_weight=0.9):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    weight_mask = targets * foreground_weight + (1.0 - targets) * background_weight
    weighted_loss = loss * weight_mask
    return weighted_loss.mean(1).sum() / num_boxes

class Loss(nn.Module):
    def __init__(self, prior_weight=2.0, *, bce_weight=7.0, dice_weight=3.0,
                 match_weight=2.0, chief_weight=2.0, cls_weight=2.0, temperature=0.07,
                 foreground_weight=1.1, background_weight=0.9):
        super().__init__()
        self.temperature = temperature
        self.pixel_weights = dict(foreground_weight=foreground_weight, background_weight=background_weight)
        
        self.weight_dict = {
            'loss_ce': bce_weight, 
            'loss_dice': dice_weight,
            'loss_match': match_weight,
            'loss_chief': chief_weight,
            'loss_prior': prior_weight,
            'loss_cls_head': cls_weight
        }

    def forward(self, output, target, aux_dict): 
        if target.dim() == 3:
            target = target.unsqueeze(1)
        target_float = target.float()
        target_masks_flat = target_float.view(target.shape[0], -1)
        num_boxes = target.shape[0]

        total_loss = 0

        multi_masks_up = aux_dict['masks']
        for i, mask_pred in enumerate(multi_masks_up):
            mask_pred_flat = mask_pred.view(mask_pred.shape[0], -1)
            loss_ce = 0.0
            loss_dice = 0.0
            if self.weight_dict['loss_ce']:
                loss_ce = weighted_sigmoid_ce_loss(
                    mask_pred_flat, target_masks_flat, num_boxes, **self.pixel_weights
                ) * self.weight_dict['loss_ce']
            if self.weight_dict['loss_dice']:
                loss_dice = dice_loss(mask_pred_flat, target_masks_flat, num_boxes) * self.weight_dict['loss_dice']
            total_loss += (loss_ce + loss_dice)


        intermediate_queries = aux_dict['intermediate_queries']
        word_mask = aux_dict['word_mask']
        local_B = target.shape[0]
        chief_weight = self.weight_dict['loss_chief']
        match_weight = self.weight_dict['loss_match']
        if chief_weight:
            all_chief_texts_norm = F.normalize(aux_dict['chief_text'].detach(), p=2, dim=-1)
            rank = 0
            if dist.is_initialized():
                gathered_chief = [torch.zeros_like(all_chief_texts_norm) for _ in range(dist.get_world_size())]
                dist.all_gather(gathered_chief, all_chief_texts_norm)
                all_chief_texts_norm = torch.cat(gathered_chief, dim=0)
                rank = dist.get_rank()
        if match_weight:
            scout_texts_norm = F.normalize(aux_dict['scout_texts'].detach(), p=2, dim=-1)

        for layer_idx, q_feat_snapshot in enumerate(intermediate_queries):
            
            q_feat_snapshot = q_feat_snapshot.permute(1, 0, 2)
            
            if chief_weight:
                chief_query_norm = F.normalize(q_feat_snapshot[:, 0, :], p=2, dim=-1)
                chief_logits = torch.matmul(chief_query_norm, all_chief_texts_norm.T) / self.temperature
                chief_targets = torch.arange(local_B, dtype=torch.long, device=chief_logits.device) + rank * local_B
                total_loss += F.cross_entropy(chief_logits, chief_targets) * chief_weight
            
            if match_weight and q_feat_snapshot.shape[1] > 1:
                scout_queries = q_feat_snapshot[:, 1:, :]
                scout_queries_norm = F.normalize(scout_queries, p=2, dim=-1)
                
                match_logits = torch.matmul(scout_queries_norm, scout_texts_norm.transpose(-1, -2)) / self.temperature
                L = match_logits.shape[1]
                match_targets = torch.arange(L, dtype=torch.long, device=match_logits.device).unsqueeze(0).expand(local_B, -1)
                
                loss_scouts_raw = F.cross_entropy(
                    match_logits.reshape(-1, L), 
                    match_targets.reshape(-1), 
                    reduction='none'
                ).reshape(local_B, L)
                
                if word_mask is not None:
                    scout_mask = word_mask[:, 1:]
                    loss_scouts = (loss_scouts_raw * scout_mask).sum() / (scout_mask.sum() + 1e-6)
                else:
                    loss_scouts = loss_scouts_raw.mean()
                    
                total_loss += loss_scouts * match_weight


        if self.weight_dict['loss_prior'] and aux_dict.get('spatial_maps') is not None:
            spatial_maps = aux_dict['spatial_maps']
            loss_prior_total = 0.0
            valid_maps_count = 0
            
            for spatial_map in spatial_maps:
                if spatial_map is None: continue
                
                map_resized = F.interpolate(spatial_map, size=target.shape[-2:], mode='bilinear', align_corners=False)
                map_flat = map_resized.flatten(1) 
                
                map_logits = torch.logit(map_flat.clamp(1e-6, 1.0 - 1e-6))
                
                loss_prior_layer = weighted_sigmoid_ce_loss(
                    map_logits, target_masks_flat, num_boxes, **self.pixel_weights
                )
                
                loss_prior_total += loss_prior_layer
                valid_maps_count += 1
                
            if valid_maps_count > 0:
                loss_prior_mean = loss_prior_total / valid_maps_count
                total_loss += loss_prior_mean * self.weight_dict['loss_prior']

        if self.weight_dict['loss_cls_head'] and 'cls_preds' in aux_dict:
            cls_preds = aux_dict['cls_preds']
            loss_cls_total = 0.0
            
            target_confidence = torch.ones_like(cls_preds[0][:, 0, 0])
            
            for cls_p in cls_preds:
                fg_logit = cls_p[:, 0, 0] 
                
                loss_cls_total += F.binary_cross_entropy_with_logits(fg_logit, target_confidence)
                
            loss_cls_mean = loss_cls_total / len(cls_preds)
            total_loss += loss_cls_mean * self.weight_dict['loss_cls_head']

        return total_loss
