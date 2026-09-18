import torch
import torch.nn.functional as F

def intersection_union(pred, target, ignore_index=-1):
    _, c, _, _ = pred.shape

    pred = torch.argmax(pred, dim=1)
    pred_one_hot = F.one_hot(pred.long(), c).permute(0, 3, 1, 2).float()
    target_one_hot = F.one_hot(target.long(), c).permute(0, 3, 1, 2).float()

    valid = (target != ignore_index).unsqueeze(1).to(pred_one_hot.dtype)
    pred_one_hot = pred_one_hot * valid
    target_one_hot = target_one_hot * valid

    intersection = torch.sum((pred_one_hot * target_one_hot), dim=(2,3))
    pred_sum = torch.sum(pred_one_hot, dim=(2,3))
    target_sum = torch.sum(target_one_hot, dim=(2,3))

    union = pred_sum + target_sum - intersection

    return intersection, union

def intersect_union_soft(pred, target, ignore_index=-1):
    _, c, _, _ = pred.shape

    pred_soft = torch.softmax(pred, dim=1)
    target_one_hot = F.one_hot(target.long(), c).permute(0, 3, 1, 2).float()

    valid = (target != ignore_index).unsqueeze(1).to(pred_soft.dtype)
    pred_soft = pred_soft * valid
    target_one_hot = target_one_hot * valid

    intersection = torch.sum((pred_soft * target_one_hot), dim=(2,3))
    pred_sum = torch.sum(pred_soft, dim=(2,3))
    target_sum = torch.sum(target_one_hot, dim=(2,3))

    union = pred_sum + target_sum - intersection

    return intersection, union

def iou(intersection, union, smooth=1e-7):
    return (intersection + smooth) / (union + smooth)

def combined_loss(pred, target, ignore_index=-1):
    ce = F.cross_entropy(pred, target, reduction='none', ignore_index=ignore_index)

    valid = (target != ignore_index)
    ce = ce.sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp_min(1)

    intersection, union = intersect_union_soft(pred, target, ignore_index=ignore_index)
    iou_loss = iou(intersection, union)
    iou_loss = (1.0 - iou_loss).mean(dim=1)

    return ce + iou_loss