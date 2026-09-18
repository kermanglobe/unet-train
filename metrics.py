import torch
import torch.nn.functional as F

def iou_score(pred, target, ignore_index=-1):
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

    iou = (intersection + 1e-7) / (pred_sum + target_sum - intersection + 1e-7)

    valid_class = (target_sum > 0).to(iou.dtype)
    denom = valid_class.sum().clamp(min=1.0)

    return (iou * valid_class).sum() / denom

def iou_soft_score(pred, target, ignore_index=-1):
    _, c, _, _ = pred.shape

    pred_soft = torch.softmax(pred, dim=1)
    target_one_hot = F.one_hot(target.long(), c).permute(0, 3, 1, 2).float()

    valid = (target != ignore_index).unsqueeze(1).to(pred_soft.dtype)
    pred_soft = pred_soft * valid
    target_one_hot = target_one_hot * valid

    intersection = torch.sum((pred_soft * target_one_hot), dim=(2,3))
    pred_sum = torch.sum(pred_soft, dim=(2,3))
    target_sum = torch.sum(target_one_hot, dim=(2,3))

    iou = (intersection + 1e-7) / (pred_sum + target_sum - intersection + 1e-7)

    valid_class = (target_sum > 0).to(iou.dtype)
    denom = valid_class.sum().clamp(min=1.0)

    return (iou * valid_class).sum() / denom

def combined_loss(pred, target):
    ce = F.cross_entropy(pred, target, reduction='mean')

    iou_value = iou_soft_score(pred, target)
    iou_loss = 1.0 - iou_value

    return ce + iou_loss