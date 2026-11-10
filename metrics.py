import torch
import torch.nn.functional as F


def confusion_matrix(pred, target, ignore_index=-1):
    device = pred.device
    _, c, _, _ = pred.shape

    valid = (target != ignore_index).to(device)

    selected = pred.argmax(dim=1).to(device)
    selected = selected[valid]
    target = target[valid]

    indices = (target * c + selected).to(device)
    bin_counts = torch.zeros(c * c, device=device, dtype=torch.int64)
    bin_counts = bin_counts.scatter_add(0, indices, torch.ones_like(indices, dtype=torch.int64)).to(device)
    bin_counts = bin_counts.reshape(c, c)

    return bin_counts

def combined_loss(pred, target, smooth=1e-7, ignore_index=-1):
    device = pred.device
    b, c, _, _ = pred.shape

    valid = (target != ignore_index).to(device).to(pred.dtype)
    pred_soft = torch.log_softmax(pred, dim=1).to(device)

    ce = F.nll_loss(pred_soft, target, ignore_index=ignore_index, reduction='none').to(device)
    ce = (ce.sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp_min(1.0)).to(device)
    pred_soft = pred_soft.exp().to(device)

    # soft IoU here
    # had to move there to avoid computing softmax twice
    selected = torch.gather(pred_soft, 1, target.unsqueeze(1)).squeeze(1)
    selected *= valid

    intersection = torch.zeros(b, c, device=device, dtype=pred_soft.dtype)
    intersection = intersection.scatter_add(1, target.reshape(b, -1), selected.reshape(b, -1)).to(device)

    pred_sum = torch.einsum('bchw,bhw->bc', pred_soft, valid.to(pred_soft.dtype)).to(device)

    target_sum = torch.zeros(b, c, device=device, dtype=pred_soft.dtype)
    target_sum = target_sum.scatter_add(1, target.reshape(b, -1), valid.view(b, -1)).to(device)

    union = (pred_sum + target_sum - intersection).to(device)

    iou_loss = ((intersection + smooth) / (union + smooth)).to(device)
    iou_loss = (1.0 - iou_loss).mean(dim=1)

    return ce + iou_loss

def compute_train_loss_unet(outputs, masks, *, ignore_idx: int):
    loss = combined_loss(outputs['main'], masks, ignore_index=ignore_idx).mean()
    return loss

def compute_train_loss_unetpp(outputs, masks, *, ignore_idx: int, supervision_weights: torch.Tensor, gamma: float):
    main_output = outputs['main']
    aux_output = outputs['aux']
    
    main_loss = combined_loss(main_output, masks, ignore_index=ignore_idx).mean()
    
    aux = torch.stack(aux_output, dim=0)
    H, N = aux.shape[:2]
    masks_flat = masks.unsqueeze(0).expand_as(aux[:, :, 0])
    masks_flat = masks_flat.flatten(0, 1)
    aux = aux.flatten(0, 1)
    
    aux_batch = combined_loss(aux, masks_flat, ignore_index=ignore_idx).view(H, N)
    aux_loss = torch.clamp(supervision_weights[:, None] * aux_batch - gamma, min=0.0).mean()
    
    loss = main_loss + aux_loss

    return loss