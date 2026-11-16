import torch
import torch.nn.functional as F


def gaussian_kernel(size=5, sigma=1.0):
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    kernel = g[:, None] * g[None, :]
    return kernel[None, None]

def gaussian_smooth(target, size=5, sigma=1.0):
    _, c, _, _ = target.shape
    kernel = gaussian_kernel(size, sigma).to(target.device, target.dtype)
    kernel = kernel.expand(c, 1, size, size)
    return F.conv2d(target, kernel, padding=size // 2, groups=c)

def confusion_matrix(pred, target):
    device = pred.device
    _, c, _, _ = pred.shape

    selected = pred.argmax(dim=1).to(device)

    indices = (target.long() * c + selected).to(device)
    bin_counts = torch.zeros(c * c, device=device, dtype=torch.int64)
    bin_counts = bin_counts.scatter_add(0, indices.view(-1), torch.ones_like(indices, dtype=torch.int64).view(-1)).to(device)
    bin_counts = bin_counts.reshape(c, c)

    return bin_counts

def combined_loss(pred, target, weights : torch.Tensor, omega=0.5, smooth=1e-7):
    device = pred.device
    b, c, h, w = pred.shape

    pred_soft = torch.log_softmax(pred, dim=1)

    ce = F.nll_loss(pred_soft, target, weight=weights, reduction='none')
    ce = ce.mean(dim=(1,2))
    pred_soft = pred_soft.exp()

    # soft IoU here
    # had to move there to avoid computing softmax twice
    selected = torch.gather(pred_soft, 1, target.unsqueeze(1)).squeeze(1)

    intersection = torch.zeros(b, c, device=device, dtype=pred_soft.dtype)
    intersection = intersection.scatter_add(1, target.reshape(b, -1), selected.reshape(b, -1))

    pred_sum = torch.einsum('bchw->bc', pred_soft)

    target_sum = torch.zeros(b, c, device=device, dtype=pred_soft.dtype)
    target_sum = target_sum.scatter_add(1, target.reshape(b, -1), torch.ones_like(target, dtype=pred_soft.dtype).reshape(b, -1))

    union = pred_sum + target_sum - intersection

    iou_loss = (intersection + smooth) / (union + smooth)
    iou_loss = (iou_loss * weights.view(1, c)).sum(dim=1) / weights.sum()
    iou_loss = 1.0 - iou_loss

    return omega * ce + (1.0 - omega) * iou_loss

def combined_loss_gaussian(pred, target, weights : torch.Tensor, omega=0.5, size=5, sigma=1.0, smooth=1e-7):
    device = pred.device
    b, c, h, w = pred.shape

    pred_soft = torch.log_softmax(pred, dim=1)
    zeros = torch.zeros_like(pred, device=device, dtype=pred.dtype)
    target_soft = torch.scatter(zeros, 1, target.unsqueeze(1).long(), 1.0)
    target_soft = gaussian_smooth(target_soft, size=size, sigma=sigma)

    ce = -(target_soft * pred_soft * weights.view(1, c, 1, 1)).sum(dim=1)
    ce = ce.mean(dim=(1,2))
    pred_soft = pred_soft.exp()

    intersection = (pred_soft * target_soft).sum(dim=(2,3))
    pred_sum = pred_soft.sum(dim=(2,3))
    target_sum = target_soft.sum(dim=(2,3))

    union = pred_sum + target_sum - intersection

    iou_loss = (intersection + smooth) / (union + smooth)
    iou_loss = (iou_loss * weights.view(1, c)).sum(dim=1) / weights.sum()
    iou_loss = 1.0 - iou_loss

    return omega * ce + (1.0 - omega) * iou_loss

def compute_train_loss_unet(outputs, masks, weights : torch.Tensor, *, omega=0.5):
    main_output = outputs['main'].to(masks.device)
    loss = combined_loss(main_output, masks, weights=weights, omega=omega).mean()
    return loss

def compute_train_loss_unet_gaussian(outputs, masks, weights : torch.Tensor, *, omega=0.5, size=5, sigma=1.0):
    main_output = outputs['main'].to(masks.device)
    loss = combined_loss_gaussian(main_output, masks, weights=weights, omega=omega, size=size, sigma=sigma).mean()
    return loss

def compute_train_loss_unetpp(outputs, masks, weights : torch.Tensor, *, omega=0.5, supervision_weights: torch.Tensor, gamma: float):
    main_output = outputs['main'].to(masks.device)
    aux_output = torch.stack(outputs['aux'], dim=0).to(masks.device)
    
    main_loss = combined_loss(main_output, masks, weights=weights, omega=omega).mean()
    
    H, N = aux_output.shape[:2]
    masks_flat = masks.unsqueeze(0).expand_as(aux_output[:, :, 0])
    masks_flat = masks_flat.flatten(0, 1)
    aux_output = aux_output.flatten(0, 1)
    
    aux_batch = combined_loss(aux_output, masks_flat, weights=weights, omega=omega).view(H, N)
    aux_loss = torch.clamp(supervision_weights[:, None] * aux_batch - gamma, min=0.0).mean()
    
    loss = main_loss + aux_loss

    return loss

def compute_train_loss_unetpp_gaussian(outputs, masks, weights : torch.Tensor, *, omega=0.5, size=5, sigma=1.0, supervision_weights: torch.Tensor, gamma: float):
    main_output = outputs['main'].to(masks.device)
    aux_output = torch.stack(outputs['aux'], dim=0).to(masks.device)
    
    main_loss = combined_loss_gaussian(main_output, masks, weights=weights, omega=omega, size=size, sigma=sigma).mean()
    
    H, N = aux_output.shape[:2]
    masks_flat = masks.unsqueeze(0).expand_as(aux_output[:, :, 0])
    masks_flat = masks_flat.flatten(0, 1)
    aux_output = aux_output.flatten(0, 1)
    
    aux_batch = combined_loss_gaussian(aux_output, masks_flat, weights=weights, omega=omega, size=size, sigma=sigma).view(H, N)
    aux_loss = torch.clamp(supervision_weights[:, None] * aux_batch - gamma, min=0.0).mean()
    
    loss = main_loss + aux_loss

    return loss