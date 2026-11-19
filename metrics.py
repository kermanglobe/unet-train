import torch
import torch.nn.functional as F


def gaussian_kernel(kernel_size=5, sigma=1.0):
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return g / g.sum()

def gaussian_smooth(target, gauss_kernel):
    _, c, _, _ = target.shape
    kernel_size = gauss_kernel.shape[0]
    padding = kernel_size // 2

    kernel_x = gauss_kernel.view(1, 1, 1, kernel_size).expand(c, 1, 1, kernel_size)
    kernel_y = gauss_kernel.view(1, 1, kernel_size, 1).expand(c, 1, kernel_size, 1)

    out = F.conv2d(target, kernel_x, padding=(0, padding), groups=c)
    out = F.conv2d(out, kernel_y, padding=(padding, 0), groups=c)

    return out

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

    target = target.long()
    pred = pred.float()
    weights = weights.float()
    pixel_weights = weights[target]

    pred_soft = F.log_softmax(pred, dim=1)

    ce = F.nll_loss(pred_soft, target, weight=weights, reduction='none')
    ce = ce.sum(dim=(1,2)) / pixel_weights.sum(dim=(1,2))
    pred_soft = pred_soft.exp()

    # soft IoU here
    # had to move there to avoid computing softmax twice
    selected = torch.gather(pred_soft, 1, target.unsqueeze(1)).squeeze(1)

    intersection = torch.zeros(b, c, device=device, dtype=pred_soft.dtype)
    intersection = intersection.scatter_add(1, target.reshape(b, -1), selected.reshape(b, -1))

    pred_sum = pred_soft.sum(dim=(2,3))

    target_flat = target.reshape(b, -1)
    target_sum = torch.zeros(b, c, device=device, dtype=pred_soft.dtype)
    target_sum = target_sum.scatter_add(1, target_flat,
                                        torch.ones(1, 1, device=device, dtype=pred_soft.dtype).expand_as(target_flat))

    union = pred_sum + target_sum - intersection

    iou_loss = (intersection + smooth) / (union + smooth)
    iou_loss = (iou_loss * weights.view(1, c)).sum(dim=1) / weights.sum()
    iou_loss = 1.0 - iou_loss

    return omega * ce + (1.0 - omega) * iou_loss

def combined_loss_gaussian(pred, target, weights : torch.Tensor, gauss_kernel, omega=0.5, smooth=1e-7):
    device = pred.device
    b, c, h, w = pred.shape

    target = target.long()
    pred = pred.float()
    weights = weights.float().view(1, c, 1, 1)

    zeros = torch.zeros_like(pred)
    target_soft = torch.scatter(zeros, 1, target.unsqueeze(1), 1.0)
    target_soft = gaussian_smooth(target_soft, gauss_kernel)

    pred_soft = F.log_softmax(pred, dim=1)
    weighted_target = target_soft * weights
    ce = -(weighted_target * pred_soft).sum(dim=(1,2,3))
    ce = ce / (weighted_target.sum(dim=(1,2,3)) + smooth)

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

def compute_train_loss_unet_gaussian(outputs, masks, weights : torch.Tensor, gauss_kernel, *, omega=0.5):
    main_output = outputs['main'].to(masks.device)
    loss = combined_loss_gaussian(main_output, masks, weights=weights, gauss_kernel=gauss_kernel, omega=omega).mean()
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

def compute_train_loss_unetpp_gaussian(outputs, masks, weights : torch.Tensor, gauss_kernel, *, 
                                       omega=0.5, 
                                       supervision_weights: torch.Tensor, gamma: float):
    main_output = outputs['main'].to(masks.device)
    aux_output = torch.stack(outputs['aux'], dim=0).to(masks.device)
    
    main_loss = combined_loss_gaussian(main_output, masks, weights=weights, gauss_kernel=gauss_kernel, omega=omega).mean()
    
    H, N = aux_output.shape[:2]
    masks_flat = masks.unsqueeze(0).expand_as(aux_output[:, :, 0])
    masks_flat = masks_flat.flatten(0, 1)
    aux_output = aux_output.flatten(0, 1)
    
    aux_batch = combined_loss_gaussian(aux_output, masks_flat, weights=weights, gauss_kernel=gauss_kernel, omega=omega).view(H, N)
    aux_loss = torch.clamp(supervision_weights[:, None] * aux_batch - gamma, min=0.0).mean()
    
    loss = main_loss + aux_loss

    return loss