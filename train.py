import dataset
import unet
import metrics

from sklearn.model_selection import KFold

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import os
import json
import argparse

import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="UNet Training Pipeline",
        description="Program for training UNet models for OCT images segmentation"
    )

    parser.add_argument('--compile', action='store_true', help='compiles PyTorch kernels')
    parser.add_argument('--batch', default=2, type=int, help='batch size')
    parser.add_argument('--epochs', default=75, type=int, help='epochs limit')
    parser.add_argument('--ignore', default=-1, type=int, help='class index to ignore')
    parser.add_argument('images', help='images directory')
    parser.add_argument('masks', help='masks directory')

    args = parser.parse_args()
    to_compile = args.compile
    image_paths = args.images
    mask_paths = args.masks
    batch_size = args.batch
    num_epochs = args.epochs
    ignore_idx = args.ignore

    torch.backends.cudnn.benchmark = True
    
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.OpticalDistortion(distort_limit=(-0.1, 0.1), p=0.5),
        A.GridDistortion(distort_limit=(-0.4, 0.4), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.5),
        A.Normalize(mean=0.0, std=1.0, max_pixel_value=255.0),
        ToTensorV2()
    ])

    clean_transform = A.Compose([
        A.Normalize(mean=0.0, std=1.0, max_pixel_value=255.0),
        ToTensorV2()
    ])

    print("Identifying device...")
    cuda = torch.cuda.is_available()
    device_type = 'cuda' if cuda else 'cpu'
    device = torch.device(device_type)
    print(f"Will use {device}")

    cpu_count = len(os.sched_getaffinity(0))
    workers_train = max(1, cpu_count // 2)
    workers_val = max(1, cpu_count // 2)

    num_samples = len(os.listdir(image_paths))

    if to_compile:
        metrics.combined_loss = torch.compile(metrics.combined_loss)
        metrics.intersection_union = torch.compile(metrics.intersection_union)
        metrics.iou = torch.compile(metrics.iou)

    kfold = KFold(n_splits=5, shuffle=True)

    scaler = torch.amp.GradScaler(device, enabled=cuda)

    for gamma in [0.0, 0.25, 0.5, 0.75]:
        for beta in [0.1, 0.25, 0.5, 0.75]:
            print(f"Training for gamma={gamma}, beta={beta}")

            for fold, (train_idx, test_idx) in enumerate(kfold.split(np.arange(num_samples))):
                print(f"Fold {fold + 1}")

                model = unet.UnetPP(in_channels=1, num_classes=3).to(device)
                #if to_compile:
                #    model = torch.compile(model)

                optimizer = optim.Adam(
                    model.parameters(), 
                    lr=1e-4,
                    weight_decay=1e-3
                )
                
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode='min',
                    factor=0.5,
                    patience=5,
                    threshold=1e-3,
                    min_lr=1e-7
                )

                print("Loading dataset...")

                train_dataset = dataset.OCTDataset(
                    image_paths,
                    mask_paths,
                    transform=train_transform,
                    indexes=train_idx
                )
                
                val_dataset = dataset.OCTDataset(
                    image_paths,
                    mask_paths,
                    transform=clean_transform,
                    indexes=test_idx
                )
                    
                train_loader = DataLoader(
                    train_dataset, 
                    batch_size=batch_size, 
                    shuffle=True, 
                    num_workers=workers_train, 
                    pin_memory=True, 
                    persistent_workers=True, 
                    prefetch_factor=2
                )
                val_loader = DataLoader(
                    val_dataset, 
                    batch_size=batch_size, 
                    shuffle=False, 
                    num_workers=workers_val, 
                    pin_memory=True, 
                    persistent_workers=True, 
                    prefetch_factor=2
                )

                best_iou = 0.0

                train_loss_history = []
                val_loss_history = []
                iou_score_history = []
                perclass_iou_history = []

                supervision_weights = torch.tensor([1.0, 1.0, 1.0]).to(device)

                print(f"Training the model, total epochs to train: {num_epochs}")
                
                for epoch in range(num_epochs):
                    model.train()
                    train_loss = 0.0
                    inv_train_size = 1.0 / len(train_dataset)
                    inv_val_size = 1.0 / len(val_dataset)
                    train_loss = torch.zeros((), device=device)
                    val_loss = torch.zeros((), device=device)
                    intersections = torch.zeros(3, device=device)
                    unions = torch.zeros(3, device=device)

                    for images, masks in train_loader:
                        images = images.to(device, non_blocking=True)
                        masks = masks.to(device, non_blocking=True)
                        masks = masks.long()

                        optimizer.zero_grad()

                        batch_cur_sz = images.size(0)

                        with torch.autocast(device_type=device_type, enabled=cuda):
                            outputs = model(images)

                            main_loss = metrics.combined_loss(outputs[-1], masks, ignore_index=ignore_idx).mean()

                            aux = torch.stack(outputs[:-1], dim=0)
                            H, N = aux.shape[:2]
                            masks_flat = masks.unsqueeze(0).expand_as(aux[:, :, 0])
                            masks_flat = masks_flat.flatten(0, 1)
                            aux = aux.flatten(0, 1)

                            aux_batch = metrics.combined_loss(aux, masks_flat, ignore_index=ignore_idx).view(H, N)
                            aux_loss = torch.clamp(supervision_weights[:, None] * aux_batch - gamma, min=0.0).mean()

                            loss = main_loss + aux_loss
                            train_loss += loss.detach() * batch_cur_sz * inv_train_size

                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                
                    train_loss_history.append(train_loss.mean().item())
                
                    model.eval()
                
                    with torch.no_grad():
                        for images, masks in val_loader:
                            images, masks = images.to(device), masks.to(device).long()

                            batch_cur_sz = images.size(0)

                            with torch.autocast(device_type=device_type, enabled=cuda):
                                outputs = model(images)

                                main_loss = metrics.combined_loss(outputs[-1], masks, ignore_index=ignore_idx).mean()

                                aux = torch.stack(outputs[:-1], dim=0)
                                H, N = aux.shape[:2]
                                masks_flat = masks.unsqueeze(0).expand_as(aux[:, :, 0])
                                masks_flat = masks_flat.flatten(0, 1)
                                aux = aux.flatten(0, 1)

                                aux_batch = metrics.combined_loss(aux, masks_flat, ignore_index=ignore_idx).view(H, N)
                                aux_loss = torch.clamp(supervision_weights[:, None] * aux_batch - gamma, min=0.0).mean()

                                loss = main_loss + aux_loss
                                val_loss += loss.detach() * batch_cur_sz * inv_val_size

                            intersection, union = metrics.intersection_union(outputs[-1], masks)
                            
                            intersections += intersection
                            unions += union

                    supervision_weights = beta * supervision_weights

                    val_loss = val_loss.item()
                    iou_total = metrics.iou(intersections, unions)
                    avg_iou = iou_total.mean().item()
                    iou_total = iou_total.detach().cpu().tolist()

                    val_loss_history.append(val_loss)
                    iou_score_history.append(avg_iou)
                    perclass_iou_history.append(iou_total)

                    scheduler.step(val_loss)
                    current_lr = optimizer.param_groups[0]['lr']
                
                    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {avg_iou:.4f}, LR: {current_lr:.2e}")
                
                    if avg_iou > best_iou:
                        best_iou = avg_iou
                        torch.save(model.state_dict(), f'best_unetpp_{gamma}_{beta}.pth')

                report = {
                    "gamma": gamma,
                    "beta": beta,
                    "train_loss_history": train_loss_history,
                    "val_loss_history": val_loss_history,
                    "iou_score_history": iou_score_history,
                    "perclass_iou_history": perclass_iou_history
                }

                with open(f"report_{gamma}_{beta}_fold_{fold + 1}_unetpp.json", "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2, ensure_ascii=False)