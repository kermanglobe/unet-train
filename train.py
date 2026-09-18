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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="UNet Training Pipeline",
        description="Program for training UNet models for OCT images segmentation"
    )

    parser.add_argument('--compile', action='store_true', help='compiles PyTorch kernels')
    parser.add_argument('--batch', default=2, type=int, help='batch size')
    parser.add_argument('--epochs', default=75, type=int, help='epochs limit')
    parser.add_argument('images', help='images directory')
    parser.add_argument('masks', help='masks directory')

    args = parser.parse_args()
    to_compile = args.compile
    image_paths = args.images
    mask_paths = args.masks
    batch_size = args.batch
    num_epochs = args.epochs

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

    kfold = KFold(n_splits=5, shuffle=True)

    print("Identifying device...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Will use {device}")

    cpu_count = os.cpu_count()

    if to_compile:
        metrics.combined_loss = torch.compile(metrics.combined_loss)
        metrics.iou_score = torch.compile(metrics.iou_score)
        metrics.iou_soft_score = torch.compile(metrics.iou_soft_score)

    for gamma in [0.0, 0.25, 0.5, 0.75]:
        for beta in [0.1, 0.25, 0.5, 0.75]:
            print(f"Training for gamma={gamma}, beta={beta}")

            for fold, (train_idx, test_idx) in enumerate(kfold.split(image_paths)):
                print(f"Fold {fold + 1}")

                model = unet.UnetPP(in_channels=1, num_classes=3).to(device)
                if to_compile:
                    model = torch.compile(model)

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
                    
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=cpu_count, pin_memory=True, persistent_workers=True, prefetch_factor=2)
                val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=cpu_count)

                best_iou = 0.0

                train_loss_history = []
                val_loss_history = []
                iou_score_history = []

                supervision_weights = torch.tensor([1.0, 1.0, 1.0]).to(device)

                print(f"Training the model, total epochs to train: {num_epochs}")
                
                for epoch in range(num_epochs):
                    model.train()
                    train_loss = 0.0
                    for images, masks in train_loader:
                        images, masks = images.to(device), masks.to(device)
                        masks = masks.long()
                        optimizer.zero_grad()
                        outputs = model(images)

                        main_loss = metrics.combined_loss(outputs[-1], masks)

                        aux_loss = torch.stack([w * metrics.combined_loss(out, masks) for (w, out) in zip(supervision_weights, outputs[:-1])])
                        aux_loss = torch.clamp(aux_loss - gamma, min=0.0)
                        aux_loss = torch.sum(aux_loss)

                        loss = main_loss + aux_loss
                        loss.backward()
                        optimizer.step()
                        train_loss += loss.item() * images.size(0)
                
                    train_loss /= len(train_loader.dataset)
                    train_loss_history.append(train_loss)

                    supervision_weights = beta * supervision_weights
                
                    model.eval()
                    val_loss = 0.0
                    iou_total = 0.0
                
                    with torch.no_grad():
                        for images, masks in val_loader:
                            images, masks = images.to(device), masks.to(device).long()
                            outputs = model(images)
                            outputs = outputs[-1]
                            
                            val_loss += metrics.combined_loss(outputs, masks).item() * images.size(0)
                            iou_total += metrics.iou_score(outputs, masks) * images.size(0)
                
                    val_loss = val_loss / len(val_loader.dataset)
                    avg_iou = (iou_total / len(val_loader.dataset)).item()

                    val_loss_history.append(val_loss)
                    iou_score_history.append(avg_iou)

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
                    "iou_score_history": iou_score_history
                }

                with open(f"report_{gamma}_{beta}_fold_{fold + 1}_unetpp.json", "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False)