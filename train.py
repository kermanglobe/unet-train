import dataset
import metrics
import model_utility
import numpy as np
import torch
import unet
from config import RuntimeConfig
from sklearn.model_selection import KFold, train_test_split
from torch import optim


def train_one_epoch(model : unet.BaseModel, data_loader, loss_function : unet.BaseLoss, optimizer, scaler, device):
    model.train()

    train_loss = 0.0
    inv_train_size = 1.0 / len(data_loader.dataset)
    train_loss = torch.zeros((), device=device)

    for images, masks in data_loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        masks = masks.long()

        optimizer.zero_grad()

        batch_cur_sz = images.size(0)

        with torch.autocast(device_type=device.type):
            outputs = model(images)
            loss = loss_function(outputs, masks)
            train_loss += loss.detach() * batch_cur_sz * inv_train_size

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    return train_loss

def val_one_epoch(model : unet.BaseModel, data_loader, loss_function : unet.BaseLoss, device):
    model.eval()
    
    inv_val_size = 1.0 / len(data_loader.dataset)
    val_loss = torch.zeros((), device=device)
    classes = model.num_classes
    confusion_matrix = torch.zeros((classes, classes), device=device, dtype=torch.int64)

    with torch.no_grad():
        for images, masks in data_loader:
            images, masks = images.to(device), masks.to(device).long()

            batch_cur_sz = images.size(0)

            with torch.autocast(device_type=device.type):
                outputs = model(images)
                loss = loss_function(outputs, masks)
                val_loss += loss.detach() * batch_cur_sz * inv_val_size

            confusion_matrix += metrics.confusion_matrix(outputs['main'], masks)

    return val_loss, confusion_matrix

def run_training_session(train_loader, val_loader, device, cfg : RuntimeConfig):
    model = unet.create_model(cfg).to(device)
    compute_loss = model.build_loss(cfg).to(device)
    loss_cfg = compute_loss.get_config()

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

    scaler = torch.amp.GradScaler(device)

    train_loss_history = []
    val_loss_history = []
    confusion_matrix_history = []

    print(f"Training the model, total epochs to train: {cfg.num_epochs}")

    for epoch in range(cfg.num_epochs):
        train_loss = train_one_epoch(model, train_loader, compute_loss, optimizer, scaler, device)
        val_loss, confusion_matrix = val_one_epoch(model, val_loader, compute_loss, device)

        train_loss_history.append(train_loss.mean().item())

        val_loss = val_loss.item()
        confusion_matrix = confusion_matrix.cpu().tolist()

        val_loss_history.append(val_loss)
        confusion_matrix_history.append(confusion_matrix)

        compute_loss.on_epoch_end()

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
    
        print(f"Epoch {epoch + 1}/{cfg.num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.2e}")

    run_savename = f"{cfg.model_type}_{cfg.random_state}"
    model_utility.save_model(model, cfg.output_path, run_savename)
    model_utility.save_report(train_loss_history, val_loss_history, confusion_matrix_history,
                              cfg.output_path, run_savename, **loss_cfg)

def run_train_test_loop(cfg : RuntimeConfig, device):
    num_samples = len([f for f in cfg.image_path.iterdir() if f.is_file()])
    idx = np.arange(num_samples)
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=cfg.random_state)

    train_loader, val_loader = dataset.create_dataloaders(
        cfg.image_path, cfg.mask_path,
        train_idx, val_idx,
        cfg.num_classes, cfg.key_scheme,
        cfg.batch_size, cfg.workers_train, cfg.workers_val,
        prefetch_factor=2, unicode=cfg.unicode)

    run_training_session(train_loader, val_loader, device, cfg)

def run_kfold_loop(cfg : RuntimeConfig, device):
    num_samples = len([f for f in cfg.image_path.iterdir() if f.is_file()])
    kfold = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.random_state)

    for fold, (train_idx, val_idx) in enumerate(kfold.split(np.arange(num_samples))):
        print(f"Running fold {fold + 1}")
        train_loader, val_loader = dataset.create_dataloaders(
        cfg.image_path, cfg.mask_path,
        train_idx, val_idx,
        cfg.num_classes, cfg.key_scheme,
        cfg.batch_size, cfg.workers_train, cfg.workers_val,
        prefetch_factor=2, unicode=cfg.unicode)
        run_training_session(train_loader, val_loader, device, cfg)

def normal_run(cfg : RuntimeConfig, device):
    if not cfg.use_kfold:
        run_train_test_loop(cfg, device)
    else:
        run_kfold_loop(cfg, device)

def run_grid_search(cfg : RuntimeConfig, device):
    for cur_cfg in cfg.generate_grid():
        print(f"gamma={cur_cfg.gamma}, beta={cur_cfg.beta}, weights={cur_cfg.supervision_weights}")
        if not cur_cfg.use_kfold:
            run_train_test_loop(cur_cfg, device)
        else:
            run_kfold_loop(cur_cfg, device)
