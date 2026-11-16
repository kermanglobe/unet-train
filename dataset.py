from pathlib import Path

import albumentations as A
import numpy as np
import utility
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset


class OCTDataset(Dataset):
    def __init__(self, img_dir, mask_dir, num_classes, values_scheme : list, unicode=False, index=None, transform=None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        self.images = np.array(sorted([f.name for f in self.img_dir.iterdir() if f.is_file()]))
        self.masks = np.array(sorted([f.name for f in self.mask_dir.iterdir() if f.is_file()]))

        if index is not None:
            self.images = self.images[index]
            self.masks = self.masks[index]

        self.load = utility.load_images_unicode if unicode else utility.load_images

        self.keys = np.arange(0, num_classes)
        self.pixel_values = np.array(values_scheme, dtype=np.uint8)

        self.masks_lut = np.zeros(256, dtype=np.float32)
        self.masks_lut[self.pixel_values] = self.keys

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.load(self.img_dir, self.images[idx], 'grayscale')
        mask = self.load(self.mask_dir, self.masks[idx], 'grayscale')
        mask = self.masks_lut[mask]

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask

def create_datasets(image_path, mask_path, train_idx, val_idx, num_classes, key_scheme, unicode=False):
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.OpticalDistortion(distort_limit=(-0.1, 0.1), p=0.5),
        A.GridDistortion(distort_limit=(-0.4, 0.4), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.5),
        A.Normalize(mean=0.0, std=1.0, max_pixel_value=255.0),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Normalize(mean=0.0, std=1.0, max_pixel_value=255.0),
        ToTensorV2()
    ])

    train_dataset = OCTDataset(
        image_path,
        mask_path,
        num_classes,
        key_scheme,
        index=train_idx,
        unicode=unicode,
        transform=train_transform
    )
    
    val_dataset = OCTDataset(
        image_path,
        mask_path,
        num_classes,
        key_scheme,
        index=val_idx,
        unicode=unicode,
        transform=val_transform
    )

    return train_dataset, val_dataset

def create_dataloaders(image_path, mask_path, train_idx, val_idx, num_classes, key_scheme,
                       batch_size=8, num_workers_train=1, num_workers_val=1, prefetch_factor=None, unicode=False):
    train_dataset, val_dataset = create_datasets(image_path, mask_path, train_idx, val_idx, num_classes, key_scheme, unicode)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers_train, 
        pin_memory=True, 
        persistent_workers=True, 
        prefetch_factor=prefetch_factor
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers_val, 
        pin_memory=True, 
        persistent_workers=True, 
        prefetch_factor=prefetch_factor
    )

    return train_loader, val_loader