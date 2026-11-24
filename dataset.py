from pathlib import Path

import numpy as np
import utility
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset


class OCTDataset(Dataset):
    def __init__(self, img_dir, mask_dir, num_classes, values_scheme : list,
                 unicode=False, index=None, transform=None,
                 channel_transforms=None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.channel_transforms = channel_transforms or []
        self.to_tensor = ToTensorV2(transpose_mask=True)

        self.images = np.array(sorted([f.name for f in self.img_dir.iterdir() if f.is_file()]))
        self.masks = np.array(sorted([f.name for f in self.mask_dir.iterdir() if f.is_file()]))

        if index is not None:
            self.images = self.images[index]
            self.masks = self.masks[index]

        self.load = utility.load_images_unicode if unicode else utility.load_images

        self.keys = np.arange(0, num_classes)
        self.pixel_values = np.array(values_scheme, dtype=np.int64)

        self.masks_lut = np.zeros(256, dtype=np.int64)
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

        channels = [image]
        
        for fn in self.channel_transforms:
            extra_ch = fn(image)
            channels.append(extra_ch)
        
        multi_channel_image = np.dstack(channels)
        converted = self.to_tensor(image=multi_channel_image, mask=mask)

        return converted['image'], converted['mask']

def create_datasets(image_path, mask_path, train_idx, val_idx, num_classes, key_scheme, 
                    train_transforms, val_transforms, unicode=False, channel_transforms=None):
    train_dataset = OCTDataset(
        image_path,
        mask_path,
        num_classes,
        key_scheme,
        index=train_idx,
        unicode=unicode,
        transform=train_transforms,
        channel_transforms=channel_transforms
    )
    
    val_dataset = OCTDataset(
        image_path,
        mask_path,
        num_classes,
        key_scheme,
        index=val_idx,
        unicode=unicode,
        transform=val_transforms,
        channel_transforms=channel_transforms
    )

    return train_dataset, val_dataset

def create_dataloaders(image_path, mask_path, train_idx, val_idx, num_classes, key_scheme, 
                       train_transforms, val_transforms,
                       batch_size=8, num_workers_train=1, num_workers_val=1, unicode=False, channel_transforms=None):
    train_dataset, val_dataset = create_datasets(image_path, mask_path, train_idx, val_idx, num_classes, key_scheme,
                                                 train_transforms, val_transforms,
                                                 unicode=unicode, channel_transforms=channel_transforms)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers_train, 
        pin_memory=True, 
        persistent_workers=True,
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers_val, 
        pin_memory=True, 
        persistent_workers=True, 
    )

    return train_loader, val_loader