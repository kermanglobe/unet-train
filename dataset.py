from torch.utils.data import Dataset

import numpy as np
import cv2
import os

class OCTDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None, indexes=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = np.array(sorted(os.listdir(img_dir)))
        self.masks = np.array(sorted(os.listdir(mask_dir)))

        if indexes is not None:
            self.images = self.images[indexes]
            self.masks = self.masks[indexes]

        self.masks_lut = np.zeros(256, dtype=np.int64)
        self.masks_lut[0] = 0
        self.masks_lut[129] = 1
        self.masks_lut[255] = 2

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"Не удалось прочитать изображение: {img_path}")
        if mask is None:
            raise FileNotFoundError(f"Не удалось прочитать маску: {mask_path}")

        mask = self.masks_lut[mask]

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask