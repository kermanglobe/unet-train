# TODO: switch from hard-coded number of classes to config-based approach

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import unet
import utility


def load_model(checkpoint_path, model_type, device, in_channels=1, num_classes=3):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    clean_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            clean_key = key.replace("_orig_mod.", "")
            clean_state_dict[clean_key] = value
        else:
            clean_state_dict[key] = value

    model = unet.MODELS[model_type](in_channels=in_channels, num_classes=num_classes).to(device)
    model.load_state_dict(clean_state_dict)
    model.eval()
    return model

def get_logits(image, model):
    image_norm = image.astype(np.float32) / 255.0
    tensor = torch.from_numpy(image_norm).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        logits = logits['main']

    return logits

def get_probs(image, model):
    image_norm = image.astype(np.float32) / 255.0
    tensor = torch.from_numpy(image_norm).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        logits = logits['main']
        probs = torch.softmax(logits, dim=1)
        probs = probs.squeeze(0).cpu().numpy()

    return probs

def predict(image, model):
    with torch.no_grad():
        logits = get_logits(image, model)
        mask = torch.argmax(logits, dim=1)
        mask = mask.squeeze(0).cpu().numpy()

    return mask

def visualize_hard_mask(image, model, alpha=0.3):
    h, w, _ = image.shape
    image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = predict(image_gray, model)

    color_map = {
        0: [0, 0, 0],
        1: [0, 255, 0],
    }
    
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in color_map.items():
        color_mask[mask == cls] = color

    overlay = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
    return overlay

def main(weights_path : Path, images_path : Path, output_path : Path, model_type : str, device, unicode):
    load = utility.load_images_unicode if unicode else utility.load_images
    save = utility.save_image_unicode if unicode else utility.save_image

    images = utility.get_files_from_dir(images_path)

    for w in weights_path.iterdir():
        model = load_model(w, model_type, device, in_channels=1, num_classes=2)
        output_p_with_w = output_path / w.stem
        output_p_with_w.mkdir(parents=True, exist_ok=True)

        for image_name in images:
            #print(w ,image_name)
            image = load(images_path, image_name, 'rgb')
            visualized = visualize_hard_mask(image, model)
            save(visualized, output_p_with_w, image_name.name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="UNet Inference",
        description="Program that takes weights and images from directory, then processes them"
    )

    parser.add_argument('weights', type=str, help='weights directory')
    parser.add_argument('images', type=str, help='images directory')
    parser.add_argument('output', type=str, help='output directory')
    parser.add_argument('model', type=str, help='model type')
    parser.add_argument('--unicode', action='store_true', help='enable Unicode in path')
    parser.add_argument('--device', type=str, default='cpu', help='used device (cpu by default)')

    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    images = Path(args.images).resolve()
    output = Path(args.output).resolve()
    model = args.model
    unicode = args.unicode
    device = args.device

    main(weights, images, output, model, device, unicode)
