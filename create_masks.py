import argparse
from pathlib import Path

import cv2
import numpy as np
import utility


def sift(image, mask):
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(image, None)
    kp2, des2 = sift.detectAndCompute(mask, None)

    index_params = {
        "algorithm": 1,
        "trees": 5
    }

    search_params = {"checks": 50}

    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.7 * n.distance]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    M, _ = cv2.estimateAffine2D(
        dst_pts, src_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.999
    )

    h, w = image.shape[:2]
    aligned = cv2.warpAffine(
        mask, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    mask_blue = (aligned[:,:,2] > 128).astype(np.uint8)
    mask_all = (aligned[:,:,:2] > 200).any(axis=-1).astype(np.uint8)
    mask_cnt = mask_blue & ~mask_all
    img_mask = np.zeros_like(mask_cnt)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_cnt = cv2.morphologyEx(mask_cnt, cv2.MORPH_DILATE, kernel)
    contours, _ = cv2.findContours(mask_cnt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 50]
    cv2.drawContours(img_mask, contours, -1, 1, thickness=cv2.FILLED)

    img_mask = cv2.morphologyEx(img_mask, cv2.MORPH_ERODE, kernel)
    img_mask[img_mask == 1] = 255

    return img_mask

def main(images_path, masks_path, output_path, unicode, suffix):
    load = utility.load_images_unicode if unicode else utility.load_images
    save = utility.save_image_unicode if unicode else utility.save_image

    images = {Path(name).stem: Path(name) for name in utility.get_files_from_dir(images_path)}
    masks = {Path(name).stem: Path(name) for name in utility.get_files_from_dir(masks_path)}

    common_names = images.keys() & masks.keys()

    images_filtered = [images[name] for name in common_names]
    masks_filtered = [masks[name] for name in common_names]

    for image_path, mask_path in zip(images_filtered, masks_filtered):
        print(image_path)
        image = load(images_path, image_path.name, 'rgb')
        mask = load(masks_path, mask_path.name, 'rgb')
        generated_mask = sift(image, mask)

        mask_dst_path = Path(output_path) / "masks"
        imgs_dst_path = Path(output_path) / "images"

        mask_dst_path.mkdir(parents=True, exist_ok=True)
        imgs_dst_path.mkdir(parents=True, exist_ok=True)

        save(generated_mask, mask_dst_path, f"{image_path.stem}_{suffix}.png", grayscale=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Mask Creator",
        description="Program that generates masks by matching annotation-like images and their originals using SIFT."
    )

    parser.add_argument('images', type=str, help='images directory')
    parser.add_argument('masks', type=str, help='pseudomasks directory')
    parser.add_argument('output', default='./', type=str, help='output directory')
    parser.add_argument('--unicode', action='store_true', help='enables Unicode in paths')
    parser.add_argument('--suffix', default="", help="image name suffix")

    args = parser.parse_args()

    images, masks, output, unicode, suffix = args.images, args.masks, args.output, args.unicode, args.suffix
    images = Path(images).resolve()
    masks = Path(masks).resolve()
    output = Path(output).resolve()

    main(images, masks, output, unicode, suffix)