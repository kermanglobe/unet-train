import argparse
import os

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

    generated_mask = (aligned[:,:,2] > 128).astype(np.uint8)
    contours, _ = cv2.findContours(generated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 50]
    img_mask = np.zeros(generated_mask.shape[:2], dtype=np.uint8)
    cv2.drawContours(img_mask, contours, -1, 255, -1)

    return img_mask

def main(images_path, masks_path, output_path, unicode):
    load = utility.load_images_unicode if unicode else utility.load_images
    save = utility.save_image_unicode if unicode else utility.save_image

    images = {os.path.splitext(name)[0]: name for name in utility.get_files_from_dir(images_path)}
    masks = {os.path.splitext(name)[0]: name for name in utility.get_files_from_dir(masks_path)}

    common_names = images.keys() & masks.keys()

    images_filtered = [images[name] for name in common_names]
    masks_filtered = [masks[name] for name in common_names]

    for image_filename, mask_filename in zip(images_filtered, masks_filtered):
        print(image_filename)
        image = load(images_path, image_filename, 'rgb')
        mask = load(masks_path, mask_filename, 'rgb')
        generated_mask = sift(image, mask)
        save(generated_mask, output_path, f"{image_filename}.jpg", grayscale=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Mask Creator",
        description="Program that generates masks by matching annotation-like images and their originals using SIFT."
    )

    parser.add_argument('images', type=str, help='images directory')
    parser.add_argument('masks', type=str, help='pseudomasks directory')
    parser.add_argument('output', default='./', type=str, help='output directory')
    parser.add_argument('--unicode', action='store_true', help='enables Unicode in paths')

    args = parser.parse_args()

    images, masks, output, unicode = args.images, args.masks, args.output, args.unicode
    images = os.path.abspath(images)
    masks = os.path.abspath(masks)
    output = os.path.abspath(output)

    main(images, masks, output, unicode)