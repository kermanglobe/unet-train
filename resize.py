import argparse
import os

import utility
from cv2 import resize


def crop_resize_image(image, size):
    cropped_image = image[10:-10, 10:-10]
    cropped_image = resize(cropped_image, size)
    return cropped_image

def main(images_path, output, size, unicode):
    load = utility.load_images_unicode if unicode else utility.load_images
    save = utility.save_image_unicode if unicode else utility.save_image

    images = utility.get_files_from_dir(images_path)

    for image_name in images:
        print(image_name)
        image = load(images_path, image_name, 'rgb')
        image = crop_resize_image(image, size)
        save(image, output, image_name.name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Dataset Resizer",
        description="Program that crops images and resizes them to 512x256."
    )

    parser.add_argument('images', type=str, help='images directory')
    parser.add_argument('output', default='./', type=str, help='output directory')
    parser.add_argument('--size', default=[512, 256], nargs='+', type=int, help='converted images size (default 512 256)')
    parser.add_argument('--unicode', action='store_true', help='enables Unicode in paths')

    args = parser.parse_args()

    images, output, size, unicode = args.images, args.output, args.size, args.unicode
    images = os.path.abspath(images)
    output = os.path.abspath(output)

    main(images, output, size, unicode)