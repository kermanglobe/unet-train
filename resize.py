import argparse
import os

import cv2
from numpy import fromfile, uint8


def resize_images(images):
    files = [f for f in os.listdir(images) if os.path.isfile(os.path.join(images, f)) and 
             (f.endswith((".PNG", ".png", ".JPG", ".jpg")))
            ]

    for file in files:
        image = cv2.imread(os.path.join(images, file), cv2.COLOR_BGR2RGB)
        if image is None:
            raise FileNotFoundError(f"Can't load image: {images}")

        yield file, image

def resize_images_unicode(images):
    files = [f for f in os.listdir(images) if os.path.isfile(os.path.join(images, f)) and 
             (f.endswith((".PNG", ".png", ".JPG", ".jpg")))
            ]

    for file in files:
        image = cv2.imdecode(fromfile(os.path.join(images, file), dtype=uint8), cv2.IMREAD_COLOR_RGB)
        if image is None:
            raise FileNotFoundError(f"Can't load image: {images}")

        yield file, image

def crop_resize_image(image, size):
    cropped_image = image[10:-10, 10:-10]
    cropped_image = cv2.resize(cropped_image, size)
    return cropped_image

def save_image(image, output, filename):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    save_path = os.path.join(output, filename)
    cv2.imwrite(save_path, image)

def save_image_unicode(image, output, filename):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    _, encoded_img = cv2.imencode('.jpg', image)

    with open(os.path.join(output, filename), 'wb') as file:
        file.write(encoded_img)

def main(images_path, output, size, unicode):
    resize = resize_images_unicode if unicode else resize_images
    save = save_image_unicode if unicode else save_image

    for filename, image in resize(images_path):
        print(filename)
        image = crop_resize_image(image, size)
        save(image, output, filename)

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