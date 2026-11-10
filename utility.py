from pathlib import Path

import cv2
from numpy import frombuffer, uint8


def get_files_from_dir(path : str | Path) -> list[Path]:
    return [
        f for f in Path(path).iterdir()
        if f.is_file() and f.suffix.lower() in {".png", ".jpg"}
    ]

def load_images(path : str | Path, filename : str, mode : str):
    file_path = Path(path) / filename
    image = cv2.imread(
        str(file_path),
        cv2.IMREAD_COLOR_RGB if mode == 'rgb' else cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(f"Can't load image: {filename}")

    return image

def load_images_unicode(path : str | Path, filename : str, mode : str):
    file_path = Path(path) / filename
    if not file_path.is_file():
        raise FileNotFoundError(f"Can't load image: {filename}")

    data = frombuffer(file_path.read_bytes(), dtype=uint8)
    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR_RGB if mode == 'rgb' else cv2.IMREAD_GRAYSCALE
    )

    if not file_path.is_file():
            raise FileNotFoundError(f"Can't load image: {filename}")
        
    return image

def save_image(image, output : str | Path, filename : str, grayscale : bool = False):
    if not grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    save_path = Path(output) / filename
    cv2.imwrite(str(save_path), image)

def save_image_unicode(image, output : str | Path, filename : str, grayscale : bool = False):
    if not grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
    _, encoded_img = cv2.imencode('.png', image)
    save_path = Path(output) / filename
    save_path.write_bytes(encoded_img.tobytes())
