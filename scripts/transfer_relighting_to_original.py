"""Transfer a 256px Neural Gaffer relighting change to the original image size.

This keeps the original pixels and applies a smoothed, edge-aware color gain
estimated from the saved model input and prediction. It cannot reconstruct
details that the model never generated.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


OBJECTS = {
    "duck": "demo/duck.png",
    "Mandalorian_helmet": "demo/Mandalorian_helmet.jpg",
    "dragon": "demo/dragon.jpg",
    "statue_of_hand": "demo/statue_of_hand.jpg",
    "vege_dog": "demo/vege_dog.jpg",
}


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055)


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32) / 255.0


def box_mean(x, radius):
    return cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_smooth(guide, value, radius, eps=0.002):
    """Use source-image edges to guide a smooth illumination/color field."""
    mean_guide = box_mean(guide, radius)
    variance = box_mean(guide * guide, radius) - mean_guide * mean_guide
    mean_value = box_mean(value, radius)
    covariance = box_mean(guide * value, radius) - mean_guide * mean_value
    a = covariance / (variance + eps)
    b = mean_value - a * mean_guide
    return box_mean(a, radius) * guide + box_mean(b, radius)


def relight_highres(original, model_input, prediction):
    input_linear = srgb_to_linear(model_input)
    pred_linear = srgb_to_linear(prediction)
    original_linear = srgb_to_linear(original)

    # A dark-pixel floor avoids huge gains where the source was nearly black.
    gain = np.log((pred_linear + 0.04) / (input_linear + 0.04))
    gain = cv2.GaussianBlur(gain, (0, 0), 1.5)
    low_guide = cv2.cvtColor(model_input, cv2.COLOR_RGB2GRAY)
    gain = np.stack([guided_smooth(low_guide, gain[:, :, c], 5) for c in range(3)], axis=-1)

    height, width = original.shape[:2]
    gain = cv2.resize(gain, (width, height), interpolation=cv2.INTER_CUBIC)
    high_guide = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    radius = max(5, round(5 * max(height, width) / 256))
    gain = np.stack([guided_smooth(high_guide, gain[:, :, c], radius) for c in range(3)], axis=-1)
    gain = np.clip(gain, -1.1, 1.1)

    result = linear_to_srgb(np.clip(original_linear * np.exp(gain), 0, 1))
    return np.uint8(np.clip(result * 255 + 0.5, 0, 255))


def preview_tile(image, label, size=384):
    image = Image.fromarray(np.uint8(np.clip(image * 255 + 0.5, 0, 255))) if isinstance(image, np.ndarray) else image
    thumb = image.copy()
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (size, size + 30), "white")
    tile.paste(thumb, ((size - thumb.width) // 2, 30 + (size - thumb.height) // 2))
    ImageDraw.Draw(tile).text((8, 8), label, fill="black")
    return tile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_output", type=Path, default=Path("smoke_test/output_five_lights"))
    parser.add_argument("--save_dir", type=Path, default=Path("smoke_test/output_highres_transfer"))
    parser.add_argument("--objects", nargs="+", choices=OBJECTS, default=list(OBJECTS))
    args = parser.parse_args()

    previews = {}
    for name in args.objects:
        original = read_rgb(OBJECTS[name])
        prediction_dir = args.model_output / name / "pred_image"
        for prediction_path in sorted(prediction_dir.glob("*.png")):
            model_input = read_rgb(args.model_output / name / "input_image" / prediction_path.name)
            prediction = read_rgb(prediction_path)
            result = relight_highres(original, model_input, prediction)
            target = args.save_dir / name / "pred_image" / prediction_path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(target)
            print(f"Saved {target} ({result.shape[1]}x{result.shape[0]})", flush=True)

            lighting = prediction_path.name.split("_")[0]
            tiles = [
                preview_tile(original, f"{name} | original"),
                preview_tile(prediction, "256 model output"),
                preview_tile(Image.fromarray(result), "high-res transfer"),
            ]
            previews.setdefault(lighting, []).append(tiles)

    for lighting, rows in previews.items():
        tile_width, tile_height = rows[0][0].size
        comparison = Image.new("RGB", (3 * tile_width, len(rows) * tile_height), "white")
        for row_index, row in enumerate(rows):
            for column_index, tile in enumerate(row):
                comparison.paste(tile, (column_index * tile_width, row_index * tile_height))
        comparison.save(args.save_dir / f"comparison_{lighting}.png")


if __name__ == "__main__":
    main()
