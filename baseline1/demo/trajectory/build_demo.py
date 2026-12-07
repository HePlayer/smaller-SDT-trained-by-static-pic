"""Build the worked encoding figures and WebM from the released baseline configuration."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "src"))

from handwrittenstyletransfer.common.config import load_config
from handwrittenstyletransfer.common.visualization import font
from handwrittenstyletransfer.geometry.skeleton import (
    EncodingConfig, _centerline, _paths_from_graph, _pixel_graph, _simplify_overflow,
    encode_image, prepare_canvas, sequence_paths,
)


PALETTE = ("#00777c", "#ba4c27", "#5547a3", "#23744c", "#9a4512",
           "#195aa8", "#a13a6a", "#74621a", "#345f75", "#695741")
INK = "#172c3d"


def view(gray):
    return Image.fromarray(gray).convert("RGB").resize((288, 288), Image.Resampling.NEAREST)


def show_paths(canvas, paths, size, points=False):
    gray = np.asarray(canvas)
    result = view((245 - (255 - gray) * .12).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    scale = (result.width - 1) / (size - 1)
    for i, path in enumerate(paths):
        color = PALETTE[i % len(PALETTE)]
        xy = [tuple(p) for p in path * scale]
        if len(xy) > 1:
            draw.line(xy, fill=color, width=3, joint="curve")
        if points:
            for x, y in xy:
                draw.ellipse((x - 1.8, y - 1.8, x + 1.8, y + 1.8), fill=color)
        x, y = xy[0]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline="white", width=1)
        draw.text((min(x + 6, result.width - 19), max(0, y - 14)), str(i + 1), fill=color, font=font(14))
    return result


def draw_junction(graph, destination):
    """Draw the actual local graph around a high-degree skeleton pixel."""
    cy, cx = max(graph, key=lambda p: (len(graph[p]), -p[0] - p[1]))
    points = {p for p in graph if abs(p[0] - cy) <= 4 and abs(p[1] - cx) <= 4}
    cell = 29
    image = Image.new("RGB", (288, 288), "#f9fbfc")
    draw = ImageDraw.Draw(image)
    def loc(point):
        y, x = point
        return 144 + (x - cx) * cell, 144 + (y - cy) * cell
    for i in range(-4, 5):
        k = 144 + i * cell
        draw.line((28, k, 260, k), fill="#dce6eb")
        draw.line((k, 28, k, 260), fill="#dce6eb")
    for point in points:
        for neighbor in graph[point]:
            if neighbor in points and point < neighbor:
                draw.line((*loc(point), *loc(neighbor)), fill="#92adb9", width=3)
    for point in points:
        x, y = loc(point)
        color = "#be4a26" if point == (cy, cx) else "#00777c"
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
    image.save(destination)
    return dict(x=int(cx), y=int(cy), degree=len(graph[cy, cx]))


def generate(source, config):
    canvas, mask = prepare_canvas(source, config)
    center, _ = _centerline(mask, config.method)
    graph = _pixel_graph(center)
    paths = _paths_from_graph(graph, config.junction_policy)
    encoded = encode_image(source, config)
    if encoded["cleanup_applied"]:
        paths, _, _ = _simplify_overflow(mask, config, int(encoded["point_budget"]))
    sequence = encoded["sequence"]
    sampled = [(path + 1) * ((config.canvas_size - 1) / 2) for path in sequence_paths(sequence)]
    code = source.stem.rsplit("_", 1)[-1]
    view(np.asarray(canvas)).save(HERE / f"{code}-gray.png")
    view(np.where(mask, 24, 247).astype(np.uint8)).save(HERE / f"{code}-mask.png")
    view(np.where(center, 22, 247).astype(np.uint8)).save(HERE / f"{code}-center.png")
    show_paths(canvas, paths, config.canvas_size).save(HERE / f"{code}-paths.png")
    show_paths(canvas, sampled, config.canvas_size, points=True).save(HERE / f"{code}-points.png")
    junction = draw_junction(graph, HERE / "junction.png") if code == "53F6" else None
    return dict(code=code, character=chr(int(code, 16)), canvas=config.canvas_size,
                tokens=sequence.tolist(), paths=encoded["path_lengths"].tolist(),
                spacing=float(encoded["effective_spacing"]), junction=junction, source=source.name)


def make_video(sample):
    writer = cv2.VideoWriter(str(HERE / "replay.webm"), cv2.VideoWriter_fourcc(*"VP80"), 15, (768, 432))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open a VP8/WebM writer")
    tokens = np.asarray(sample["tokens"])
    position = (tokens[:-1, :2].cumsum(0) + 1) * 126.5 + (409, 96)
    with Image.open(HERE / f"{sample['code']}-gray.png") as image:
        source = image.resize((254, 254))
    face = {n: font(n) for n in (17, 20, 29)}
    try:
        for step in range(len(tokens) + 1):
            frame = Image.new("RGB", (768, 432), "#eef4f6")
            draw = ImageDraw.Draw(frame)
            draw.text((35, 20), "静态「叶」如何被重放", font=face[29], fill=INK)
            for x, heading in ((46, "静态原图"), (407, "按编码点重放")):
                draw.text((x, 62), heading, font=face[20], fill=INK)
                draw.rectangle((x, 95, x + 256, 352), fill="white", outline="#b6c8d0")
            frame.paste(source, (47, 96))
            count = min(step, len(position))
            number = 0
            for i in range(count):
                x, y = position[i]
                color = PALETTE[number % len(PALETTE)]
                if i and tokens[i - 1, 2] > .5:
                    draw.line((*position[i - 1], x, y), fill=color, width=4)
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
                number += int(tokens[i, 3] > .5)
            if step and step <= len(position):
                x, y = position[count - 1]
                if count > 1 and tokens[count - 2, 3] > .5:
                    a, b = position[count - 2:count]
                    for phase in np.arange(0, 1, .18):
                        p, q = a + (b - a) * phase, a + (b - a) * min(1, phase + .09)
                        draw.line((*p, *q), fill="#be4a26", width=2)
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=INK, width=2)
            note = "等待起笔" if step == 0 else "结束 EOS" if step == len(tokens) else (
                "本段末点，下一点不连线" if tokens[step - 1, 3] else "继续连到下一点")
            draw.text((37, 371), f"{step:02d} / {len(tokens)}   {note}", font=face[20], fill=INK)
            draw.text((37, 402), "橙色虚线表示提笔移动，不属于墨迹", font=face[17], fill="#54483e")
            bgr = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
            repeat = 18 if step in (0, len(tokens)) else 4 if tokens[step - 1, 3] else 1
            for _ in range(repeat):
                writer.write(bgr)
    finally:
        writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, required=True, help="Folder with original_style_53F6.jpg and original_style_5F90.jpg")
    args = parser.parse_args()
    config = EncodingConfig(**load_config(BASE / "train.yaml")["encoding"])
    samples = [generate(args.scan_dir / f"original_style_{code}.jpg", config) for code in ("53F6", "5F90")]
    (HERE / "samples.js").write_text("window.trajectorySamples = " + json.dumps(samples, ensure_ascii=False) + ";\n", encoding="utf-8")
    make_video(samples[0])


if __name__ == "__main__":
    main()
