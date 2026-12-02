"""Render side-by-side quadrotors from headless simulator position and attitude logs."""
import argparse
import csv
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg


def read_rollout(path):
    with path.open(newline="", encoding="ascii") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows or any(not math.isfinite(value) for row in rows for value in row.values()):
        raise ValueError(f"Missing or invalid simulator states in {path}")
    return rows


def rotate(q, vector):
    w, x, y, z = q
    a, b, c = vector
    tx, ty, tz = 2 * (y*c-z*b), 2 * (z*a-x*c), 2 * (x*b-y*a)
    return (a + w*tx + y*tz-z*ty, b + w*ty + z*tx-x*tz, c + w*tz + x*ty-y*tx)


def xy_projection(p):
    x, y, z = p
    return x - 0.54*y, -z - 0.36*(x + y)


def point(row, prefix=""):
    return tuple(row[prefix + axis] for axis in "xyz")


def render(baseline, candidate, output, condition):
    width, height, fps = 1280, 720, 50
    models = (baseline, candidate)
    data = [xy_projection(point(row, prefix)) for rows in models for row in rows for prefix in ("", "target_")]
    xmin, xmax = min(p[0] for p in data), max(p[0] for p in data)
    ymin, ymax = min(p[1] for p in data), max(p[1] for p in data)
    zoom = min(520/max(xmax-xmin+0.14, 0.2), 480/max(ymax-ymin+0.14, 0.2))

    def project(p, panel):
        x, y = xy_projection(p)
        return (panel*640 + 320 + (x-(xmin+xmax)/2)*zoom, 376 + (y-(ymin+ymax)/2)*zoom)

    def font(size):
        try:
            return ImageFont.truetype("arial.ttf", size)
        except OSError:
            return ImageFont.load_default()

    header, small = font(32), font(21)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "19",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    duration = max(rows[-1]["time_s"] for rows in models)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in range(math.ceil(duration * fps) + 1):
            t = index / fps
            frame = Image.new("RGB", (width, height), "#111923")
            draw = ImageDraw.Draw(frame)
            draw.line((640, 0, 640, height), fill="#354558", width=2)
            for panel, rows in enumerate(models):
                color = ("#65bcf3", "#72ddb1")[panel]
                label = ("v1 baseline (GRU)", "RNN + v10")[panel]
                i = min(round(t / 0.01), len(rows) - 1)
                row = rows[i]
                center = point(row)
                q = tuple(row[key] for key in ("qw", "qx", "qy", "qz"))
                arms = [rotate(q, (x, y, 0)) for x, y in ((.031,.031),(.031,-.031),(-.031,-.031),(-.031,.031))]
                tips = [project(tuple(a+b for a,b in zip(center, tip)), panel) for tip in arms]
                target = [project(point(step, "target_"), panel) for step in rows]
                visited = [project(point(step), panel) for step in rows[:i+1]]
                if len(target) > 1:
                    draw.line(target, fill="#6c7783", width=2)
                if len(visited) > 1:
                    draw.line(visited, fill=color, width=3)
                x, y = target[i]
                draw.ellipse((x-4, y-4, x+4, y+4), fill="#e0ab5a")
                draw.line((tips[0], tips[2]), fill=color, width=5)
                draw.line((tips[1], tips[3]), fill=color, width=5)
                radius = max(3, int(zoom*0.010))
                for x, y in tips:
                    draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=2)
                x, y = project(center, panel)
                draw.ellipse((x-6, y-6, x+6, y+6), fill=color)
                draw.text((26 + panel*640, 30), label, font=header, fill="#f3f6fa")
                state = "Terminated" if row["terminated"] else "Simulation"
                draw.text((26 + panel*640, 665), f"{condition}   {row['time_s']:.2f} s   {state}", font=small, fill="#dae4ec")
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--condition", required=True, choices=("Nominal", "Stress"))
    args = parser.parse_args()
    render(read_rollout(args.baseline), read_rollout(args.candidate), args.output, args.condition)
