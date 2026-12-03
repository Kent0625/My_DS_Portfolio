"""Compare written convolution weights with learned weights for pupil localization."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


CAPSTONE = Path(os.environ.get("EEYE_CAPSTONE", Path.home() / "Downloads/2nd sem/capstone"))
WIDTH, HEIGHT = 96, 72
STRIDE = 2
CONDITIONS = ("Original", "Lower contrast", "Blur")
SEEDS = (7, 19, 43)


def capstone_detector(root):
    path = root / "src/eeye_pipeline/detection.py"
    if not path.is_file():
        raise FileNotFoundError(f"Set EEYE_CAPSTONE or --capstone to the project containing {path.name}.")
    import sys
    # Load the supplied capstone implementation directly, including its default thresholds.
    spec = importlib.util.spec_from_file_location("eeye_reference_detector", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.detect_pupil


def transform(gray, condition):
    if condition == "Lower contrast":
        return np.rint(127.5 + 0.5 * (gray.astype(np.float32) - 127.5)).astype(np.uint8)
    if condition == "Blur":
        return cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5 * gray.shape[1] / WIDTH)
    return gray


def small_image(gray):
    return cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def load_lpw(root, detect, frames_per_video):
    subjects = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
                      key=lambda p: int(p.name))
    if len(subjects) < 3 or frames_per_video < 1:
        raise ValueError("Use at least three participant directories and one frame per video.")
    shuffled = np.random.default_rng(42).permutation([p.name for p in subjects])
    held_out = set(shuffled[:max(1, round(len(subjects) / 4))])
    records, images = [], []
    audit = {"videos": 0, "sampled": 0, "invalid_centers": 0}
    for person in subjects:
        videos = sorted(person.glob("*.avi"))
        if not videos:
            raise ValueError(f"No LPW videos in {person}")
        for video in videos:
            # Preserve the frame index even if an annotation line is empty.
            lines = video.with_suffix(".txt").read_text().splitlines()
            capture = cv2.VideoCapture(str(video))
            try:
                n = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if not capture.isOpened() or n != len(lines) or n < 1:
                    raise ValueError(f"Video and annotation counts differ for {video}: {n} vs {len(lines)}")
                audit["videos"] += 1
                for idx in np.linspace(0, n - 1, min(frames_per_video, n), dtype=int):
                    audit["sampled"] += 1
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(idx)):
                        raise OSError(f"Cannot seek to frame {idx} in {video}")
                    ok, frame = capture.read()
                    if not ok:
                        raise OSError(f"Cannot decode frame {idx} in {video}")
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    h, w = gray.shape
                    pair = lines[idx].split()
                    if len(pair) != 2:
                        audit["invalid_centers"] += 1
                        continue
                    x, y = map(float, pair)
                    if not (0 <= x < w and 0 <= y < h):
                        audit["invalid_centers"] += 1
                        continue
                    test = person.name in held_out
                    for condition in CONDITIONS if test else ("Original",):
                        view = transform(gray, condition)
                        row = dict(subject=person.name, video=video.stem, frame=int(idx),
                                   split="test" if test else "train", condition=condition,
                                   width=w, height=h, x=x, y=y)
                        if test:
                            circle = detect(view, min_radius=5, max_radius=80)
                            row["hough_x"] = circle.center_x if circle else np.nan
                            row["hough_y"] = circle.center_y if circle else np.nan
                        records.append(row)
                        images.append(small_image(view))
            finally:
                capture.release()
    data = pd.DataFrame(records)
    if set(data["split"]) != {"train", "test"}:
        raise ValueError("Both participant splits need valid pupil annotations.")
    return data, torch.from_numpy(np.stack(images)).unsqueeze(1).float() / 255, audit


class PupilNet(nn.Module):
    """A spatial score map with one candidate center every two resized pixels."""

    def __init__(self, programmed):
        super().__init__()
        self.filters = nn.Conv2d(1, 3, 15, stride=STRIDE, padding=7, padding_mode="replicate")
        self.readout = nn.Conv2d(3, 1, 1)
        if programmed:
            y, x = torch.meshgrid(torch.arange(-7, 8), torch.arange(-7, 8), indexing="ij")
            distance = torch.sqrt((x*x + y*y).float())
            with torch.no_grad():
                for i, radius in enumerate((2, 3.5, 5)):
                    disk = (distance <= radius).float()
                    ring = ((distance > radius) & (distance <= radius + 2)).float()
                    self.filters.weight[i, 0].copy_(ring / ring.sum() - disk / disk.sum())
                self.filters.bias.zero_()
                self.readout.weight.fill_(4.0)
                self.readout.bias.zero_()

    def forward(self, image):
        return self.readout(F.relu(self.filters(image))).squeeze(1)


def fit(model, images, rows, seed, epochs=12):
    width = WIDTH // STRIDE
    # Pixel-center resize convention, followed by rounding onto the output grid.
    gx = np.rint(((rows.x + 0.5) * WIDTH / rows.width - 0.5) / STRIDE).clip(0, width-1)
    gy = np.rint(((rows.y + 0.5) * HEIGHT / rows.height - 0.5) / STRIDE).clip(0, HEIGHT//STRIDE-1)
    targets = torch.from_numpy((gy * width + gx).to_numpy(dtype=np.int64))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(rows), generator=generator).split(24):
            optimizer.zero_grad()
            scores = model(images[batch]).flatten(1)
            F.cross_entropy(scores, targets[batch]).backward()
            optimizer.step()


@torch.no_grad()
def centers(model, images, widths, heights):
    peaks = torch.cat([model(batch).flatten(1).argmax(1) for batch in images.split(32)]).numpy()
    gy, gx = np.divmod(peaks, WIDTH // STRIDE)
    x = (gx * STRIDE + 0.5) * widths / WIDTH - 0.5
    y = (gy * STRIDE + 0.5) * heights / HEIGHT - 0.5
    return x, y


def locate_pupil(gray, model):
    """Return the highest-scoring (x, y) in source pixels for one uint8 grayscale frame."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("Expected a nonempty uint8 grayscale image.")
    image = torch.from_numpy(small_image(gray))[None, None].float() / 255
    x, y = centers(model, image, gray.shape[1], gray.shape[0])
    return x.item(), y.item()


def run(capstone=CAPSTONE, lpw=None, frames_per_video=8):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    data, images, audit = load_lpw(lpw or capstone / "LPW", capstone_detector(capstone), frames_per_video)
    train = data.loc[data.split == "train"]
    test = data.loc[data.split == "test"]
    train_images, test_images = images[train.index.to_numpy()], images[test.index.to_numpy()]
    outcomes = []

    def record(method, seed, x, y):
        result = test[["subject", "video", "frame", "condition"]].copy()
        result["method"], result["seed"] = method, seed
        result["error_px"] = np.hypot(x - test.x, y - test.y)
        result["hit_20px"] = result.error_px.le(20)  # Missing Hough detections count as misses.
        outcomes.append(result)

    record("E-Eye Hough", -1, test.hough_x, test.hough_y)
    for method in ("Programmed, frozen", "Programmed, trained", "Random, trained"):
        for seed in (SEEDS if method.endswith("trained") else (-1,)):
            torch.manual_seed(max(0, seed))
            model = PupilNet(programmed=method.startswith("Programmed"))
            if seed >= 0:
                fit(model, train_images, train, seed)
            xy = centers(model.eval(), test_images, test.width.to_numpy(), test.height.to_numpy())
            record(method, seed, *xy)
    return data, pd.concat(outcomes, ignore_index=True), audit


def summarize(outcomes):
    # Equal weight per held-out participant, then equal weight per training seed.
    per_subject = outcomes.groupby(["method", "condition", "seed", "subject"]).agg(
        hit=("hit_20px", "mean"), coverage=("error_px", "count"), frames=("error_px", "size"))
    per_subject["coverage"] /= per_subject["frames"]
    per_seed = 100 * per_subject.groupby(["method", "condition", "seed"])[["hit", "coverage"]].mean()
    return per_seed.groupby(["method", "condition"]).agg(
        hit_pct=("hit", "mean"), min_seed_pct=("hit", "min"),
        max_seed_pct=("hit", "max"), coverage_pct=("coverage", "mean")).round(2)


def device_check(root):
    """Run frozen weights on recovered frames. Report processing counts only."""
    model = PupilNet(True).eval()
    rows = []
    for meta in sorted(root.glob("*-extracted/capture.json")):
        capture = json.loads(meta.read_text(encoding="utf-8-sig"))
        frames = capture["frames"]
        if not frames or len(frames) != capture["frames_captured"]:
            raise ValueError("Device capture manifest has inconsistent frame counts.")
        for frame in frames:
            gray = cv2.imread(str(meta.parent / frame["file"]), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise OSError("Missing or unreadable device frame")
            x, y = locate_pupil(gray, model)
            if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]):
                raise ValueError("Prediction outside device frame")
        rows.append({"eye": capture["eye"], "frames_processed": len(frames)})
    if not rows:
        raise FileNotFoundError("Expected extracted device captures with capture.json")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capstone", type=Path, default=CAPSTONE)
    parser.add_argument("--lpw", type=Path, help="Override the capstone's LPW folder")
    parser.add_argument("--frames-per-video", type=int, default=8)
    parser.add_argument("--captures", type=Path, help="Optional parent of OD/OS-extracted folders")
    parser.add_argument("--image", type=Path, help="Run only the frozen detector on one image")
    args = parser.parse_args()
    if args.image:
        gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            parser.error("Image could not be read.")
        x, y = locate_pupil(gray, PupilNet(True).eval())
        print(f"Candidate pupil center in source pixels: x={x:.1f}, y={y:.1f}")
        parser.exit()
    data, scores, audit = run(args.capstone, args.lpw, args.frames_per_video)
    print(audit)
    print(data.loc[data.condition == "Original"].groupby("split").agg(
        participants=("subject", "nunique"), frames=("frame", "size")))
    print(summarize(scores).to_string())
    if args.captures:
        print(device_check(args.captures).to_string(index=False))
