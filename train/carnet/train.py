"""Train HandNet's network from scratch to find vehicles seen from above.

  uv run python -m carnet.train --name base
  uv run python -m carnet.train --name base --score   # best.pt on the held-out photos

Photos: a subset of Songdo Vision (Fonod et al. 2025, CC BY 4.0,
https://doi.org/10.5281/zenodo.13828407) in data/songdo/{train,test}. Cars, buses
and trucks are one class, "vehicle"; motorcycles are left out.
The network, targets and loss are HandNet's, unchanged. What differs is the view:
random crops of 4K photos, turned by quarter turns only, so the boxes stay tight.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from handnet.data import normalise, photometric, webcam
from handnet.loss import hand_loss
from handnet.metrics import Matched, at_threshold, average_precision, match
from handnet.model import HandNet
from handnet.targets import encode
from motion.hands import PAD, HandBox, decode

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "songdo"
CROP = 384
CROPS_PER_PHOTO = 4
VAL_PHOTOS = 80
EVAL_SCALE = 0.75  # a 90 px car in the 4K photo is then about as long as in a 1080p city shot
MOTORCYCLE = 3
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

Boxes = NDArray[np.float32]


def photos(split: str) -> list[Path]:
    files = sorted((DATA / ("test" if split == "test" else "train")).glob("*.jpg"))
    if split == "test":
        return files
    return files[:VAL_PHOTOS] if split == "val" else files[VAL_PHOTOS:]


def read(path: Path) -> tuple[NDArray[np.uint8], Boxes]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"could not read {path}")
    h, w = image.shape[:2]
    rows = np.loadtxt(path.with_suffix(".txt"), ndmin=2, dtype=np.float32).reshape(-1, 5)
    rows = rows[rows[:, 0] != MOTORCYCLE]
    cx, cy, bw, bh = (rows[:, 1:] * np.array([w, h, w, h], np.float32)).T
    return image, np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)


def crop(
    image: NDArray[np.uint8], boxes: Boxes, rng: np.random.Generator
) -> tuple[NDArray[np.uint8], Boxes]:
    """One random CROP x CROP view: zoomed, then mirrored and turned by quarter turns."""
    h, w = image.shape[:2]
    scale = math.exp(rng.uniform(math.log(0.5), math.log(1.4)))
    side = CROP / scale
    if len(boxes) and rng.random() < 0.75:  # usually keep a vehicle in view
        x, y, bw, bh = boxes[rng.integers(len(boxes))]
        cx, cy = (
            x + bw / 2 + rng.uniform(-0.5, 0.5) * side,
            y + bh / 2 + rng.uniform(-0.5, 0.5) * side,
        )
    else:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    n = int(side)
    out = cv2.resize(
        image[y0 : y0 + n, x0 : x0 + n],
        (CROP, CROP),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    moved = (boxes - np.array([x0, y0, 0, 0], np.float32)) * (CROP / n)
    lo = moved[:, :2].clip(0, CROP)
    hi = (moved[:, :2] + moved[:, 2:]).clip(0, CROP)
    size = hi - lo
    keep = size.prod(1) > 0.35 * moved[:, 2:].prod(1)
    kept = np.concatenate([lo, size], 1)[keep]
    if rng.random() < 0.5:
        out = out[:, ::-1]
        kept[:, 0] = CROP - kept[:, 0] - kept[:, 2]
    for _ in range(int(rng.integers(4))):  # a quarter turn anticlockwise
        out = np.rot90(out)
        kept = np.stack([kept[:, 1], CROP - kept[:, 0] - kept[:, 2], kept[:, 3], kept[:, 2]], 1)
    return np.ascontiguousarray(out), kept.astype(np.float32)


class CarData(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(self, files: list[Path]) -> None:
        self.files = files
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, ...]:
        rng = np.random.default_rng([self.epoch, i])
        image, boxes = read(self.files[i])
        views = []
        for _ in range(CROPS_PER_PHOTO):
            view, found = crop(image, boxes, rng)
            view = webcam(photometric(view, rng), found, rng)
            views.append((view[..., ::-1].transpose(2, 0, 1).copy(), *encode(found, CROP, CROP)))
        return tuple(torch.from_numpy(np.stack(part)) for part in zip(*views, strict=True))


@torch.no_grad()
def detect(model: torch.nn.Module, image: NDArray[np.uint8], threshold: float) -> list[HandBox]:
    """Every vehicle in a whole picture, at the picture's own size."""
    h, w = image.shape[:2]
    canvas = np.full((math.ceil(h / 32) * 32, math.ceil(w / 32) * 32, 3), PAD, np.uint8)
    canvas[:h, :w] = image
    x = torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1).copy())[None].to(DEVICE)
    raw = model(normalise(x)).float().cpu().numpy()
    return decode(raw, 1.0, (w, h), threshold, max_hands=500)


def score(model: torch.nn.Module, files: list[Path], threshold: float = 0.4) -> dict[str, float]:
    model.eval()
    results: list[Matched] = []
    for path in files:
        image, boxes = read(path)
        small = cv2.resize(image, None, fx=EVAL_SCALE, fy=EVAL_SCALE, interpolation=cv2.INTER_AREA)
        found = [(b.box, b.score) for b in detect(model, small, 0.05)]
        truth = [(float(x), float(y), float(w), float(h)) for x, y, w, h in boxes * EVAL_SCALE]
        results.append(match([(tuple(map(float, b)), s) for b, s in found], truth))  # type: ignore[misc]
    return {
        "photos": len(files),
        "vehicles": sum(m.n_gt for m in results),
        "ap50": average_precision(results),
        "threshold": threshold,
        **at_threshold(results, threshold),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=12, help="photos per step, 4 crops each")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--score", action="store_true", help="only score best.pt on the test photos")
    args = ap.parse_args()
    run = ROOT / "runs" / f"car-{args.name}"
    model = HandNet().to(DEVICE)
    if args.score:
        model.load_state_dict(torch.load(run / "best.pt", map_location=DEVICE)["ema"])
        result = score(model, photos("test"))
        (run / "test.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return

    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    data, val = CarData(photos("train")), photos("val")
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    per_epoch = len(data) // args.batch
    total, step, best = per_epoch * args.epochs, 0, -1.0
    print(f"{len(data)} train photos, {len(val)} val, {total} steps on {DEVICE}", flush=True)
    for epoch in range(args.epochs):
        data.epoch = epoch
        loader = DataLoader(
            data, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers
        )
        model.train()
        t0, running = time.perf_counter(), 0.0
        for parts in loader:
            image, heat, reg, mask = (p.flatten(0, 1).to(DEVICE) for p in parts)
            warm = min(1.0, (step + 1) / 200)
            rate = args.lr * warm * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / total)))
            for group in opt.param_groups:
                group["lr"] = rate
            loss = hand_loss(model(normalise(image)), heat, reg, mask)["total"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            step += 1
            decay = min(0.998, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, m in zip(
                    ema.state_dict().values(), model.state_dict().values(), strict=True
                ):
                    if e.dtype.is_floating_point:
                        e.mul_(decay).add_(m.detach(), alpha=1 - decay)
                    else:
                        e.copy_(m)
            running += float(loss.detach())
        record: dict[str, object] = {
            "epoch": epoch + 1,
            "loss": round(running / per_epoch, 4),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        if (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            result = score(ema, val)
            record["val"] = {k: round(v, 4) for k, v in result.items()}
            if result["ap50"] > best:
                best = result["ap50"]
                torch.save({"ema": ema.state_dict(), "epoch": epoch + 1}, run / "best.pt")
        with (run / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
