"""Run the car network and the tracker on a drone clip, and draw the website's video.

  uv run python -m carnet.city city.mp4 out.mp4

Clip: "3121459" by Taryn Elliott on Pexels, first 18 seconds (not in this repo).
The drone moves, so every frame is first lined up with the last one by matching
features on the road; tracks live in those steady coordinates. The road outline is
drawn by hand for this clip: boxes off the road are dropped before tracking, because
the network also takes rooftop air conditioners for cars.

The video has three views of the same frame, stacked: the clip, the network's
heatmap, and the tracks. One file, so a page can switch views and stay in sync.
"""

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from carnet.train import DEVICE, ROOT
from handnet.data import normalise
from handnet.model import HandNet
from motion.hands import PAD, STRIDE, decode
from motion.tracker import Tracker

Picture = NDArray[np.uint8]
Matrix = NDArray[np.float64]

FRAMES = 432
FPS = 24
SMALL = (1280, 720)  # the size all positions are in
FULL = (1920, 1080)
VIEW = (1600, 900)  # one view in the finished video
ZOOM = 1.33  # cars in this clip are then about as long as in training
SPAWN, KEEP = 0.5, 0.2  # score to start a track, and to keep one going
# fmt: off
ROAD = np.array([
    (535, -20), (748, -20), (748, 200), (830, 275), (1320, 275), (1320, 432), (830, 435),
    (745, 520), (745, 760), (568, 760), (568, 560), (530, 480), (440, 455), (-40, 455),
    (-40, 275), (470, 270), (530, 200),
], np.float32)  # in the first frame
# fmt: on
HEADINGS = [(28, 74, 255), (255, 177, 111), (63, 210, 255), (160, 214, 94)]  # E S W N, BGR
FONT = cv2.FONT_HERSHEY_DUPLEX


class Seen(NamedTuple):
    """A tracked car in one frame: centre and size in steady coordinates."""

    id: int
    x: float
    y: float
    w: float
    h: float
    age: int


def move(points: NDArray[np.float32], m: Matrix) -> NDArray[np.float32]:
    out = cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), m)
    return np.asarray(out, np.float32).reshape(-1, 2)


def steady(frames: list[Picture]) -> list[Matrix]:
    """For each frame, the homography that lines its road up with the last frame's."""
    grey = [
        cv2.cvtColor(cv2.resize(f, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        for f in frames
    ]
    road = cv2.fillPoly(np.zeros(SMALL[::-1], np.uint8), [ROAD.astype(np.int32)], 255)
    sift, matcher = cv2.SIFT_create(4000, contrastThreshold=0.02), cv2.BFMatcher()
    from_first = [np.eye(3)]
    for i in range(1, len(frames)):
        key = (i - 1) // 36 * 36  # match against a recent frame, so the views stay alike
        mask = cv2.warpPerspective(road, from_first[key], SMALL)
        a, da = sift.detectAndCompute(grey[key], mask)
        b, db = sift.detectAndCompute(grey[i], None)
        good = [m for m, n in matcher.knnMatch(da, db, k=2) if m.distance < 0.7 * n.distance]
        m, _ = cv2.findHomography(
            np.float32([a[g.queryIdx].pt for g in good]),
            np.float32([b[g.trainIdx].pt for g in good]),
            cv2.RANSAC,
            1.0,
        )
        from_first.append(m @ from_first[key])
    return [from_first[-1] @ np.linalg.inv(m) for m in from_first]


@torch.no_grad()
def look(model: torch.nn.Module, frame: Picture) -> tuple[NDArray[np.float32], Picture]:
    """The network's raw output for a frame, and its heatmap at the frame's size (0..255)."""
    big = cv2.resize(frame, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_LINEAR)
    h, w = big.shape[:2]
    canvas = np.full((math.ceil(h / 32) * 32, math.ceil(w / 32) * 32, 3), PAD, np.uint8)
    canvas[:h, :w] = big
    x = torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1).copy())[None].to(DEVICE)
    raw = model(normalise(x)).float().cpu().numpy()
    heat = 1 / (1 + np.exp(-raw[0, 0, : h // STRIDE, : w // STRIDE]))
    return raw, cv2.resize((heat * 255).astype(np.uint8), FULL, interpolation=cv2.INTER_CUBIC)


def follow(raws: list[NDArray[np.float32]], to_steady: list[Matrix]) -> list[list[Seen]]:
    road = move(ROAD, to_steady[0])
    noise = np.diag([3, 3, 5, 5]).astype(np.float32)
    tracker = Tracker(max_missed=12, max_dist=16, measurement_noise=noise)
    seen = []
    for i, (raw, m) in enumerate(zip(raws, to_steady, strict=True)):
        boxes, strong = [], []
        for found in decode(raw, ZOOM, FULL, KEEP, max_hands=500):
            x, y, w, h = (v / 1.5 for v in found.box)
            if max(w, h) > 75:  # two cars in one box
                continue
            corners = move(np.float32([(x, y), (x + w, y), (x + w, y + h), (x, y + h)]), m)
            lo, hi = corners.min(0), corners.max(0)
            cx, cy = (float(v) for v in (lo + hi) / 2)
            if cv2.pointPolygonTest(road, (cx, cy), False) < 0:
                continue
            boxes.append((float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])))
            strong.append(found.score > SPAWN)
        tracks = tracker.update(boxes, i / FPS, None, strong)
        seen.append([Seen(t.id, *map(float, t.kf.statePost[:4, 0]), t.age) for t in tracks])
    return seen


def draw_heat(frame: Picture, heat: Picture) -> Picture:
    """Brighter means surer. Faint answers (under 10%) are left out; the glow is only for looks."""
    grey = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.3
    sure = np.clip((heat.astype(np.float32) / 255 - 0.1) / 0.6, 0, 1)
    halo = np.clip(cv2.GaussianBlur(sure, (0, 0), 14) * 5, 0, 1)[..., None]
    core = np.clip(cv2.GaussianBlur(sure, (0, 0), 4) * 2.2, 0, 1)[..., None]
    lit = grey + halo * np.array(HEADINGS[0], np.float32) + core * np.array([170, 210, 255])
    return np.clip(lit, 0, 255).astype(np.uint8)


class Painter:
    """Draws tracks frame by frame: moving cars get a colour, a number and a trail."""

    def __init__(self, seen: list[list[Seen]]) -> None:
        self.seen = seen
        self.paths: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        self.moving: dict[int, bool] = {}
        self.colour: dict[int, tuple[int, int, int]] = {}
        frames = [t.id for f in seen for t in f]
        self.steady_ids = {i for i in set(frames) if frames.count(i) >= 12}  # not a flicker

    def draw(self, i: int, frame: Picture, to_steady: Matrix) -> Picture:
        back = np.diag([1.5, 1.5, 1.0]) @ np.linalg.inv(to_steady)
        now = [t for t in self.seen[i] if t.id in self.steady_ids]
        for t in now:
            path = self.paths[t.id]
            path.append((i, t.x, t.y))
            then = path[max(0, len(path) - 13)]
            dx, dy = t.x - then[1], t.y - then[2]
            went = math.hypot(dx, dy) * 12 / max(i - then[0], 1)  # px in half a second
            going = went > (2 if self.moving.get(t.id) else 5) and len(path) >= 8
            self.moving[t.id] = going
            if going:
                self.colour[t.id] = HEADINGS[round(math.degrees(math.atan2(dy, dx)) / 90) % 4]

        out = self._trails(i, frame, back)
        shown = [t for t in now if t.age >= 6]
        for t in shown:
            w, h = t.w / 2, t.h / 2
            corners = [
                (t.x - w, t.y - h),
                (t.x + w, t.y - h),
                (t.x + w, t.y + h),
                (t.x - w, t.y + h),
            ]
            q = move(np.float32(corners), back)
            (x0, y0), (x1, y1) = q.min(0).round().astype(int), q.max(0).round().astype(int)
            if not self.moving[t.id]:
                cv2.rectangle(out, (x0, y0), (x1, y1), (200, 200, 200), 1, cv2.LINE_AA)
                continue
            cv2.rectangle(out, (x0, y0), (x1, y1), self.colour[t.id], 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(str(t.id), FONT, 0.55, 1)
            cv2.rectangle(out, (x0 - 1, y0 - th - 9), (x0 + tw + 7, y0), self.colour[t.id], -1)
            cv2.putText(out, str(t.id), (x0 + 3, y0 - 5), FONT, 0.55, (13, 13, 13), 1, cv2.LINE_AA)
        going = sum(self.moving[t.id] for t in shown)
        text = f"{going} moving   {len(shown) - going} stopped"
        (tw, _), _ = cv2.getTextSize(text, FONT, 1.2, 2)
        cv2.rectangle(out, (0, 1006), (tw + 48, 1080), (13, 13, 13), -1)
        cv2.putText(out, text, (24, 1056), FONT, 1.2, (230, 235, 236), 2, cv2.LINE_AA)
        return out

    def _trails(self, i: int, frame: Picture, back: Matrix) -> Picture:
        layer = np.zeros_like(frame)
        for id_, path in self.paths.items():
            gone = (i - path[-1][0]) / FPS
            recent = [p for p in path if i - p[0] < 84]
            if id_ not in self.colour or gone > 2 or len(recent) < 3:
                continue
            if math.dist(recent[0][1:], recent[-1][1:]) < 12:
                continue
            line = (move(np.float32([p[1:] for p in recent]), back) * 8).astype(int)
            for (a, b), (n, _, _) in zip(itertools.pairwise(line), recent[1:], strict=True):
                fade = (1 - (i - n) / 84) * (1 - gone / 2)
                shade = [c * fade for c in self.colour[id_]]
                cv2.line(layer, a.tolist(), b.tolist(), shade, 4, cv2.LINE_AA, 3)
        small = cv2.GaussianBlur(cv2.resize(layer, (960, 540)), (0, 0), 5)
        a = layer.max(2, keepdims=True) / 255
        lit = frame * 0.72 * (1 - a * 0.9) + layer + cv2.resize(small, FULL) * 0.7
        return np.clip(lit, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", type=Path, default=ROOT / "runs" / "car-base" / "best.pt")
    args = ap.parse_args()

    clip, frames = cv2.VideoCapture(str(args.clip)), []
    while len(frames) < FRAMES:
        ok, frame = clip.read()
        if not ok:
            raise OSError(f"{args.clip} has only {len(frames)} frames, need {FRAMES}")
        frames.append(frame)

    model = HandNet().to(DEVICE)
    model.load_state_dict(torch.load(args.weights, map_location=DEVICE)["ema"])
    model.eval()
    raws, heats = zip(*(look(model, f) for f in frames), strict=True)
    to_steady = steady(frames)
    painter = Painter(follow(list(raws), to_steady))

    code = cv2.VideoWriter_fourcc(*"avc1")
    video = cv2.VideoWriter(str(args.out), code, FPS, (VIEW[0], VIEW[1] * 3))
    if not video.isOpened():
        raise OSError(f"cannot write {args.out}")
    for i, frame in enumerate(frames):
        views = [frame, draw_heat(frame, heats[i]), painter.draw(i, frame, to_steady[i])]
        stack = np.vstack([cv2.resize(v, VIEW, interpolation=cv2.INTER_AREA) for v in views])
        video.write(stack)
        if i == 200:  # the still a page shows before the video loads
            cv2.imwrite(str(args.out.with_suffix(".jpg")), stack, [cv2.IMWRITE_JPEG_QUALITY, 72])
    video.release()


if __name__ == "__main__":
    main()
