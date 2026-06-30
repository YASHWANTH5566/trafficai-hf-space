"""
Build-time helper for the Hugging Face Space image.

Generates short synthetic placeholder video clips with OpenCV (moving boxes
that vaguely resemble vehicles drifting toward a stop line) so the Space has
*something* to process out of the box, with zero dependency on any external
video URL staying alive. This is a placeholder for demoing the pipeline
end-to-end (detection will mostly find nothing meaningful in these synthetic
clips - YOLO wasn't trained on colored rectangles), not a real traffic demo.

For an actual demo with real detections, replace videos/north.mp4 (etc.) with
real traffic footage after the Space is created - see videos/README.md.
"""
import cv2
import numpy as np

from pathlib import Path

VIDEOS_DIR = Path(__file__).parent / "videos"
WIDTH, HEIGHT = 640, 360
FPS = 15
DURATION_S = 8
LANES = ["north", "south", "east", "west"]


def make_clip(path: Path, seed: int) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, FPS, (WIDTH, HEIGHT))
    rng = np.random.default_rng(seed)
    n_frames = FPS * DURATION_S

    # A handful of rectangles drifting downward (toward a "stop line" 60% down
    # the frame), looping back to the top once they pass it - enough motion
    # for ByteTrack to have something to track, even if YOLO's confidence on
    # plain rectangles will be near zero.
    boxes = [
        {"x": rng.integers(50, WIDTH - 100), "y": float(rng.integers(0, HEIGHT)), "speed": rng.uniform(1.5, 3.5)}
        for _ in range(4)
    ]

    for _ in range(n_frames):
        frame = np.full((HEIGHT, WIDTH, 3), (24, 26, 31), dtype=np.uint8)
        cv2.line(frame, (0, int(HEIGHT * 0.6)), (WIDTH, int(HEIGHT * 0.6)), (60, 60, 60), 1)
        for b in boxes:
            b["y"] += b["speed"]
            if b["y"] > HEIGHT:
                b["y"] = -40.0
            x, y = int(b["x"]), int(b["y"])
            cv2.rectangle(frame, (x, y), (x + 40, y + 24), (90, 140, 90), -1)
        writer.write(frame)
    writer.release()


def main() -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    for i, lane in enumerate(LANES):
        target = VIDEOS_DIR / f"{lane}.mp4"
        if not target.exists():
            make_clip(target, seed=i)
            print(f"Generated placeholder clip: {target}")


if __name__ == "__main__":
    main()
