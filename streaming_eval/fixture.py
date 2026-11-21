"""Independent geometry adapter for the pinned procedural traffic scene."""
from functools import lru_cache

from PIL import Image, ImageDraw

WIDTH, HEIGHT, FPS = 960, 540, 12
GENERATOR_SHA256 = "3c27fad12bed944508bb53100ee6d97ebc26945cc00e7fba1425411715ffb77c"
PARKED = [(500, 48), (584, 48), (710, 48), (836, 48), (542, 120), (752, 120), (878, 120)]
# Start x, lane, pixels per second, van.
MOVING = [
    (45, 221, -35, False), (381, 221, -35, False), (782, 221, -35, False),
    (180, 270, -44, True), (648, 270, -44, False), (74, 323, 41, False),
    (441, 323, 41, False), (870, 323, 41, False), (248, 373, 32, True), (730, 373, 32, False),
]


@lru_cache
def silhouette(van, direction, parked):
    length, width = (59, 27) if van else (52, 24)
    mask = Image.new("L", (length + 16, width + 16))
    pen = ImageDraw.Draw(mask)
    pen.rounded_rectangle((5, 5, length + 5, width + 5), radius=6, fill=255)
    for x in (12, length - 5):
        for top, bottom in [(3, 10), (width + 3, width + 9)]:
            pen.rounded_rectangle((x, top, x + 8, bottom), radius=2, fill=255)
    if direction < 0:
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if parked:
        mask = mask.transpose(Image.Transpose.ROTATE_90)
    return mask


def visible_box(x, y, van=False, direction=1, parked=False):
    mask = silhouette(van, direction, parked)
    left, top = round(x - mask.width / 2), round(y - mask.height / 2)
    crop_left = max(0, -left)
    crop_right = min(mask.width, WIDTH - left)
    if crop_left >= crop_right:
        return None
    bounds = mask.crop((crop_left, 0, crop_right, mask.height)).getbbox()
    if bounds:
        x1, y1, x2, y2 = bounds
        return [left + crop_left + x1, top + y1, left + crop_left + x2, top + y2]


def build_scene():
    fixed = [visible_box(x, y, parked=True) for x, y in PARKED]
    frames = []
    for frame in range(120):
        boxes = fixed.copy()
        for x, y, speed, van in MOVING:
            center = (x + speed * frame / FPS + 80) % (WIDTH + 160) - 80
            box = visible_box(center, y, van, speed)
            if box:
                boxes.append(box)
        frames.append(boxes)
    return {"fps": FPS, "frame_size": [WIDTH, HEIGHT], "frames": frames,
            "regions": {"road": [40, 195, 920, 400], "parking": [470, 14, 925, 145]}}
