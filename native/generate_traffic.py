"""Original procedural aerial traffic, drawn from shapes with Pillow."""
import argparse
import json
from pathlib import Path
import random
import subprocess

from PIL import Image, ImageDraw

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True, help='New output directory')
ROOT = parser.parse_args().output.resolve()
ROOT.mkdir(parents=True, exist_ok=False)
WIDTH, HEIGHT, FPS, SECONDS = 960, 540, 12, 10
randomizer = random.Random(401)

background = Image.new('RGB', (WIDTH, HEIGHT), '#8c9c78')
draw = ImageDraw.Draw(background)
for _ in range(18000):
    x, y = randomizer.randrange(WIDTH), randomizer.randrange(HEIGHT)
    draw.point((x, y), fill=randomizer.choice(['#879771', '#92a27c', '#83966d']))

# Sidewalks and a four-lane road, viewed directly from above.
draw.rectangle((0, 175, 960, 419), fill='#c8c5b9')
draw.rectangle((0, 195, 960, 399), fill='#50555a')
for _ in range(16000):
    x, y = randomizer.randrange(WIDTH), randomizer.randrange(197, 399)
    draw.point((x, y), fill=randomizer.choice(['#565b5f', '#4d5357', '#55595e']))
draw.line((0, 197, 960, 197), fill='#e1ded1', width=2)
draw.line((0, 398, 960, 398), fill='#e1ded1', width=2)
for y in (245, 348):
    for x in range(-20, WIDTH, 63):
        draw.rectangle((x, y, x + 31, y + 2), fill='#d6d5ce')
draw.line((0, 294, 960, 294), fill='#d4b66a', width=2)
draw.line((0, 300, 960, 300), fill='#d4b66a', width=2)

for x in range(0, WIDTH, 36):
    draw.line((x, 176, x, 192), fill='#b2b1a7')
    draw.line((x, 404, x, 419), fill='#b2b1a7')

# Two low buildings, rooftop equipment and a small car park.
def building(box, roof):
    left, top, right, bottom = box
    draw.rectangle((left + 9, top + 10, right + 12, bottom + 13), fill='#66765d')
    draw.rectangle(box, fill='#ded7c8', outline='#8c8c82', width=3)
    draw.rectangle((left + 7, top + 7, right - 7, bottom - 7), fill=roof)
    for x in range(left + 30, right - 20, 58):
        draw.rectangle((x + 3, top + 30, x + 30, top + 54), fill='#666e6a')
        draw.rectangle((x, top + 27, x + 27, top + 50), fill='#c4c8c4', outline='#949e9c')
        for vent in range(top + 31, top + 48, 4):
            draw.line((x + 5, vent, x + 23, vent), fill='#8e9996')
    for x in range(left + 15, right - 12, 30):
        draw.rectangle((x, bottom - 4, x + 16, bottom), fill='#567174')

building((20, 18, 368, 139), '#b4b7ae')
building((32, 458, 321, 566), '#c5b9a0')
building((752, 450, 973, 564), '#a5adb0')
draw.rectangle((470, 14, 925, 144), fill='#777d7a')
for x in range(480, 925, 42):
    draw.line((x, 22, x, 73), fill='#d2cec1', width=2)
    draw.line((x, 96, x, 139), fill='#d2cec1', width=2)
draw.line((480, 73, 920, 73), fill='#aaa99f')
draw.line((480, 96, 920, 96), fill='#aaa99f')

def car(canvas, x, y, color, direction=1, van=False, vertical=False):
    length, width = (59, 27) if van else (52, 24)
    sprite = Image.new('RGBA', (length + 16, width + 16))
    pen = ImageDraw.Draw(sprite)
    pen.rounded_rectangle((10, 10, length + 11, width + 10), radius=7, fill=(15, 22, 25, 90))
    for wheel_x in (12, length - 5):
        pen.rounded_rectangle((wheel_x, 3, wheel_x + 8, 10), radius=2, fill='#202629')
        pen.rounded_rectangle((wheel_x, width + 3, wheel_x + 8, width + 9), radius=2, fill='#202629')
    pen.rounded_rectangle((5, 5, length + 5, width + 5), radius=6, fill=color, outline='#4a5152', width=1)
    pen.rounded_rectangle((18, 7, length - 10, width + 3), radius=4, fill=color)
    pen.polygon([(length - 12, 8), (length - 7, 10), (length - 7, width), (length - 12, width + 2)], fill='#39515a')
    pen.polygon([(17, 8), (21, 10), (21, width), (17, width + 2)], fill='#435c64')
    pen.line((23, 8, length - 15, 8), fill='#d4dddc', width=1)
    pen.line((23, width + 2, length - 15, width + 2), fill='#768489', width=1)
    pen.line((length + 3, 11, length + 3, 15), fill='#f6edcf', width=2)
    pen.line((length + 3, width - 1, length + 3, width + 2), fill='#f6edcf', width=2)
    pen.line((7, 10, 7, 14), fill='#b45347', width=2)
    pen.line((7, width - 1, 7, width + 2), fill='#b45347', width=2)
    if direction < 0:
        sprite = sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if vertical:
        sprite = sprite.rotate(90, expand=True)
    canvas.paste(sprite, (round(x - sprite.width / 2), round(y - sprite.height / 2)), sprite)

for x, y, color in [(500, 48, '#d9dfdc'), (584, 48, '#677b8d'), (710, 48, '#9b5450'),
                    (836, 48, '#e1ded1'), (542, 120, '#c4cbd0'), (752, 120, '#465b65'), (878, 120, '#c3ac7d')]:
    car(background, x, y, color, vertical=True)

def tree(x, y, radius):
    shade = Image.new('RGBA', background.size)
    pen = ImageDraw.Draw(shade)
    pen.ellipse((x - radius + 11, y - radius + 13, x + radius + 17, y + radius + 18), fill=(34, 50, 32, 70))
    background.paste(shade, (0, 0), shade)
    pen = ImageDraw.Draw(background)
    pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill='#49674c')
    for _ in range(35):
        dx = randomizer.uniform(-radius * .7, radius * .7)
        dy = randomizer.uniform(-radius * .7, radius * .7)
        size = randomizer.uniform(4, 10)
        pen.ellipse((x + dx - size, y + dy - size, x + dx + size, y + dy + size),
                    fill=randomizer.choice(['#57794f', '#628556', '#6d8a58', '#4e704a']))

for x, y, radius in [(54, 163, 19), (191, 161, 21), (330, 163, 19), (413, 60, 27),
                     (423, 145, 22), (949, 160, 24), (403, 467, 29), (552, 486, 24),
                     (680, 468, 26), (911, 436, 18)]:
    tree(x, y, radius)

vehicles = [(45, 221, -35, '#dfe4e2', False), (381, 221, -35, '#a5544d', False),
            (782, 221, -35, '#718c9d', False), (180, 270, -44, '#d2c9b4', True),
            (648, 270, -44, '#43596d', False), (74, 323, 41, '#78938e', False),
            (441, 323, 41, '#e0e1d6', False), (870, 323, 41, '#bd7553', False),
            (248, 373, 32, '#b5c1ca', True), (730, 373, 32, '#b8a16f', False)]

command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264',
           '-threads', '2', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(ROOT / 'traffic.mp4')]
encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
for frame_number in range(FPS * SECONDS):
    image = background.copy()
    for x, y, speed, color, van in vehicles:
        position = ((x + speed * frame_number / FPS + 80) % (WIDTH + 160)) - 80
        car(image, position, y, color, direction=1 if speed > 0 else -1, van=van)
    if frame_number == FPS * 4:
        image.save(ROOT / 'verification.png')
    encoder.stdin.write(image.tobytes())
encoder.stdin.close()
if encoder.wait():
    raise SystemExit('ffmpeg failed')
(ROOT / 'provenance.json').write_text(json.dumps(dict(
    kind='original procedural synthetic aerial traffic', generator='generate_traffic.py',
    source_assets='Pillow drawing primitives only', seed=401, width=WIDTH, height=HEIGHT,
    fps=FPS, seconds=SECONDS, frames=FPS * SECONDS, external_media=False,
    purpose='Local demo playback and overlay verification',
    motion='Constant velocity within lanes; opposite directions on opposite sides of the median',
    verification_frame=FPS * 4,
), indent=2) + '\n')
