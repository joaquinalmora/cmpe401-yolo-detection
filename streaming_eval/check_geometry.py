"""Independently compare the analytic annotations to opaque pixels from the original painter."""
import ast
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
generator = (HERE.parent / "native/generate_traffic.py").read_text()
nodes = ast.parse(generator).body
painter = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "car")
scope = {"Image": Image, "ImageDraw": ImageDraw}
exec(compile(ast.Module(body=[painter], type_ignores=[]), "fixture-car", "exec"), scope)
moving = next(ast.literal_eval(n.value) for n in nodes if isinstance(n, ast.Assign)
              and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "vehicles")
parked = next(ast.literal_eval(n.iter) for n in nodes if isinstance(n, ast.For)
              and isinstance(n.target, ast.Tuple) and [t.id for t in n.target.elts] == ["x", "y", "color"])
scene = json.loads(subprocess.check_output([sys.executable, str(HERE / "evaluate.py"), "--dump-fixture"]))
checked = 0
for frame, boxes in enumerate(scene["frames"]):
    expected = []
    objects = [(x, y, color, 1, False, True) for x, y, color in parked]
    for x, y, speed, color, van in moving:
        pos = ((x + speed * frame / 12 + 80) % 1120) - 80
        objects.append((pos, y, color, 1 if speed > 0 else -1, van, False))
    for params in objects:
        canvas = Image.new("RGBA", (960, 540))
        scope["car"](canvas, *params)
        box = canvas.getchannel("A").point([0] * 255 + [255]).getbbox()
        if box:
            expected.append(list(box))
    assert sorted(boxes) == sorted(expected), (frame, boxes, expected)
    checked += len(boxes)
print(f"PASS: {checked} visible boxes across {len(scene['frames'])} frames match opaque sprite pixels.")
