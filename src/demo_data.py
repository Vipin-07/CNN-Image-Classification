"""Generate explicitly synthetic shapes for testing the full CNN pipeline."""
from pathlib import Path
import random
from PIL import Image, ImageDraw

def generate(root, count=32, seed=42):
    root = Path(root)
    rng = random.Random(seed)
    for name in ("circles", "squares"):
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            im = Image.new("RGB", (150, 150), (20, 30, 45))
            draw = ImageDraw.Draw(im)
            x, y = rng.randint(22, 48), rng.randint(22, 48)
            width = rng.randint(54, 82)
            box = (x, y, x+width, y+width)
            color = (rng.randint(120, 245), rng.randint(120, 245), rng.randint(120, 245))
            if name == "circles":
                draw.ellipse(box, fill=color)
            else:
                draw.rectangle(box, fill=color)
            im.save(folder / f"{i:03d}.png")
    return root
