"""Contact sheet of generated objects. Usage: python tools/object_sheet.py out.png word [word ...]"""
from __future__ import annotations

from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from long3d.g3d.gl import GL, look_at, perspective  # noqa: E402
from long3d.g3d.material import Material  # noqa: E402
from long3d.g3d.toy import ToyRenderer  # noqa: E402
from long3d.g3d.xform import compose, rot, scale  # noqa: E402
from long3d.strict.objects import GENERATORS, _balanced  # noqa: E402


def main() -> None:
    out, words = Path(sys.argv[1]), sys.argv[2:]
    cols = min(6, len(words))
    rows = -(-len(words) // cols)
    gl = GL(256, 256, 4)
    toy = ToyRenderer(gl)
    toy.set_camera(look_at((0, 0.7, 2.8), (0, 0, 0)), perspective(38, 1, 0.1, 50), (0, 0.7, 2.8))
    sheet = Image.new("RGB", (cols * 256, rows * 256))
    rng = random.Random(11)
    for i, word in enumerate(words):
        mesh = GENERATORS[word](rng)[0]
        gpu = toy.upload(_balanced(mesh))
        gl.begin((0.55, 0.75, 0.95, 1))
        toy.draw_sky((0.4, 0.6, 0.9), (0.7, 0.85, 1), (0.9, 0.95, 1))
        toy.draw(gpu, compose(rot("y", 28), rot("x", -10), scale(1.5)), Material(spec=0.5))
        gl.end()
        sheet.paste(Image.fromarray(gl.read()), ((i % cols) * 256, (i // cols) * 256))
        gpu.release()
    sheet.save(out)


if __name__ == "__main__":
    main()
