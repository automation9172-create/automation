"""Contact sheet: N variants of each animal (rows) with the identity result. Usage: python tools/animal_sheet.py out.png N dog horse ..."""
from __future__ import annotations

from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from long3d.g3d.gl import GL, look_at, perspective  # noqa: E402
from long3d.g3d.material import Material  # noqa: E402
from long3d.g3d.toy import ToyRenderer  # noqa: E402
from long3d.g3d.xform import compose, rot, scale  # noqa: E402
from long3d.strict import identity  # noqa: E402
from long3d.strict.objects import GENERATORS, _balanced  # noqa: E402

CELL = 200


def main() -> None:
    out, count, words = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    gl = GL(CELL, CELL, 4)
    toy = ToyRenderer(gl)
    toy.set_camera(look_at((0, 0.6, 2.6), (0, 0.05, 0)), perspective(36, 1, 0.1, 50), (0, 0.6, 2.6))
    sheet = Image.new("RGB", (count * CELL, len(words) * CELL))
    draw = ImageDraw.Draw(sheet)
    rng = random.Random(3)
    for row, word in enumerate(words):
        passed = 0
        for col in range(count):
            built = GENERATORS[word](rng)
            mesh, parts = built[0], (built[2] if len(built) > 2 else None)
            ok = not identity.check(word, mesh, parts)
            passed += ok
            gpu = toy.upload(_balanced(mesh))
            gl.begin((0.62, 0.8, 0.96, 1))
            toy.draw_sky((0.45, 0.65, 0.92), (0.75, 0.88, 1), (0.92, 0.96, 1))
            toy.draw(gpu, compose(rot("y", 38), rot("x", -6), scale(1.5)), Material(spec=0.45))
            gl.end()
            sheet.paste(Image.fromarray(gl.read()), (col * CELL, row * CELL))
            gpu.release()
            draw.text((col * CELL + 6, row * CELL + 4), f"{word} {col + 1}{'' if ok else ' FAIL'}", fill=(0, 0, 0))
        print(f"{word}: identity {passed}/{count}")
    sheet.save(out)


if __name__ == "__main__":
    main()
