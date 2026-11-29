"""Create a headless OpenGL context and draw one frame; exit 1 if that is impossible."""
from __future__ import annotations

import sys


def main() -> int:
    try:
        import numpy as np

        from .g3d.gl import GL, look_at, perspective
        from .g3d.material import Material
        from .g3d.primitives import sphere
        from .g3d.toy import ToyRenderer

        gl = GL(256, 144, 4)
        toy = ToyRenderer(gl)
        toy.set_camera(look_at((0, 1, 4), (0, 0.5, 0)), perspective(40, 256 / 144, 0.1, 50), (0, 1, 4))
        gl.begin((0.2, 0.3, 0.5, 1))
        toy.draw_sky((0.3, 0.5, 0.9), (0.7, 0.85, 1.0), (0.9, 0.95, 1.0))
        toy.draw(toy.upload(sphere(1.0).colored((1, 0.4, 0.2))), np.eye(4, dtype="float32"), Material())
        gl.end()
        frame = gl.read()
    except Exception as exc:  # noqa: BLE001
        print(f"GL UNAVAILABLE: {exc}", file=sys.stderr)
        return 1
    ok = bool((frame.reshape(-1, 3).std(axis=0) > 5).any())
    print(f"GL {'OK' if ok else 'BLANK'} renderer={gl.info['renderer']} version={gl.info['version']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
