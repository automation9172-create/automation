"""3D education scenes for the long A-Z lesson.

``Gl3DAssembler`` is the production lesson renderer (``phonics_engine.simple_renderer``) with one change: every education
scene is drawn as a real 3D scene instead of a flat PNG on a background card. Each scene has a big 3D capital letter, a 3D
lowercase letter, and the object turned into a puffy 3D toy that drops in and dances, over a generated 3D stage. Voice, echo,
music, provider footage clips, the 4K export and the originality history all stay the engine's own.
"""
from __future__ import annotations

import colorsys
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from phonics_engine.simple_renderer import SimpleVideoAssembler
from .g3d.camera import camera_at, sample_camera
from .g3d.gl import GL
from .g3d.inflate import add_googly_eyes, inflate_image, letter_picture, load_picture, sample_inflate
from .g3d.material import Material
from .g3d.mesh import Mesh
from .g3d.motion import STYLES, DanceGenome, pose_at, sample_dance, spring_pop
from .g3d.overlay import TextBank, readable_colours
from .g3d.stage import Ambient, sample_stage
from .g3d.toy import ToyRenderer
from .g3d.xform import compose, rot, scale, translate

SLOTS = [-2.55, 0.0, 2.55]
ROLES = [("U", "O", "L"), ("U", "L", "O"), ("O", "U", "L"), ("L", "U", "O"), ("O", "L", "U"), ("L", "O", "U")]
LETTER_HEIGHT, OBJECT_HEIGHT, OBJECT_WIDTH = 2.5, 2.8, 3.1


def _hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(h % 1.0, s, v)


def _rgb255(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    return tuple(int(c * 255) for c in rgb)  # type: ignore[return-value]


def letter_with_eyes(mesh: Mesh, seed: int) -> Mesh:
    """Two small eyes on the top stroke of a letter (the stroke is found from the mesh, not guessed)."""
    lo, hi = mesh.bbox()
    height = hi[1] - lo[1]
    band = mesh.pos[(mesh.pos[:, 1] > hi[1] - 0.18 * height) & (mesh.pos[:, 2] > 0)]
    if len(band) < 10:
        return mesh
    centre = float(np.median(band[:, 0]))
    rng = np.random.default_rng(seed)
    size = float(rng.uniform(0.045, 0.065)) * height
    from shorts_engine.g3d import primitives
    from .g3d.mesh import merge, transform
    parts = [mesh]
    for sign in (-1, 1):
        x = centre + sign * 0.07 * height
        near = band[np.abs(band[:, 0] - x) < size * 2]
        z = float(near[:, 2].max()) if len(near) else float(band[:, 2].max())
        y = float(hi[1] - 0.09 * height)
        parts.append(transform(primitives.sphere(1.0, 10, 14).colored((1, 1, 1)), compose(translate(x, y, z), scale(size, size, size * 0.8))))
        parts.append(transform(primitives.sphere(1.0, 8, 10).colored((0.05, 0.05, 0.08)), compose(translate(x - sign * 0.1 * size, y - 0.05 * size, z + size * 0.55), scale(size * 0.5))))
    out = merge(parts)
    out.anchors.update(mesh.anchors)
    return out


class Gl3DAssembler(SimpleVideoAssembler):
    """SimpleVideoAssembler whose education scenes are 3D."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._gl: GL | None = None
        self._toy: ToyRenderer | None = None
        self._texts: TextBank | None = None
        self._video_seed = 1
        self.scene_log: list[str] = []
        # Software OpenGL on a CI runner can be slow: once the 3D scenes have used this many seconds, the rest of the
        # lesson is rendered with the engine's own flat renderer, so a run never overruns its time limit.
        self._budget = float(os.environ.get("LONG3D_BUDGET_SECONDS", "2400"))
        self._spent = 0.0
        self._disabled = False

    # one GL context per run; meshes are uploaded per scene and released after it
    def _context(self) -> tuple[GL, ToyRenderer, TextBank]:
        if self._gl is None:
            self._gl = GL(self.width, self.height, 4)
            self._toy = ToyRenderer(self._gl)
            font = self._find_font(0)
            if font is None:
                raise RuntimeError("no font available for 3D text")
            self._texts = TextBank(self._gl.ctx, font)
            self._texts.max_width = int(self.width * 0.8)
        assert self._toy is not None and self._texts is not None
        return self._gl, self._toy, self._texts

    def render(self, plan, pixabay):
        first = plan.educational_scenes[0].visual_seed if plan.educational_scenes else 1
        self._video_seed = int(hashlib.sha256(f"{first}-{len(plan.educational_scenes)}-{plan.background_path.name}".encode()).hexdigest()[:8], 16)
        return super().render(plan, pixabay)

    def _render_educational_segment(self, scene, background_path, output_path) -> None:
        if self._disabled or self._spent > self._budget:
            if not self._disabled:
                self.logger.warning("3d_time_budget_used_switching_to_flat_renderer spent=%.0fs budget=%.0fs", self._spent, self._budget)
                self._disabled = True
            super()._render_educational_segment(scene, background_path, output_path)
            return
        started = time.time()
        try:
            self._render_3d_scene(scene, output_path)
        except Exception as exc:  # noqa: BLE001 - never lose a scene: fall back to the engine's own flat renderer
            self.logger.warning("3d_scene_failed_using_flat_renderer index=%s error=%s", scene.index, exc)
            if self._gl is None:   # no OpenGL at all: do not retry it for every scene
                self._disabled = True
            super()._render_educational_segment(scene, background_path, output_path)
        finally:
            self._spent += time.time() - started

    def _render_3d_scene(self, scene, output_path: Path) -> None:
        gl, toy, texts = self._context()
        seed = scene.visual_seed
        duration = scene.duration
        fps = self.config.fps
        stage = sample_stage(self._video_seed)
        camera = sample_camera(self._video_seed + scene.index // 6)
        camera.distance = 7.6 + (camera.distance - 5.6) * 0.4
        camera.target_y = 1.55
        camera.fov = 42.0
        dance = sample_dance(seed)
        dance = DanceGenome(STYLES[scene.motion_variant % len(STYLES)], dance.amp, dance.squash, dance.stretch, dance.roll, dance.turn, dance.beats_per_move)
        spb = 0.52 + 0.04 * (scene.motion_variant % 4)
        toy.set_lights(stage.lights)
        ambient = Ambient(stage, seed, spread=1.7)
        meshes: list = []
        font = self._find_font(scene.font_variant)
        hue = (seed * 0.61803) % 1.0
        upper_rgb = _rgb255(_hsv(hue, 0.85, 0.92))
        lower_rgb = _rgb255(_hsv(hue + 0.08, 0.8, 0.95))
        letter_params = sample_inflate(seed + 5, eyes=False)

        def upload(mesh: Mesh):
            gpu = toy.upload(mesh)
            meshes.append(gpu)
            return gpu

        upper = letter_with_eyes(inflate_image(letter_picture(scene.letter.upper(), font, upper_rgb), letter_params, seed, 1.0, res=200), seed) if scene.letter_has_eyes \
            else inflate_image(letter_picture(scene.letter.upper(), font, upper_rgb), letter_params, seed, 1.0, res=200)
        lower = inflate_image(letter_picture(scene.letter.lower(), font, lower_rgb), sample_inflate(seed + 9, eyes=False), seed, 1.0, res=200)
        lower = letter_with_eyes(lower, seed + 1) if scene.letter_has_eyes else lower
        toy_mesh = inflate_image(load_picture(scene.asset.png_path), sample_inflate(seed, eyes=None), seed, 1.0)
        gpu_u, gpu_l, gpu_o, gpu_amb = upload(upper), upload(lower), upload(toy_mesh), upload(ambient.mesh)

        def fit(mesh: Mesh, height: float, width: float) -> float:
            size = mesh.size()
            return float(min(height / size[1], width / size[0]))

        fits = {"U": fit(upper, LETTER_HEIGHT, 2.6), "L": fit(lower, LETTER_HEIGHT * 0.9, 2.4), "O": fit(toy_mesh, OBJECT_HEIGHT, OBJECT_WIDTH)}
        gpus = {"U": gpu_u, "L": gpu_l, "O": gpu_o}
        roles = ROLES[scene.layout_variant % len(ROLES)]
        stagger = (scene.layout_variant // len(ROLES)) % 2 == 1
        place = {role: (SLOTS[i], 1.55 + (0.35 if stagger and i == 1 else 0.0) - (0.2 if stagger and i == 0 else 0.0)) for i, role in enumerate(roles)}
        reveal = {"U": 0.15, "O": max(0.45, scene.teacher_start - 0.1), "L": max(0.9, scene.student_start - 0.45)}
        fill, outline = readable_colours(stage.mid)
        caption_fill = _hsv(scene.text_color_variant / 10.0 + 0.05, 0.25, 1.0) if luminance_dark(stage.mid) else fill
        caption_a = f"{scene.letter.upper()} is for {scene.asset.display_name}"
        caption_b = f"{scene.letter.upper()} {scene.letter.lower()} {scene.asset.display_name}"
        solid = Material(spec=0.55)

        command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{self.width}x{self.height}", "-r", str(fps), "-i", "-"]
        command += self._silent_input() + ["-i", str(scene.teacher_audio), "-i", str(scene.student_audio)]
        fade = self.config.visual_fade_seconds
        filters = [
            f"[0:v]vflip,format=yuv420p,fade=t=in:st=0:d={fade:.3f},fade=t=out:st={max(0, duration - fade):.3f}:d={fade:.3f}[video]",
            f"[1:a]atrim=duration={duration:.3f},aresample={self.config.audio_sample_rate},aformat=channel_layouts=stereo[silence]",
            self._teacher_filter(2, scene),
            f"[3:a]atrim=duration={scene.student_duration:.3f},aresample={self.config.audio_sample_rate},aformat=channel_layouts=stereo,"
            f"afade=t=in:st=0:d={self.config.voice_fade_seconds:.3f},adelay={round(scene.student_start * 1000)}:all=1[student]",
            "[teacher][student][silence]amix=inputs=3:duration=longest:normalize=0[audio]",
        ]
        command += ["-filter_complex", ";".join(filters), "-map", "[video]", "-map", "[audio]", "-t", f"{duration:.3f}"] + self._encode_args() + [str(output_path)]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for frame in range(int(duration * fps)):
                t = frame / fps
                view, proj, eye = camera_at(camera, t, spb, self.width / self.height, (0.0, 0.0))
                toy.set_camera(view, proj, eye)
                gl.begin((*stage.mid, 1.0))
                toy.draw_sky(stage.top, stage.mid, stage.bot, stage.horizon, stage.glow, stage.glow_col, stage.layers, t)
                for item in ambient.items:
                    x, y, z, spin = ambient.placement(item, t)
                    toy.draw(gpu_amb, compose(translate(x, y, z), rot("y", spin), scale(item.size)), ambient.material(item))
                shadows = []
                for role in ("U", "O", "L"):
                    u = t - reveal[role]
                    if u < 0:
                        continue
                    x, y = place[role]
                    if role == "O":
                        k = min(1.0, u / 0.6)
                        drop = 3.5 * (1 - k) ** 2 + (0.18 * abs(np.sin(u * 9.0)) * np.exp(-u * 3.0) if u > 0.6 else 0.0)
                        pose = pose_at(dance, u, spb)
                        size = fits["O"] * min(1.0, u * 4.0)
                        model = compose(translate(x, y + drop + pose.dy, 0), rot("y", pose.turn), rot("z", pose.roll), scale(size * pose.sx, size * pose.sy, size * pose.sx))
                        shadows.append((x, 0.0, 1.3, 0.3))
                    else:
                        bob = 0.05 * np.sin(t * 3.0 + (0 if role == "U" else 1.5)) + (0.06 * abs(np.sin(2 * np.pi * (t - reveal[role]) / (spb * 2))))
                        model = compose(translate(x, y + bob, 0), rot("y", 10 * np.sin(t * 1.4 + (0 if role == "U" else 2.0))), scale(fits[role] * spring_pop(u)))
                    if np.max(np.abs(model[:3, :3])) > 0.01:
                        toy.draw(gpus[role], model, solid)
                toy.draw_floor(stage.floor, stage.floor2, stage.floor_kind, stage.floor_scale, stage.floor_reflect, shadows=shadows[:8])
                caption = caption_a if t < scene.student_start else caption_b
                tex, w_px, h_px = texts.texture(caption, 120, caption_fill, outline)
                pop = max(0.01, spring_pop(t - (0.2 if t < scene.student_start else scene.student_start), 3.5, 7.0))
                toy.draw_overlay(tex, 0.0, -0.74, 2.0 * w_px / self.width * pop, 2.0 * h_px / self.height * pop)
                gl.end()
                proc.stdin.write(gl.read_rgba().tobytes())
            proc.stdin.close()
            err = proc.stderr.read()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg failed: " + err.decode(errors="replace")[-300:])
        finally:
            if proc.poll() is None:
                proc.kill()
            for gpu in meshes:
                gpu.release()
        self.scene_log.append(f"{scene.index}:{scene.letter}:{scene.asset.name}:{[r for r in roles]}")


def luminance_dark(rgb: tuple[float, float, float]) -> bool:
    return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) < 0.35
