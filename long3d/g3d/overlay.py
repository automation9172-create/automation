"""Text overlays (captions, countdowns) and full-screen transitions."""
from __future__ import annotations

from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REF_W, REF_H = 1080, 1920       # overlays are laid out in reference pixels, whatever the render size
MAX_TEXT_W = 840                # keeps text out of the right-hand Shorts UI strip
SAFE_CENTER_X = -0.13           # NDC x of the safe area's centre (left of the UI strip)
SAFE_Y_MIN = -0.56


def luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def readable_colours(background: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(fill, outline) for text over ``background``. The outline carries the contrast, so fill and outline must differ by >= 4.5:1,
    and the outline must also stand apart from the background."""
    dark, light = (0.07, 0.07, 0.12), (1.0, 1.0, 1.0)
    fill, outline = (light, dark) if luminance(background) > 0.18 else (light, dark)
    if contrast_ratio(outline, background) < 1.4:        # very dark stage: flip so the text still pops
        fill, outline = dark, light
    return fill, outline


class TextBank:
    def __init__(self, ctx: moderngl.Context, font: Path) -> None:
        self.ctx, self.font = ctx, font
        self.max_width = MAX_TEXT_W   # long (landscape) videos raise this
        self._cache: dict[tuple, tuple[moderngl.Texture, int, int]] = {}

    def texture(self, text: str, px: int, fill: tuple[float, float, float], outline: tuple[float, float, float]) -> tuple[moderngl.Texture, int, int]:
        key = (text, px, fill, outline)
        if key not in self._cache:
            self._cache[key] = self._make(text, px, fill, outline)
        return self._cache[key]

    def _lines(self, text: str, px: int) -> list[str]:
        font = ImageFont.truetype(str(self.font), px)
        if font.getlength(text) <= self.max_width or " " not in text:
            return [text]
        words = text.split()
        best = min(range(1, len(words)), key=lambda i: abs(font.getlength(" ".join(words[:i])) - font.getlength(" ".join(words[i:]))))
        return [" ".join(words[:best]), " ".join(words[best:])]

    def _make(self, text: str, px: int, fill, outline) -> tuple[moderngl.Texture, int, int]:
        lines = self._lines(text, px)
        font = ImageFont.truetype(str(self.font), px)
        while max(font.getlength(line) for line in lines) > self.max_width and px > 56:
            px -= 4
            font = ImageFont.truetype(str(self.font), px)
        stroke = max(4, px // 9)
        line_h = int(px * 1.15)
        width = int(max(font.getlength(line) for line in lines)) + stroke * 4
        height = line_h * len(lines) + stroke * 4
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        for i, line in enumerate(lines):
            draw.text((width / 2, stroke * 2 + line_h * (i + 0.5)), line, font=font, fill=tuple(int(c * 255) for c in fill) + (255,),
                      stroke_width=stroke, stroke_fill=tuple(int(c * 255) for c in outline) + (255,), anchor="mm")
        texture = self.ctx.texture(image.size, 4, image.tobytes())
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return texture, width, height


TRANSITION_VS = """
#version 330
out vec2 v_uv;
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); v_uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""
TRANSITION_FS = """
#version 330
uniform float u_p; uniform int u_kind; uniform vec3 u_col; uniform float u_aspect;
in vec2 v_uv; out vec4 o;
void main(){
  vec2 d = (v_uv - 0.5) * vec2(u_aspect, 1.0);
  float r = length(d) / 0.95;
  float s = u_kind == 0 ? v_uv.x : (u_kind == 1 ? (v_uv.x + v_uv.y) * 0.5 : (u_kind == 2 ? r : 1.0 - r));
  float lo = max(u_p - 1.0, 0.0), hi = min(u_p, 1.0);
  if (!(s <= hi && s >= lo)) discard;
  o = vec4(u_col, 1.0);
}
"""
KINDS = {"wipe_h": 0, "wipe_diag": 1, "wipe_circle": 2, "iris": 3}
LENGTH = 0.6


class Transitions:
    def __init__(self, ctx: moderngl.Context, aspect: float) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=TRANSITION_VS, fragment_shader=TRANSITION_FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.aspect = aspect

    def draw(self, style: str, time: float, centre: float, colour: tuple[float, float, float]) -> bool:
        """Cover the screen around ``centre`` seconds (full cover at the centre). Returns True if anything was drawn."""
        if style not in KINDS:
            return False
        p = 2.0 * (time - (centre - LENGTH / 2)) / LENGTH
        if not 0.0 < p < 2.0:
            return False
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        self.prog["u_p"].value, self.prog["u_kind"].value = float(p), KINDS[style]
        self.prog["u_col"].value, self.prog["u_aspect"].value = tuple(float(c) for c in colour), float(self.aspect)
        self.vao.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        return True


def text_ndc_size(width: int, height: int, scale: float = 1.0) -> tuple[float, float]:
    return 2.0 * width * scale / REF_W, 2.0 * height * scale / REF_H


_ = np
