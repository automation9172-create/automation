"""The lesson look used by the most watched "A for Apple" videos.

A bright background, one huge glossy letter on the left, one huge clear picture on the right, the word in big coloured
capitals underneath, then a real video clip of the same thing with its caption. Everything else (voices, echo, music,
titles, thumbnails, 4K export, originality history) is the engine's own.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import subprocess

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, ImageStat

from long3d.strict.footage import FootageWindows, source_key

from .media import MediaError
from .simple_renderer import SimpleVideoAssembler

BUNDLED_FONT = "assets/fonts/LilitaOne-Regular.ttf"

# (top colour, bottom colour) of the big letter
LETTER_COLOURS = (
    ((255, 62, 48), (214, 0, 20)), ((255, 196, 0), (255, 98, 0)), ((255, 72, 170), (196, 0, 122)),
    ((40, 190, 255), (0, 92, 224)), ((74, 220, 70), (0, 142, 40)), ((170, 92, 255), (96, 30, 214)),
    ((255, 130, 20), (232, 40, 0)), ((0, 214, 200), (0, 128, 160)), ((255, 90, 110), (200, 0, 70)),
    ((90, 130, 255), (40, 40, 200)),
)
WORD_COLOURS = ((230, 20, 30), (255, 120, 0), (20, 160, 40), (0, 110, 230), (140, 40, 210), (232, 0, 130))
SPRINKLE_COLOURS = ((255, 255, 255), (255, 230, 0), (0, 225, 255), (80, 240, 90), (255, 80, 180), (90, 90, 255))

# Clips that do not show their word clearly (nearly black, or a different subject): the picture is shown instead.
UNCLEAR_CLIPS = frozenset({"candle", "xray_fish", "xray_hand", "unicorn", "yo_yo", "xenops"})
MINIMUM_CLIP_BRIGHTNESS = 45
MINIMUM_BACKGROUND_SATURATION = 90
MINIMUM_BACKGROUND_BRIGHTNESS = 170


def _spring(t: float) -> float:
    """0 before the start, overshoots a little, settles at 1."""
    if t <= 0:
        return 0.0
    return 1.0 - math.exp(-9.0 * t) * math.cos(14.0 * t)


def _grow(mask: Image.Image, pixels: int) -> Image.Image:
    """Rounded outline of an alpha mask."""
    return mask.filter(ImageFilter.GaussianBlur(pixels * 0.6)).point(lambda v: min(255, max(0, (v - 14) * 12)))


class ShowcaseAssembler(SimpleVideoAssembler):
    """SimpleVideoAssembler with big animated letter, picture and word."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.windows = FootageWindows(Path(self.root) / ".phonics_work" / "footage_windows.json")
        self._backgrounds: dict[Path, Image.Image] = {}

    def render(self, plan, pixabay):
        try:
            return super().render(plan, pixabay)
        finally:
            self.windows.save()

    # ── drawing ──────────────────────────────────────────────────────────────────────────
    def _font(self, size: int) -> ImageFont.FreeTypeFont:
        bundled = Path(self.root) / BUNDLED_FONT
        path = bundled if bundled.is_file() else self._find_font(0)
        if path is None:
            raise MediaError("no usable font for the lesson text")
        return ImageFont.truetype(str(path), size)

    def _background(self, path: Path) -> Image.Image:
        """The lesson background, brightened. A washed-out one is swapped for a vivid one (same one for the whole video)."""
        if path not in self._backgrounds:
            def vivid(candidate: Path) -> bool:
                """A colourful daytime picture: dull, pale and night scenes are not."""
                with Image.open(candidate) as raw:
                    mean = ImageStat.Stat(raw.convert("RGB").resize((64, 36)).convert("HSV")).mean
                return mean[1] >= MINIMUM_BACKGROUND_SATURATION and mean[2] >= MINIMUM_BACKGROUND_BRIGHTNESS

            chosen = path
            if not vivid(path):
                others = sorted(p for p in path.parent.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
                random.Random(path.name).shuffle(others)
                chosen = next((p for p in others if vivid(p)), path)
            with Image.open(chosen) as raw:
                image = ImageOps.fit(raw.convert("RGB"), (self.width, self.height), Image.Resampling.LANCZOS)
            self._backgrounds[path] = ImageEnhance.Color(image).enhance(1.3)
        return self._backgrounds[path]

    def _sticker(self, face: Image.Image, mask: Image.Image, rim: tuple[int, int, int], unit: int) -> Image.Image:
        """White border, coloured rim and soft shadow around a shape, so it stands out from any background."""
        white = _grow(mask, unit)
        outer = _grow(white, max(2, unit // 2))
        out = Image.new("RGBA", mask.size, (0, 0, 0, 0))
        shadow = ImageChops.offset(outer, unit // 2, unit).filter(ImageFilter.GaussianBlur(unit // 2))
        out.paste((0, 0, 0, 255), (0, 0), shadow.point(lambda v: v * 0.4))
        out.paste((*rim, 255), (0, 0), outer)
        out.paste((255, 255, 255, 255), (0, 0), white)
        out.paste(face, (0, 0), mask)
        return out.crop(out.getbbox())

    def _letter(self, letter: str, colour: int, style: int, seed: int) -> Image.Image:
        font = self._font(int(self.height * 0.74))
        left, top, right, bottom = font.getbbox(letter)
        pad = self.height // 12
        size = (right - left + pad * 2, bottom - top + pad * 2)
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).text((pad - left, pad - top), letter, font=font, fill=255)
        upper, lower = LETTER_COLOURS[colour % len(LETTER_COLOURS)]
        ramp = Image.linear_gradient("L").resize(size)
        face = Image.composite(Image.new("RGB", size, lower), Image.new("RGB", size, upper), ramp)
        draw = ImageDraw.Draw(face)
        rng = random.Random(seed)
        step = self.height // 16
        for y in range(pad, size[1] - pad, step):
            for x in range(pad, size[0] - pad, step):
                px, py = x + rng.randint(-step // 4, step // 4), y + rng.randint(-step // 4, step // 4)
                ink = rng.choice(SPRINKLE_COLOURS)
                r = step // 6
                if style % 4 == 0:      # candy sprinkles
                    angle = rng.uniform(0, math.pi)
                    dx, dy = math.cos(angle) * r * 1.5, math.sin(angle) * r * 1.5
                    draw.line((px - dx, py - dy, px + dx, py + dy), fill=ink, width=max(3, r))
                elif style % 4 == 1:    # stars
                    points = [(px + math.sin(i * math.pi / 5) * r * (1.7 if i % 2 == 0 else 0.75),
                               py - math.cos(i * math.pi / 5) * r * (1.7 if i % 2 == 0 else 0.75)) for i in range(10)]
                    draw.polygon(points, fill=ink)
                elif style % 4 == 2:    # polka dots
                    draw.ellipse((px - r, py - r, px + r, py + r), fill=ink)
        # glossy highlight: the upper-left edge of every stroke is lighter
        edge = ImageChops.subtract(mask, ImageChops.offset(mask, self.height // 70, self.height // 55))
        face = Image.composite(Image.new("RGB", size, (255, 255, 255)), face, edge.filter(ImageFilter.GaussianBlur(5)).point(lambda v: v * 0.55))
        return self._sticker(face, mask, tuple(c // 2 for c in lower), self.height // 60)

    def _picture(self, path: Path, width: float, height: float) -> Image.Image:
        with Image.open(path) as raw:
            image = raw.convert("RGBA")
        box = image.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()
        image = image.crop(box) if box else image
        ratio = min(self.width * width / image.width, self.height * height / image.height)
        image = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.Resampling.LANCZOS)
        image = ImageEnhance.Color(image).enhance(1.2)
        pad = self.height // 18
        mask = Image.new("L", (image.width + pad * 2, image.height + pad * 2), 0)
        mask.paste(image.getchannel("A"), (pad, pad))
        face = Image.new("RGB", mask.size, (255, 255, 255))
        face.paste(image.convert("RGB"), (pad, pad))
        return self._sticker(face, mask, (60, 60, 90), self.height // 90)

    def _word(self, text: str, first_colour: int, size_ratio: float = 0.17) -> Image.Image:
        size = int(self.height * size_ratio)
        font = self._font(size)
        while font.getlength(text) > self.width * 0.9 and size > 40:
            size -= 8
            font = self._font(size)
        pad = self.height // 18
        _l, top, _r, bottom = font.getbbox(text)
        canvas = (int(font.getlength(text)) + pad * 2, bottom - top + pad * 2)
        mask = Image.new("L", canvas, 0)
        face = Image.new("RGB", canvas, WORD_COLOURS[first_colour % len(WORD_COLOURS)])
        x = float(pad)
        for number, char in enumerate(text):
            ImageDraw.Draw(mask).text((x, pad - top), char, font=font, fill=255)
            advance = font.getlength(char)
            ImageDraw.Draw(face).rectangle((x, 0, x + advance, canvas[1]), fill=WORD_COLOURS[(first_colour + number) % len(WORD_COLOURS)])
            x += advance
        return self._sticker(face, mask, (40, 30, 70), self.height // 90)

    @staticmethod
    def _place(frame: Image.Image, layer: Image.Image, x: float, y: float, sx: float, sy: float, angle: float = 0.0, cache: dict | None = None) -> None:
        """Paste a layer centred on (x, y). Sizes and angles are stepped so a scene can reuse the transformed copies."""
        if sx <= 0.02 or sy <= 0.02:
            return
        key = (id(layer), round(sx * 50), round(sy * 50), round(angle / 1.5))
        shaped = cache.get(key) if cache is not None else None
        if shaped is None:
            shaped = layer
            if key[1] != 50 or key[2] != 50:
                shaped = shaped.resize((max(1, layer.width * key[1] // 50), max(1, layer.height * key[2] // 50)), Image.Resampling.BILINEAR)
            if key[3]:
                shaped = shaped.rotate(key[3] * 1.5, resample=Image.Resampling.BILINEAR, expand=True)
            if cache is not None:
                cache[key] = shaped
        frame.paste(shaped, (int(x - shaped.width / 2), int(y - shaped.height / 2)), shaped)

    def _pipe(self, frames, duration: float, audio_inputs: list[str], audio_filters: list[str], output_path: Path) -> None:
        """Encode Pillow frames; audio input 1 onwards, the filters must end in [audio]."""
        fps = self.config.fps
        fade = self.config.visual_fade_seconds
        command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{self.width}x{self.height}", "-r", str(fps), "-i", "-"] + audio_inputs
        video = f"[0:v]format=yuv420p,fade=t=out:st={max(0, duration - fade):.3f}:d={fade:.3f}[video]"
        command += ["-filter_complex", ";".join([video, *audio_filters]), "-map", "[video]", "-map", "[audio]", "-t", f"{duration:.3f}"]
        command += self._encode_args() + [str(output_path)]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for number in range(int(round(duration * fps))):
                proc.stdin.write(frames(number / fps).tobytes())
            proc.stdin.close()
            error = proc.stderr.read()
            if proc.wait() != 0:
                raise MediaError("lesson scene encoding failed: " + error.decode(errors="replace")[-300:])
        except OSError as exc:
            raise MediaError(f"lesson scene encoding failed: {exc}") from exc
        finally:
            if proc.poll() is None:
                proc.kill()

    # ── scenes ───────────────────────────────────────────────────────────────────────────
    def _render_educational_segment(self, scene, background_path: Path, output_path: Path) -> None:
        background = self._background(background_path)
        # The history balancer gives most scenes of one video the same variant, so step by position to keep changing colour.
        letter = self._letter(scene.letter.upper(), scene.index * 3 + scene.text_color_variant, scene.index + scene.border_variant, scene.visual_seed)
        picture = self._picture(scene.asset.png_path, 0.48, 0.66)
        word = self._word(scene.asset.display_name.upper(), scene.overlay_color_variant)
        width, height = self.width, self.height
        # The first scene is complete from the first frame: that is what a viewer sees before deciding to stay.
        opening = scene.index == 1
        shown = {"letter": -9.0 if opening else 0.0, "picture": -9.0 if opening else 0.18, "word": -9.0 if opening else 0.36}
        style = scene.motion_variant
        cache: dict = {}

        def speaking(t: float, start: float, length: float) -> float:
            return abs(math.sin((t - start) * 9.0)) if start <= t < start + length else 0.0

        def frame(t: float) -> Image.Image:
            canvas = background.copy()
            said = max(speaking(t, scene.teacher_start, scene.teacher_duration), speaking(t, scene.student_start, scene.student_duration))
            grow = _spring(t - shown["letter"])
            tilt = math.sin(t * 2.2 + style) * 2.5
            self._place(canvas, letter, width * 0.25, height * 0.41 - said * height * 0.012, grow * (1 + 0.035 * said), grow * (1 + 0.035 * said), tilt, cache)
            grow = _spring(t - shown["picture"])
            hop = abs(math.sin(t * (3.0 + style % 3 * 0.5))) * height * 0.018
            self._place(canvas, picture, width * 0.70, height * 0.41 - hop, grow * (1 + 0.04 * said), grow * (1 + 0.02 * said), 0.0, cache)
            grow = _spring(t - shown["word"])
            self._place(canvas, word, width * 0.5, height * 0.855, grow, grow, 0.0, cache)
            return canvas

        duration = scene.duration
        rate = self.config.audio_sample_rate
        inputs = self._silent_input() + ["-i", str(scene.teacher_audio), "-i", str(scene.student_audio)]
        filters = [
            f"[1:a]atrim=duration={duration:.3f},aresample={rate},aformat=channel_layouts=stereo[silence]",
            self._teacher_filter(2, scene),
            f"[3:a]atrim=duration={scene.student_duration:.3f},aresample={rate},aformat=channel_layouts=stereo,"
            f"afade=t=in:st=0:d={self.config.voice_fade_seconds:.3f},adelay={round(scene.student_start * 1000)}:all=1[student]",
            "[teacher][student][silence]amix=inputs=3:duration=longest:normalize=0[audio]",
        ]
        self._pipe(frame, duration, inputs, filters, output_path)

    def _caption(self, letter: str, name: str, seed: int) -> Image.Image:
        return self._word(f"{letter.upper()} FOR {name.upper()}", seed, 0.11)

    def _brightness(self, source: Path, at: float) -> float:
        command = ["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(source), "-frames:v", "1",
                   "-vf", "scale=32:18,format=gray", "-f", "rawvideo", "-"]
        data = subprocess.run(command, capture_output=True, timeout=60).stdout
        return sum(data) / len(data) if data else 0.0

    def _window(self, source: Path, length: float) -> float:
        """A part of the clip that was never shown; when the clip is used up, the part shown longest ago."""
        key = source_key(source)
        total = self.media.probe_duration(source)
        start = self.windows.fresh_start(key, total, length)
        if start is None:
            taken = self.windows.used.get(key)
            if not taken:
                return 0.0
            begin, end = taken.pop(0)
            start = begin
            self.windows.claim(key, start, end - begin)
        else:
            self.windows.claim(key, start, length)
        return start

    def _render_real_video_segment(self, source: Path, scene, visual, output_path: Path) -> None:
        if scene.asset.name in UNCLEAR_CLIPS:
            raise MediaError(f"the {scene.asset.name} clips are unclear; showing the picture")
        start = self._window(Path(source), scene.duration)
        if self._brightness(Path(source), start + scene.duration / 2) < MINIMUM_CLIP_BRIGHTNESS:
            raise MediaError(f"{Path(source).name} is too dark; showing the picture")
        assert self.temporary_directory is not None
        caption = self.temporary_directory / f"caption_{scene.index:03d}.png"
        self._caption(scene.letter, scene.asset.display_name, visual.overlay_color_variant).save(caption)
        duration, fade, rate = scene.duration, self.config.visual_fade_seconds, self.config.audio_sample_rate
        command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-filter_threads", "2", "-filter_complex_threads", "2", "-threads", "2",
                   "-stream_loop", "-1", "-ss", f"{start:.3f}", "-i", str(source)] + self._image_input(caption) + self._silent_input()
        filters = [
            f"[0:v]setpts=PTS-STARTPTS,scale={self.width * 11 // 10}:{self.height * 11 // 10}:force_original_aspect_ratio=increase,crop={self.width}:{self.height},"
            f"fps={self.config.fps},eq=brightness=0.04:saturation=1.3:contrast=1.05[base]",
            f"[base][1:v]overlay=x=(main_w-overlay_w)/2:y=main_h-overlay_h-{self.height // 24},"
            f"fade=t=in:st=0:d={fade:.3f},fade=t=out:st={max(0, duration - fade):.3f}:d={fade:.3f},format=yuv420p[video]",
            f"[2:a]atrim=duration={duration:.3f},aresample={rate},aformat=channel_layouts=stereo[audio]",
        ]
        command += ["-filter_complex", ";".join(filters), "-map", "[video]", "-map", "[audio]", "-t", f"{duration:.3f}"] + self._encode_args() + [str(output_path)]
        self.media.run(command, f"Rendering video clip {scene.index}: {scene.asset.display_name}", timeout_seconds=self.config.ffmpeg_scene_timeout_seconds)

    def _render_png_fallback(self, scene, background: Path, output_path: Path) -> None:
        """No usable clip: the picture fills the screen, with the same caption."""
        canvas_background = self._background(background)
        picture = self._picture(scene.asset.png_path, 0.7, 0.68)
        caption = self._caption(scene.letter, scene.asset.display_name, scene.index)

        cache: dict = {}

        def frame(t: float) -> Image.Image:
            canvas = canvas_background.copy()
            grow = _spring(t) * (1 + 0.025 * t)
            self._place(canvas, picture, self.width * 0.5, self.height * 0.42, grow, grow, math.sin(t * 2.5) * 3, cache)
            self._place(canvas, caption, self.width * 0.5, self.height * 0.87, 1.0, 1.0, 0.0, cache)
            return canvas

        rate = self.config.audio_sample_rate
        filters = [f"[1:a]atrim=duration={scene.duration:.3f},aresample={rate},aformat=channel_layouts=stereo[audio]"]
        self._pipe(frame, scene.duration, self._silent_input(), filters, output_path)


__all__ = ["ShowcaseAssembler"]
