import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

CHANNEL_NAME = "KGX.Gaming"

DEFAULT_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

POLISH_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]


# ---------- Structured Output Schemas ----------

class ClipItem(BaseModel):
    clip_type: Literal["short", "long"]
    start_mmss: str = Field(description="Start time as MM:SS relative to the full video")
    end_mmss: str = Field(description="End time as MM:SS relative to the full video")
    use_hook: bool = Field(default=True, description="ALWAYS true — every long clip and Short must open with a 3-5s Cold Open Hook")
    hook_start_mmss: str = Field(description="MANDATORY Cold open start time (MM:SS) inside [start_mmss, end_mmss]")
    hook_end_mmss: str = Field(description="MANDATORY Cold open end time (MM:SS), 3 to 5 seconds after hook_start_mmss")
    viral_score: int = Field(ge=1, le=5, description="1 to 5 retention/viral rating")
    hook_text: str = Field(description="3-6 word Hinglish on-screen hook for Shorts; empty string for long clips")
    title: str = Field(description="Hinglish title for Shorts; clean English title for long clips")
    description: str = Field(description="Ready-to-paste YouTube description with hashtags")
    tags: list[str] = Field(description="10-15 relevant YouTube tags")
    reason: str = Field(description="Why this clip & hook work + note if copyrighted car radio music is audible")


class ClipPlan(BaseModel):
    clips: list[ClipItem]


class SingleHook(BaseModel):
    hook_start_mmss: str = Field(description="Exact MM:SS start time relative to full video")
    hook_end_mmss: str = Field(description="Exact MM:SS end time (3 to 5 seconds after hook_start_mmss)")
    hook_reason: str = Field(description="Brief note on why this 3-5s moment is the best dramatic hook")


class PolishedClip(BaseModel):
    clip_index: int = Field(description="1-based index matching the input clip")
    title: str = Field(description="High-CTR impossible/extreme title (Hinglish under 60 chars ending #gta6 for short; clean English for long)")
    hook_text: str = Field(description="3-6 word punchy Hinglish on-screen hook for short; empty string for long")
    description: str = Field(description="Engaging YouTube description with a comment question and priority hashtags")
    tags: list[str] = Field(description="10-15 targeted YouTube Studio tags")


class PolishPlan(BaseModel):
    clips: list[PolishedClip]


# ---------- Helpers & Auth ----------

def normalize_youtube_url(url: str) -> tuple[str, str]:
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    if match:
        vid = match.group(1)
        return f"https://www.youtube.com/watch?v={vid}", vid
    raise ValueError(f"Could not extract a valid YouTube video ID from: {url}")


def build_yt_auth_args(is_private: bool, browser: str, cookies_file: str) -> list[str]:
    if not is_private:
        return []
    if cookies_file:
        if not Path(cookies_file).exists():
            sys.exit(f"Error: Cookies file not found at {cookies_file}")
        return ["--cookies", cookies_file]
    return ["--cookies-from-browser", browser]


def run_ytdlp(cmd: list[str], is_private: bool, capture: bool = False) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=capture, text=True, check=True)
    except subprocess.CalledProcessError:
        if not is_private:
            raise
        print("  [Private yt-dlp retry] Retrying with player_client=default,-tv_downgraded...")
        retry_cmd = cmd[:-1] + ["--extractor-args", "youtube:player_client=default,-tv_downgraded", cmd[-1]]
        return subprocess.run(retry_cmd, capture_output=capture, text=True, check=True)


def get_video_info(url: str, auth_args: list[str], is_private: bool) -> tuple[str, int]:
    cmd = [
        "yt-dlp",
        "--remote-components", "ejs:github",
        *auth_args,
        "--dump-single-json",
        "--no-warnings",
        "--skip-download",
        url,
    ]
    res = run_ytdlp(cmd, is_private=is_private, capture=True)
    data = json.loads(res.stdout)
    return data.get("title", "video"), int(data.get("duration", 0))


def download_proxy_360p(youtube_url: str, out_path: Path, auth_args: list[str]) -> None:
    cmd = [
        "yt-dlp",
        "--remote-components", "ejs:github",
        *auth_args,
        "--force-overwrites",
        "-f", "bv*[height<=360][ext=mp4]+ba[ext=m4a]/b[height<=360][ext=mp4]/worst[ext=mp4]/worst",
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        youtube_url,
    ]
    run_ytdlp(cmd, is_private=True, capture=False)


def upload_proxy_to_gemini(client: genai.Client, proxy_path: Path):
    size_mb = proxy_path.stat().st_size / (1024 * 1024)
    print(f"Uploading {size_mb:.1f} MB 360p proxy privately to Gemini Files API...")
    uploaded = client.files.upload(file=str(proxy_path))
    while uploaded.state.name == "PROCESSING":
        print("  Waiting for Gemini to finish indexing video...")
        time.sleep(5)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name != "ACTIVE":
        raise RuntimeError(f"Gemini file processing failed with state: {uploaded.state.name}")
    print(f"  Proxy ready on Gemini Files API ({uploaded.name}).")
    return uploaded


def probe_media_info(video_path: Path) -> tuple[str, float, bool, int, int]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_type,r_frame_rate,width,height:format=duration",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    fps_str = "60"
    has_audio = False
    width, height = 0, 0
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and width == 0:
            rate = st.get("r_frame_rate", "60")
            if rate and rate != "0/0":
                fps_str = rate
            width = int(st.get("width", 0))
            height = int(st.get("height", 0))
        elif st.get("codec_type") == "audio":
            has_audio = True
    dur = float(data.get("format", {}).get("duration", 0.0))
    return fps_str, dur, has_audio, width, height


def sec_to_mmss(seconds: int) -> str:
    m, s = divmod(max(0, int(seconds)), 60)
    return f"{m:02d}:{s:02d}"


def mmss_to_sec(ts: str) -> int:
    ts = ts.strip()
    if not ts:
        return -1
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid timestamp: {ts}")


def safe_slug(text: str, max_len: int = 42) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return slug[:max_len] or "clip"


# ---------- Pillow-Rendered Animated CTA Bumpers & Transparent Overlays (No drawtext Needed) ----------

def load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


DEFAULT_CTA_THEME = {
    "bg_color": "#0B0D14",
    "accent_color": "#FF1744",
    "brand_text_color": "#FFFFFF",
    "subscribe_btn_color": "#E50914",
    "subscribe_text_color": "#FFFFFF",
    "subscribed_btn_color": "#FFFFFF",
    "subscribed_text_color": "#0B0D14",
    "subtext_color": "#D8DCE6",
    "subtext_label": "LIKE   |   SHARE   |   COMMENT",
    "short_card_opacity": 220,
    "short_overlay_position": "bottom",
    "short_overlay_margin_px": 260,
    "short_overlay_scale": 0.92,
    "short_overlay_start_sec": 0.40,
    "short_overlay_duration_sec": 3.0,
    "greenscreen_color": "0x00FF00",
    "greenscreen_similarity": 0.24,
    "greenscreen_blend": 0.10,
    "greenscreen_position": "bottom",
    "greenscreen_margin_px": 220,
    "greenscreen_scale": 0.95,
}


def hex_to_rgba(hex_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = str(hex_str).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), max(0, min(255, int(alpha))))


def load_cta_theme(assets_dir: Path) -> tuple[dict, float]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    theme_path = assets_dir / "cta_theme.json"
    if not theme_path.exists():
        theme_path.write_text(json.dumps(DEFAULT_CTA_THEME, indent=2) + "\n", encoding="utf-8")
        return dict(DEFAULT_CTA_THEME), theme_path.stat().st_mtime
    user_cfg = json.loads(theme_path.read_text(encoding="utf-8"))
    merged = {**DEFAULT_CTA_THEME, **user_cfg}
    return merged, theme_path.stat().st_mtime


def _draw_fullscreen_bumper_states(tmp_dir: Path, w: int, h: int, is_vertical: bool, theme: dict) -> list[Path]:
    paths: list[Path] = []
    cx = w // 2
    if not is_vertical:
        sx, sy = w / 2560.0, h / 1440.0
        f_brand = load_bold_font(int(116 * sy))
        f_btn = load_bold_font(int(82 * sy))
        f_sub = load_bold_font(int(50 * sy))
        bar_box = [int(980 * sx), int(445 * sy), int(1580 * sx), int(455 * sy)]
        brand_y = int(545 * sy)
        btn_box = [int(840 * sx), int(665 * sy), int(1720 * sx), int(835 * sy)]
        btn_r = int(42 * sy)
        sub_y = int(945 * sy)
    else:
        f_brand = load_bold_font(92)
        f_btn = load_bold_font(74)
        f_sub = load_bold_font(44)
        bar_box = [270, 680, 810, 690]
        brand_y = 770
        btn_box = [180, 875, 900, 1025]
        btn_r = 38
        sub_y = 1125

    bg_rgba = hex_to_rgba(theme["bg_color"], 255)
    accent_rgba = hex_to_rgba(theme["accent_color"], 255)
    brand_rgba = hex_to_rgba(theme["brand_text_color"], 255)
    sub_btn_rgba = hex_to_rgba(theme["subscribe_btn_color"], 255)
    sub_txt_rgba = hex_to_rgba(theme["subscribe_text_color"], 255)
    done_btn_rgba = hex_to_rgba(theme["subscribed_btn_color"], 255)
    done_txt_rgba = hex_to_rgba(theme["subscribed_text_color"], 255)
    subtext_rgba = hex_to_rgba(theme["subtext_color"], 255)

    for state in range(3):
        img = Image.new("RGBA", (w, h), bg_rgba)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(bar_box, radius=4, fill=accent_rgba)
        draw.text((cx, brand_y), CHANNEL_NAME, font=f_brand, fill=brand_rgba, anchor="mm")

        if state == 1:
            draw.rounded_rectangle(btn_box, radius=btn_r, fill=sub_btn_rgba)
            draw.text((cx, (btn_box[1] + btn_box[3]) // 2), "SUBSCRIBE", font=f_btn, fill=sub_txt_rgba, anchor="mm")
        elif state == 2:
            draw.rounded_rectangle(btn_box, radius=btn_r, fill=done_btn_rgba)
            draw.text((cx, (btn_box[1] + btn_box[3]) // 2), "SUBSCRIBED", font=f_btn, fill=done_txt_rgba, anchor="mm")
            draw.text((cx, sub_y), theme["subtext_label"], font=f_sub, fill=subtext_rgba, anchor="mm")

        out = tmp_dir / f"full_{state}.png"
        img.save(out, "PNG")
        paths.append(out)
    return paths


def _draw_short_overlay_states(tmp_dir: Path, theme: dict) -> list[Path]:
    """Draws 3 transparent lower-third RGBA glass card states (1080x360) for Shorts overlays."""
    w, h = 1080, 360
    cx = w // 2
    f_brand = load_bold_font(54)
    f_btn = load_bold_font(48)
    f_sub = load_bold_font(30)
    paths: list[Path] = []

    card_bg = hex_to_rgba(theme["bg_color"], int(theme["short_card_opacity"]))
    accent_rgba = hex_to_rgba(theme["accent_color"], 255)
    brand_rgba = hex_to_rgba(theme["brand_text_color"], 255)
    sub_btn_rgba = hex_to_rgba(theme["subscribe_btn_color"], 255)
    sub_txt_rgba = hex_to_rgba(theme["subscribe_text_color"], 255)
    done_btn_rgba = hex_to_rgba(theme["subscribed_btn_color"], 255)
    done_txt_rgba = hex_to_rgba(theme["subscribed_text_color"], 255)
    subtext_rgba = hex_to_rgba(theme["subtext_color"], 255)

    for state in range(3):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(
            [80, 16, 1000, 344],
            radius=44,
            fill=card_bg,
            outline=(255, 255, 255, 65),
            width=3,
        )
        draw.rounded_rectangle([410, 36, 670, 43], radius=3, fill=accent_rgba)
        draw.text((cx, 88), CHANNEL_NAME, font=f_brand, fill=brand_rgba, anchor="mm")

        btn_box = [230, 142, 850, 246]
        if state == 1:
            draw.rounded_rectangle(btn_box, radius=52, fill=sub_btn_rgba)
            draw.text((cx, 194), "SUBSCRIBE", font=f_btn, fill=sub_txt_rgba, anchor="mm")
        elif state == 2:
            draw.rounded_rectangle(btn_box, radius=52, fill=done_btn_rgba)
            draw.text((cx, 194), "SUBSCRIBED", font=f_btn, fill=done_txt_rgba, anchor="mm")
            draw.text((cx, 294), theme["subtext_label"], font=f_sub, fill=subtext_rgba, anchor="mm")

        out = tmp_dir / f"overlay_{state}.png"
        img.save(out, "PNG")
        paths.append(out)
    return paths

def _cta_audio_source(assets_dir: Path) -> tuple[list[str], str, str]:
    import math
    import struct
    import wave

    custom_sfx = next(
        (assets_dir / name for name in ("cta_sfx.wav", "cta_sfx.mp3", "cta_sfx.m4a") if (assets_dir / name).exists()),
        None,
    )
    if custom_sfx:
        return (
            ["-i", str(custom_sfx)],
            "[3:a]atrim=0:3.0,asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,volume=0.65,afade=t=in:st=0:d=0.05,afade=t=out:st=2.65:d=0.35[aout]",
            f"custom SFX ({custom_sfx.name})",
        )

    auto_sfx = assets_dir / "auto_cta_sfx.wav"
    if not auto_sfx.exists():
        sr = 48000
        total = sr * 3
        samples = bytearray()
        two_pi = 2.0 * math.pi
        for i in range(total):
            t = i / sr
            val = 0.0
            if 0.40 <= t < 0.65:
                dt = t - 0.40
                env = min(1.0, dt / 0.005) * math.exp(-32.0 * dt)
                val += 0.16 * math.sin(two_pi * 280.0 * dt) * env
            if t >= 1.35:
                dt = t - 1.35
                env = min(1.0, dt / 0.008) * math.exp(-7.5 * dt)
                val += 0.18 * (
                    math.sin(two_pi * 880.0 * dt)
                    + 0.45 * math.sin(two_pi * 1318.5 * dt)
                    + 0.20 * math.sin(two_pi * 1760.0 * dt)
                ) * env
            if t > 2.70:
                val *= max(0.0, (3.0 - t) / 0.30)
            s16 = max(-32767, min(32767, int(val * 32767)))
            samples.extend(struct.pack("<hh", s16, s16))
        with wave.open(str(auto_sfx), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples)

    return (
        ["-i", str(auto_sfx)],
        "[3:a]atrim=0:3.0,asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[aout]",
        "built-in pop + chime SFX",
    )

def ensure_cta_asset(clip_type: str, upscale_1440p: bool, assets_dir: Path, short_cta_mode: str = "overlay") -> tuple[Path, str, bool]:
    """
    Returns (asset_path, mode, is_greenscreen) where mode is 'bumper' or 'overlay'.
    Auto-rebuilds generated assets whenever assets/cta_theme.json is modified.
    """
    theme, theme_mtime = load_cta_theme(assets_dir)

    if clip_type == "short" and short_cta_mode == "overlay":
        for name in ("cta_short_overlay.mov", "cta_short_overlay.webm"):
            p = assets_dir / name
            if p.exists():
                return p, "overlay", False
        for name in ("cta_short_greenscreen.mp4", "cta_short_greenscreen.mov"):
            p = assets_dir / name
            if p.exists():
                return p, "overlay", True

        auto_ov = assets_dir / "auto_cta_kgx_overlay_short.mov"
        if auto_ov.exists() and auto_ov.stat().st_mtime >= theme_mtime:
            return auto_ov, "overlay", False

        audio_input, audio_filter, sfx_note = _cta_audio_source(assets_dir)
        print(f"Generating transparent 3s {CHANNEL_NAME} Shorts overlay ({sfx_note}) -> {auto_ov}...")
        with tempfile.TemporaryDirectory() as tmp:
            st_paths = _draw_short_overlay_states(Path(tmp), theme)
            fc = (
                "[0:v]fps=60,format=rgba[v0];"
                "[1:v]fps=60,format=rgba[v1];"
                "[2:v]fps=60,format=rgba[v2];"
                "[v0][v1][v2]concat=n=3:v=1:a=0,"
                "fade=t=in:st=0:d=0.20:alpha=1,fade=t=out:st=2.65:d=0.35:alpha=1[vout];"
                + audio_filter
            )
            cmd = [
                "ffmpeg", "-y", "-loglevel", "warning",
                "-loop", "1", "-t", "0.40", "-i", str(st_paths[0]),
                "-loop", "1", "-t", "0.95", "-i", str(st_paths[1]),
                "-loop", "1", "-t", "1.65", "-i", str(st_paths[2]),
                *audio_input,
                "-filter_complex", fc,
                "-map", "[vout]", "-map", "[aout]",
                "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                "-c:a", "aac", "-b:a", "256k",
                "-t", "3.0",
                str(auto_ov),
            ]
            subprocess.run(cmd, check=True)
        return auto_ov, "overlay", False

    # Long clips: support optional custom transparent/green-screen overlay drop-in before full-screen bumper
    if clip_type == "long":
        for name in ("cta_long_overlay.mov", "cta_long_overlay.webm"):
            p = assets_dir / name
            if p.exists():
                return p, "overlay", False
        for name in ("cta_long_greenscreen.mp4", "cta_long_greenscreen.mov"):
            p = assets_dir / name
            if p.exists():
                return p, "overlay", True

    custom_path = assets_dir / ("cta_long.mp4" if clip_type == "long" else "cta_short.mp4")
    if custom_path.exists():
        return custom_path, "bumper", False

    if clip_type == "long":
        w, h = (2560, 1440) if upscale_1440p else (1920, 1080)
        auto_path = assets_dir / f"auto_cta_kgx_anim_long_{h}p.mp4"
    else:
        w, h = 1080, 1920
        auto_path = assets_dir / "auto_cta_kgx_anim_short.mp4"

    if auto_path.exists() and auto_path.stat().st_mtime >= theme_mtime:
        return auto_path, "bumper", False

    audio_input, audio_filter, sfx_note = _cta_audio_source(assets_dir)
    print(f"Generating animated 3s {CHANNEL_NAME} bumper ({sfx_note}) -> {auto_path}...")
    with tempfile.TemporaryDirectory() as tmp:
        st_paths = _draw_fullscreen_bumper_states(Path(tmp), w, h, is_vertical=(clip_type == "short"), theme=theme)
        fc = (
            "[0:v]fps=60,format=yuv420p[v0];"
            "[1:v]fps=60,format=yuv420p[v1];"
            "[2:v]fps=60,format=yuv420p[v2];"
            "[v0][v1][v2]concat=n=3:v=1:a=0,"
            "fade=t=in:st=0:d=0.22,fade=t=out:st=2.70:d=0.30[vout];"
            + audio_filter
        )
        cmd = [
            "ffmpeg", "-y", "-loglevel", "warning",
            "-loop", "1", "-t", "0.40", "-i", str(st_paths[0]),
            "-loop", "1", "-t", "0.95", "-i", str(st_paths[1]),
            "-loop", "1", "-t", "1.65", "-i", str(st_paths[2]),
            *audio_input,
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-b:a", "256k",
            "-t", "3.0",
            str(auto_path),
        ]
        subprocess.run(cmd, check=True)
    return auto_path, "bumper", False

def call_with_fallback(client: genai.Client, models: list[str], contents, config: types.GenerateContentConfig):
    last_err = None
    for model in models:
        for attempt in range(2):
            try:
                print(f"  -> Calling {model}...")
                return client.models.generate_content(model=model, contents=contents, config=config), model
            except Exception as err:
                last_err = err
                msg = str(err)
                is_quota = any(k in msg for k in ("429", "RESOURCE_EXHAUSTED"))
                is_busy = any(k in msg for k in ("503", "UNAVAILABLE"))
                is_not_found = any(k in msg for k in ("404", "NOT_FOUND", "not found", "INVALID_ARGUMENT"))
                if is_not_found:
                    print(f"  [{model} unavailable on this key/config, trying next model]")
                    break
                if is_quota or is_busy:
                    reason = "429 quota/TPM limit" if is_quota else "503 server busy"
                    if attempt == 0:
                        wait = 20 if is_quota else 12
                        print(f"  [{model} hit {reason}, retrying in {wait}s...]")
                        time.sleep(wait)
                    else:
                        print(f"  [{model} still hitting {reason}, falling back to next model]")
                        break
                else:
                    raise
    raise RuntimeError(f"All models failed. Last error: {last_err}")


# ---------- Mandatory Cold Open Hook Validation & Retry ----------

def validate_hook_bounds(clip: ClipItem) -> bool:
    s = mmss_to_sec(clip.start_mmss)
    e = mmss_to_sec(clip.end_mmss)
    dur = e - s
    if dur < 10 or not (clip.hook_start_mmss and clip.hook_end_mmss):
        return False

    hs = mmss_to_sec(clip.hook_start_mmss)
    he = mmss_to_sec(clip.hook_end_mmss)
    if hs < 0 or he < 0:
        return False

    if s > 0 and he <= dur + 10:
        hs += s
        he += s

    min_lead = 15 if (clip.clip_type == "long" and dur >= 45) else min(6, max(3, dur // 5))
    if hs < s + min_lead or hs >= e - 2:
        return False

    he = min(he, e)
    if he - hs < 3:
        he = min(e, hs + 4)
    if he - hs > 5:
        he = hs + 5
    if he - hs < 2:
        return False

    clip.use_hook = True
    clip.hook_start_mmss = sec_to_mmss(hs)
    clip.hook_end_mmss = sec_to_mmss(he)
    return True


def assign_fallback_hook(clip: ClipItem) -> None:
    s = mmss_to_sec(clip.start_mmss)
    e = mmss_to_sec(clip.end_mmss)
    dur = max(10, e - s)
    min_lead = 15 if (clip.clip_type == "long" and dur >= 45) else min(6, max(3, dur // 5))
    hs = max(s + min_lead, s + int(dur * 0.65))
    hs = min(hs, max(s + min_lead, e - 4))
    he = min(e, hs + 4)
    clip.use_hook = True
    clip.hook_start_mmss = sec_to_mmss(hs)
    clip.hook_end_mmss = sec_to_mmss(he)


def retry_hook_for_clip(
    client: genai.Client,
    models: list[str],
    clip: ClipItem,
    media_uri: str | None,
    media_mime: str | None,
) -> bool:
    if not media_uri:
        return False

    s = mmss_to_sec(clip.start_mmss)
    e = mmss_to_sec(clip.end_mmss)
    dur = e - s
    min_lead = 15 if (clip.clip_type == "long" and dur >= 45) else min(6, max(3, dur // 5))
    earliest = sec_to_mmss(s + min_lead)
    latest = sec_to_mmss(max(s + min_lead + 3, e - 1))

    prompt = f"""
You are selecting a MANDATORY 3 to 5 second Cold Open Hook for a {CHANNEL_NAME} GTA 6 clip.
Clip range: {clip.start_mmss} to {clip.end_mmss}
Clip title: {clip.title}

Watch this clip segment and pick the SINGLE most dramatic, chaotic, or intense 3 to 5 second moment.
STRICT RULES:
1. hook_start_mmss MUST be between {earliest} and {latest} (relative to the FULL video timeline).
2. hook_end_mmss MUST be 3 to 5 seconds after hook_start_mmss and <= {clip.end_mmss}.
3. Choose a complete micro-beat (finish the key visual action or line cleanly).
"""
    file_data = (
        types.FileData(file_uri=media_uri, mime_type=media_mime)
        if media_mime
        else types.FileData(file_uri=media_uri)
    )
    contents = types.Content(
        parts=[
            types.Part(
                file_data=file_data,
                video_metadata=types.VideoMetadata(
                    start_offset=f"{s}s",
                    end_offset=f"{e}s",
                    fps=0.5,
                ),
            ),
            types.Part(text=prompt),
        ]
    )
    cfg_kwargs = {
        "response_mime_type": "application/json",
        "response_schema": SingleHook,
        "temperature": 0.2,
    }
    if hasattr(types, "MediaResolution"):
        cfg_kwargs["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_LOW

    for retry_num in range(1, 3):
        try:
            print(f"  [Hook Retry {retry_num}/2] Re-finding mandatory Cold Open Hook for {clip.start_mmss}–{clip.end_mmss}...")
            resp, used_model = call_with_fallback(client, models, contents, types.GenerateContentConfig(**cfg_kwargs))
            res = SingleHook.model_validate_json(resp.text)
            clip.hook_start_mmss = res.hook_start_mmss
            clip.hook_end_mmss = res.hook_end_mmss
            if validate_hook_bounds(clip):
                print(f"    -> Retry succeeded with {used_model}: {clip.hook_start_mmss}–{clip.hook_end_mmss}")
                return True
        except Exception as err:
            print(f"    -> Hook retry {retry_num} error: {err}")
    return False


def ensure_mandatory_hooks(
    clips: list[ClipItem],
    client: genai.Client | None = None,
    models: list[str] | None = None,
    media_uri: str | None = None,
    media_mime: str | None = None,
) -> list[ClipItem]:
    for idx, c in enumerate(clips, 1):
        c.use_hook = True
        if validate_hook_bounds(c):
            continue
        recovered = False
        if client and models and media_uri:
            recovered = retry_hook_for_clip(client, models, c, media_uri, media_mime)
        if not recovered:
            assign_fallback_hook(c)
            print(f"  [Hook Fallback] Clip #{idx} ({c.start_mmss}–{c.end_mmss}) assigned guaranteed climax hook: {c.hook_start_mmss}–{c.hook_end_mmss}")
    return clips


def normalize_clip_timestamps(clip: ClipItem, start_sec: int, end_sec: int) -> ClipItem:
    s = mmss_to_sec(clip.start_mmss)
    e = mmss_to_sec(clip.end_mmss)
    win_len = end_sec - start_sec
    shifted = False
    if start_sec > 0 and e <= win_len + 15:
        s += start_sec
        e += start_sec
        shifted = True
    s = max(start_sec, min(s, end_sec))
    e = max(s + 10, min(e, end_sec))
    clip.start_mmss = sec_to_mmss(s)
    clip.end_mmss = sec_to_mmss(e)

    if clip.hook_start_mmss and clip.hook_end_mmss:
        hs = mmss_to_sec(clip.hook_start_mmss)
        he = mmss_to_sec(clip.hook_end_mmss)
        if shifted and he <= win_len + 15:
            hs += start_sec
            he += start_sec
        clip.hook_start_mmss = sec_to_mmss(max(s, min(hs, e)))
        clip.hook_end_mmss = sec_to_mmss(max(s, min(he, e)))

    clip.use_hook = True
    return clip


# ---------- Analysis & Text-Only Polish Pass ----------

def analyze_window(
    client: genai.Client,
    models: list[str],
    media_uri: str,
    media_mime: str | None,
    profile_text: str,
    start_sec: int,
    end_sec: int,
    fps: float,
    num_shorts: int,
    num_longs: int,
    low_res: bool,
) -> list[ClipItem]:
    prompt = f"""
You are a gaming YouTube strategist for the channel {CHANNEL_NAME}.
Follow this game profile strictly:
{profile_text}

Analyze the gameplay from {sec_to_mmss(start_sec)} to {sec_to_mmss(end_sec)} of this video.

REQUIRED OUTPUT:
1. Up to {num_longs} standalone medium clips with clip_type="long" lasting 5 to 10 minutes (300 to 600 seconds) each, covering complete missions, chases, shootouts, prologues, or exploration arcs from natural start to natural payoff.
   - High-CTR impossible/extreme English title (NEVER "Walkthrough Part 1/2/3"), clean English description, and tags. hook_text MUST be "".
   - MANDATORY: use_hook=true with a dramatic 3 to 5 second Cold Open Hook starting at least 15 seconds AFTER start_mmss.
2. Up to {num_shorts} high-retention vertical clips with clip_type="short" lasting 25 to 90 seconds (going over 1 minute is encouraged if the gameplay/story warrants it).
   - High-stakes natural Hinglish title (under 60 chars, ends with #gta6), Hinglish hook_text (3-6 words), Hinglish description with a comment question, and tags.
   - MANDATORY: use_hook=true with a dramatic 3 to 5 second Cold Open Hook starting at least 6 seconds AFTER start_mmss.

CRITICAL TIMESTAMP RULE:
Return start_mmss, end_mmss, hook_start_mmss, and hook_end_mmss as exact MM:SS timestamps relative to the FULL video timeline (between {sec_to_mmss(start_sec)} and {sec_to_mmss(end_sec)}).
"""

    file_data = (
        types.FileData(file_uri=media_uri, mime_type=media_mime)
        if media_mime
        else types.FileData(file_uri=media_uri)
    )
    video_meta = types.VideoMetadata(
        start_offset=f"{start_sec}s",
        end_offset=f"{end_sec}s",
        fps=fps,
    )
    contents = types.Content(
        parts=[
            types.Part(file_data=file_data, video_metadata=video_meta),
            types.Part(text=prompt),
        ]
    )

    cfg_kwargs = {
        "response_mime_type": "application/json",
        "response_schema": ClipPlan,
        "temperature": 0.3,
    }
    if low_res:
        cfg_kwargs["media_resolution"] = (
            types.MediaResolution.MEDIA_RESOLUTION_LOW
            if hasattr(types, "MediaResolution")
            else "MEDIA_RESOLUTION_LOW"
        )

    response, used_model = call_with_fallback(client, models, contents, types.GenerateContentConfig(**cfg_kwargs))
    print(f"  Success with {used_model}")
    plan = ClipPlan.model_validate_json(response.text)
    return [normalize_clip_timestamps(c, start_sec, end_sec) for c in plan.clips]


def deduplicate_and_rank(
    client: genai.Client,
    models: list[str],
    candidates: list[ClipItem],
    profile_text: str,
    target_longs: int,
    target_shorts: int,
) -> list[ClipItem]:
    if len(candidates) <= target_longs + target_shorts:
        return candidates

    raw_json = json.dumps([c.model_dump() for c in candidates], indent=2, ensure_ascii=False)
    prompt = f"""
You are the head editor for {CHANNEL_NAME}. Below are candidate clips extracted from overlapping windows of a single gameplay video.
Some candidates overlap in time or cover the same scene twice.

Game profile rules:
{profile_text}

Task:
1. Remove duplicate/overlapping clips (keep the version with the best start/end timing, complete story arc, and strongest 3-5s Cold Open Hook).
2. Select the best {target_longs} standalone 5-10 minute clips (clip_type="long") and the best {target_shorts} Shorts (clip_type="short", 25-90s).
3. ALWAYS keep use_hook=true and preserve valid start_mmss, end_mmss, hook_start_mmss, and hook_end_mmss inside each clip's range.
4. Order them chronologically by start_mmss.

Candidates JSON:
{raw_json}
"""
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ClipPlan,
        temperature=0.2,
    )
    print("\nRunning Master Editor pass to remove overlap duplicates & pick top clips...")
    response, used_model = call_with_fallback(client, models, prompt, cfg)
    print(f"  Master Editor succeeded with {used_model}")
    return ClipPlan.model_validate_json(response.text).clips


def polish_clip_plan(
    client: genai.Client,
    clips: list[ClipItem],
    profile_text: str,
    forced_model: str = "",
) -> list[ClipItem]:
    if not clips:
        return clips

    polish_models = [forced_model] + [m for m in POLISH_MODELS if m != forced_model] if forced_model else POLISH_MODELS
    payload = [
        {
            "clip_index": idx,
            "clip_type": c.clip_type,
            "range": f"{c.start_mmss}-{c.end_mmss}",
            "cold_open_hook": f"{c.hook_start_mmss}-{c.hook_end_mmss}",
            "current_title": c.title,
            "current_hook_text": c.hook_text,
            "current_description": c.description,
            "scene_reason": c.reason,
        }
        for idx, c in enumerate(clips, 1)
    ]

    prompt = f"""
You are a viral YouTube Packaging Strategist for {CHANNEL_NAME}.
Rewrite ONLY the titles, hook_text, descriptions, and tags for the clips below while strictly following this profile:
{profile_text}

STRICT REWRITE RULES:
1. Channel brand is {CHANNEL_NAME} (NEVER mention old channel names like Atrangi Khiladi).
2. NEVER keep boring titles like "GTA 6 Gameplay Walkthrough Part 1/2/3" or plain summaries.
3. Frame every title as a high-stakes, shocking, or "impossible / extreme" scenario that is 100% grounded in `scene_reason` and `current_description` (do NOT invent fake events).
4. For `short` clips:
   - Punchy natural Hinglish title under 60 characters ending with `#gta6`.
   - 3-6 word curiosity-driven Hinglish `hook_text`.
   - Hinglish description ending with a short comment-bait question + 5-7 priority hashtags starting with `#gta6 #gtavi #gta6hindi #gta6shorts #indiangaming` and ending with `#kgxgaming` (NO `#shortsfeed` or `#shortsviral`).
5. For `long` clips:
   - Clean, high-CTR English title (mention `| PS5` when natural). `hook_text` MUST be `""`.
   - Clean English description + 4-5 hashtags (`#GTA6 #GTAVI #GTA6Gameplay #PS5 #KGXGaming`).

Input Clips JSON:
{json.dumps(payload, indent=2, ensure_ascii=False)}
"""
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=PolishPlan,
        temperature=0.5,
    )
    print(f"\n[Free-Tier Polish Pass] Upgrading titles, hooks & {CHANNEL_NAME} branding (~2K tokens)...")
    response, used_model = call_with_fallback(client, polish_models, prompt, cfg)
    print(f"  Polish pass succeeded with {used_model}")
    polished = PolishPlan.model_validate_json(response.text)

    for p in polished.clips:
        idx = p.clip_index - 1
        if 0 <= idx < len(clips):
            orig = clips[idx]
            orig.title = p.title.strip()
            orig.hook_text = "" if orig.clip_type == "long" else p.hook_text.strip()
            orig.description = p.description.strip()
            orig.tags = p.tags
            orig.use_hook = True

    return clips


# ---------- Near-Lossless Fetch + Single-Master Render (Mandatory Hook + Bumper / Overlay CTA) ----------

def download_section_master(
    youtube_url: str,
    start_mmss: str,
    end_mmss: str,
    out_path: Path,
    auth_args: list[str],
    is_private: bool,
) -> None:
    section = f"*{start_mmss}-{end_mmss}"
    cmd = [
        "yt-dlp",
        "--remote-components", "ejs:github",
        *auth_args,
        "--force-overwrites",
        "-f", "bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]",
        "--download-sections", section,
        "--force-keyframes-at-cuts",
        "--downloader-args", "ffmpeg_o:-c:v libx264 -crf 12 -preset ultrafast -pix_fmt yuv420p -c:a aac -b:a 256k",
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        youtube_url,
    ]
    run_ytdlp(cmd, is_private=is_private, capture=False)


def build_video_format_chain(in_lbl: str, out_lbl: str, clip_type: str, layout: str, upscale_1440p: bool, fps_str: str) -> tuple[str, int, int]:
    if clip_type == "long":
        w, h = (2560, 1440) if upscale_1440p else (1920, 1080)
        chain = (
            f"[{in_lbl}]setpts=PTS-STARTPTS,"
            f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,"
            f"setsar=1,fps={fps_str},format=yuv420p[{out_lbl}]"
        )
        return chain, w, h

    w, h = 1080, 1920
    if layout == "crop":
        chain = (
            f"[{in_lbl}]setpts=PTS-STARTPTS,"
            f"crop=ih*9/16:ih:(iw-ow)/2:0,"
            f"scale={w}:{h}:flags=lanczos,unsharp=5:5:0.4:5:5:0.0,"
            f"setsar=1,fps={fps_str},format=yuv420p[{out_lbl}]"
        )
    elif layout == "stack":
        bg, fg = f"{out_lbl}_bg", f"{out_lbl}_fg"
        bg2, fg2 = f"{out_lbl}_bg2", f"{out_lbl}_fg2"
        chain = (
            f"[{in_lbl}]setpts=PTS-STARTPTS,split=2[{bg}][{fg}];"
            f"[{bg}]scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=20:10[{bg2}];"
            f"[{fg}]scale={w}:-2:flags=lanczos,unsharp=5:5:0.4:5:5:0.0[{fg2}];"
            f"[{bg2}][{fg2}]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={fps_str},format=yuv420p[{out_lbl}]"
        )
    else:
        bg, fg = f"{out_lbl}_bg", f"{out_lbl}_fg"
        bg2, fg2 = f"{out_lbl}_bg2", f"{out_lbl}_fg2"
        chain = (
            f"[{in_lbl}]setpts=PTS-STARTPTS,split=2[{bg}][{fg}];"
            f"[{bg}]scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=20:10[{bg2}];"
            f"[{fg}]crop=iw/1.25:ih:(iw-ow)/2:0,scale={w}:-2:flags=lanczos,unsharp=5:5:0.4:5:5:0.0[{fg2}];"
            f"[{bg2}][{fg2}]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={fps_str},format=yuv420p[{out_lbl}]"
        )
    return chain, w, h


def render_master_clip(
    raw_mp4: Path,
    out_mp4: Path,
    clip: ClipItem,
    layout: str,
    upscale_1440p: bool,
    enable_cta: bool,
    assets_dir: Path,
    short_cta_mode: str = "overlay",
) -> None:
    fps_str, actual_dur, _, _, _ = probe_media_info(raw_mp4)
    clip_start = mmss_to_sec(clip.start_mmss)

    if not validate_hook_bounds(clip):
        assign_fallback_hook(clip)

    hs_rel = float(mmss_to_sec(clip.hook_start_mmss) - clip_start)
    he_rel = float(mmss_to_sec(clip.hook_end_mmss) - clip_start)
    if hs_rel < 2.0 or hs_rel >= actual_dur - 2.0:
        hs_rel = max(2.0, min(actual_dur * 0.65, max(2.0, actual_dur - 4.0)))
        he_rel = min(actual_dur, hs_rel + 4.0)

    h_offset = max(0.0, min(hs_rel, max(0.0, actual_dur - 2.5)))
    h_dur = max(2.0, min(5.0, he_rel - h_offset, actual_dur - h_offset))

    crf = "17" if clip.clip_type == "long" else "16"

    if clip.clip_type == "long":
        fade_out, black_hold, fade_in = 0.30, 0.15, 0.30
    else:
        fade_out, black_hold, fade_in = 0.20, 0.10, 0.20

    fade_out_st = max(0.1, h_dur - fade_out)

    if enable_cta:
        cta_path, cta_mode, is_greenscreen = ensure_cta_asset(
            clip.clip_type, upscale_1440p, assets_dir, short_cta_mode=short_cta_mode
        )
        theme, _ = load_cta_theme(assets_dir)
        _, cta_raw_dur, cta_has_audio, ov_w, ov_h = probe_media_info(cta_path)
        target_cta_dur = float(theme.get("short_overlay_duration_sec", 3.0)) if cta_mode == "overlay" else 3.0
        cta_dur = min(target_cta_dur, cta_raw_dur if cta_raw_dur > 0.5 else target_cta_dur)
        cta_fade_out_st = max(0.25, cta_dur - 0.25)

        hv_chain, w, h = build_video_format_chain("0:v", "hv_base", clip.clip_type, layout, upscale_1440p, fps_str)
        mv_chain, _, _ = build_video_format_chain("2:v", "mv_base", clip.clip_type, layout, upscale_1440p, fps_str)

        if cta_mode == "overlay":
            ov_start = float(theme.get("short_overlay_start_sec", 0.40))
            ov_end = ov_start + cta_dur
            ov_delay_ms = int(ov_start * 1000)

            if is_greenscreen:
                scale_frac = float(theme.get("greenscreen_scale", 0.95))
                pos = str(theme.get("greenscreen_position", "bottom")).lower()
                margin_px = int(theme.get("greenscreen_margin_px", 220))
                gs_color = str(theme.get("greenscreen_color", "0x00FF00"))
                gs_sim = float(theme.get("greenscreen_similarity", 0.24))
                gs_blend = float(theme.get("greenscreen_blend", 0.10))
                key_chain = f"chromakey=color={gs_color}:similarity={gs_sim:.2f}:blend={gs_blend:.2f},format=rgba,despill=type=green,"
            else:
                scale_frac = float(theme.get("short_overlay_scale", 0.92))
                pos = str(theme.get("short_overlay_position", "bottom")).lower()
                margin_px = int(theme.get("short_overlay_margin_px", 260))
                key_chain = "format=rgba,"

            box_w = max(160, int(w * scale_frac) // 2 * 2)
            box_h = max(160, int(h * scale_frac) // 2 * 2)
            if ov_w > 0 and ov_h > 0:
                est_h = int(ov_h * min(box_w / ov_w, box_h / ov_h))
            else:
                est_h = box_h
            safe_margin = max(0, min(margin_px, max(0, h - est_h)))

            if pos == "center":
                ov_y = "(H-h)/2"
            elif pos == "top":
                ov_y = str(safe_margin)
            else:
                ov_y = f"H-h-{safe_margin}"

            ov_v_chain = (
                f"[1:v]trim=duration={cta_dur:.3f},setpts=PTS-STARTPTS,"
                f"scale={box_w}:{box_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
                f"{key_chain}fps={fps_str},setpts=PTS+{ov_start:.3f}/TB[ov]"
            )
            ma_base = (
                f"[2:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"afade=t=in:st=0:d={fade_in:.3f}[ma_base]"
            )
            if cta_has_audio:
                ca_mix = ";".join([
                    f"[1:a]atrim=duration={cta_dur:.3f},asetpts=PTS-STARTPTS,aresample=48000,"
                    f"aformat=sample_fmts=fltp:channel_layouts=stereo,volume=0.85,"
                    f"afade=t=in:st=0:d=0.05,afade=t=out:st={cta_fade_out_st:.3f}:d=0.25,"
                    f"adelay={ov_delay_ms}|{ov_delay_ms}[ca_del]",
                    "[ma_base][ca_del]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[ma]",
                ])
            else:
                ca_mix = "[ma_base]anull[ma]"

            fc = ";".join([
                hv_chain,
                f"[hv_base]fade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[hv]",
                f"[0:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"afade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[ha]",
                f"color=c=black:s={w}x{h}:r={fps_str}:d={black_hold:.3f},format=yuv420p,setsar=1,setpts=PTS-STARTPTS[bv]",
                f"anullsrc=r=48000:cl=stereo,atrim=duration={black_hold:.3f},asetpts=PTS-STARTPTS[ba]",
                mv_chain,
                f"[mv_base]fade=t=in:st=0:d={fade_in:.3f}[mv_faded]",
                ov_v_chain,
                f"[mv_faded][ov]overlay=x=(W-w)/2:y={ov_y}:eof_action=pass:enable='between(t,{ov_start:.3f},{ov_end:.3f})',"
                f"format=yuv420p,setsar=1[mv]",
                ma_base,
                ca_mix,
                "[hv][ha][bv][ba][mv][ma]concat=n=3:v=1:a=1[vout][aout]",
            ])

            ov_label = "green-screen overlay" if is_greenscreen else "transparent overlay"
            print(f"  Stitching: Cold Open ({clip.hook_start_mmss}–{clip.hook_end_mmss}) -> Dip-to-Black -> Main Clip + {cta_dur:.1f}s {ov_label} ({cta_path.name})...")
        else:
            # Full-screen 3s bumper between Cold Open Hook and Main Video
            cv_chain = (
                f"[1:v]trim=duration={cta_dur:.3f},setpts=PTS-STARTPTS,"
                f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,"
                f"setsar=1,fps={fps_str},format=yuv420p,"
                f"fade=t=in:st=0:d=0.20,fade=t=out:st={cta_fade_out_st:.3f}:d=0.25[cv]"
            )
            if cta_has_audio:
                ca_chain = (
                    f"[1:a]atrim=duration={cta_dur:.3f},asetpts=PTS-STARTPTS,"
                    f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"afade=t=in:st=0:d=0.20,afade=t=out:st={cta_fade_out_st:.3f}:d=0.25[ca]"
                )
            else:
                ca_chain = f"anullsrc=r=48000:cl=stereo,atrim=duration={cta_dur:.3f},asetpts=PTS-STARTPTS[ca]"

            fc = ";".join([
                hv_chain,
                f"[hv_base]fade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[hv]",
                f"[0:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"afade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[ha]",
                f"color=c=black:s={w}x{h}:r={fps_str}:d={black_hold:.3f},format=yuv420p,setsar=1,setpts=PTS-STARTPTS[bv]",
                f"anullsrc=r=48000:cl=stereo,atrim=duration={black_hold:.3f},asetpts=PTS-STARTPTS[ba]",
                cv_chain,
                ca_chain,
                mv_chain,
                f"[mv_base]fade=t=in:st=0:d={fade_in:.3f}[mv]",
                f"[2:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"afade=t=in:st=0:d={fade_in:.3f}[ma]",
                "[hv][ha][bv][ba][cv][ca][mv][ma]concat=n=4:v=1:a=1[vout][aout]",
            ])
            print(f"  Stitching: Cold Open ({clip.hook_start_mmss}–{clip.hook_end_mmss}) -> Dip-to-Black -> 3s {CHANNEL_NAME} Bumper ({cta_path.name}) -> Main Video...")

        cmd = [
            "ffmpeg", "-y", "-loglevel", "warning", "-stats",
            "-ss", f"{h_offset:.3f}", "-t", f"{h_dur:.3f}", "-i", str(raw_mp4),
            "-i", str(cta_path),
            "-i", str(raw_mp4),
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", crf,
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-b:a", "256k",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
        return

    # Path when --no-cta is explicitly passed (still keeps mandatory Cold Open Hook)
    hv_chain, w, h = build_video_format_chain("0:v", "hv_base", clip.clip_type, layout, upscale_1440p, fps_str)
    mv_chain, _, _ = build_video_format_chain("1:v", "mv_base", clip.clip_type, layout, upscale_1440p, fps_str)
    fc = ";".join([
        hv_chain,
        f"[hv_base]fade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[hv]",
        f"[0:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"afade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[ha]",
        f"color=c=black:s={w}x{h}:r={fps_str}:d={black_hold:.3f},format=yuv420p,setsar=1,setpts=PTS-STARTPTS[bv]",
        f"anullsrc=r=48000:cl=stereo,atrim=duration={black_hold:.3f},asetpts=PTS-STARTPTS[ba]",
        mv_chain,
        f"[mv_base]fade=t=in:st=0:d={fade_in:.3f}[mv]",
        f"[1:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"afade=t=in:st=0:d={fade_in:.3f}[ma]",
        "[hv][ha][bv][ba][mv][ma]concat=n=3:v=1:a=1[vout][aout]",
    ])
    print(f"  Stitching: Cold Open ({clip.hook_start_mmss}–{clip.hook_end_mmss}) -> Dip-to-Black -> Main Video...")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning", "-stats",
        "-ss", f"{h_offset:.3f}", "-t", f"{h_dur:.3f}", "-i", str(raw_mp4),
        "-i", str(raw_mp4),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", crf,
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "256k",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def save_markdown_sheet(clips: list[ClipItem], video_title: str, youtube_url: str, out_file: Path) -> None:
    fence = "`" * 3
    lines = [
        f"# Clip Plan ({CHANNEL_NAME}) — {video_title}",
        f"Source: {youtube_url}\n",
    ]
    for idx, c in enumerate(clips, 1):
        dur_sec = mmss_to_sec(c.end_mmss) - mmss_to_sec(c.start_mmss)
        cta_desc = f"3s {CHANNEL_NAME} gameplay overlay" if c.clip_type == "short" else f"3s {CHANNEL_NAME} full-screen bumper"
        lines.extend([
            f"## {idx}. [{c.clip_type.upper()}] {c.start_mmss}–{c.end_mmss} ({sec_to_mmss(dur_sec)}) | Score: {c.viral_score}/5",
            f"- **Cold Open Hook (Mandatory):** `{c.hook_start_mmss}–{c.hook_end_mmss}` -> {cta_desc}",
            f"- **Title:** `{c.title}`",
            f"- **On-Screen Hook:** `{c.hook_text}`" if c.hook_text else "- **On-Screen Hook:** *(N/A — long clip)*",
            f"- **Why / Audio Check:** {c.reason}",
            f"- **Tags:** `{', '.join(c.tags)}`",
            f"\n**Description:**\n{fence}text\n{c.description}\n{fence}\n",
        ])
    out_file.write_text("\n".join(lines), encoding="utf-8")


def read_title_from_metadata(meta_file: Path, fallback: str) -> str:
    if meta_file.exists():
        first_line = meta_file.read_text(encoding="utf-8").splitlines()[0]
        if "— " in first_line:
            return first_line.split("— ", 1)[1].strip()
    return fallback


def print_clip_table(clips: list[ClipItem]) -> None:
    print("\n" + "=" * 114)
    print(f"{'#':<3} {'TYPE':<6} {'RANGE':<13} {'DUR':<6} {'COLD OPEN':<13} {'SCORE':<6} {'TITLE'}")
    print("-" * 114)
    for idx, c in enumerate(clips, 1):
        dur = sec_to_mmss(mmss_to_sec(c.end_mmss) - mmss_to_sec(c.start_mmss))
        hook_str = f"{c.hook_start_mmss}-{c.hook_end_mmss}"
        print(f"{idx:<3} {c.clip_type.upper():<6} {c.start_mmss}-{c.end_mmss:<7} {dur:<6} {hook_str:<13} {c.viral_score}/5   {c.title}")
    print("=" * 114)


def select_indices_interactive(clips: list[ClipItem]) -> list[int]:
    print("\nChoose what to render:")
    print(f"  all      -> render every clip above (Hook + 3s {CHANNEL_NAME} CTA + Main Video)")
    print("  long     -> render only 5-10 min clips (1440p 16:9 + 3s full-screen bumper)")
    print("  shorts   -> render only Shorts (1080x1920 9:16 + 3s transparent/green-screen overlay)")
    print("  1,3,5    -> render specific clip numbers")
    print("  q        -> quit for now (edit plan.json first if desired, then run --render-only)")
    choice = input("\nYour choice: ").strip().lower()

    if choice in ("q", "quit", ""):
        return []
    if choice == "all":
        return list(range(len(clips)))
    if choice == "long":
        return [i for i, c in enumerate(clips) if c.clip_type == "long"]
    if choice == "shorts":
        return [i for i, c in enumerate(clips) if c.clip_type == "short"]

    picked = []
    for part in choice.split(","):
        part = part.strip()
        if part.isdigit():
            idx = int(part) - 1
            if 0 <= idx < len(clips):
                picked.append(idx)
    return picked


# ---------- CLI Entrypoint ----------

def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description=f"{CHANNEL_NAME} Public & Private YouTube gaming clipper")
    parser.add_argument("url", help="YouTube video URL (public or private)")
    parser.add_argument("--private", action="store_true",
                        help="Enable private video mode (Chrome cookies + temp 360p Gemini Files API proxy)")
    parser.add_argument("--browser", default=os.getenv("YT_BROWSER", "chrome"),
                        help="Browser/profile for --private (e.g., 'chrome:Profile 3')")
    parser.add_argument("--cookies", default=os.getenv("YT_COOKIES", ""),
                        help="Optional Netscape cookies.txt path for --private (overrides --browser)")
    parser.add_argument("--test-auth", action="store_true",
                        help="Verify access to the URL and print title/duration without analyzing or downloading")
    parser.add_argument("--game", default="gta6", help="Profile name in profiles/ (default: gta6)")
    parser.add_argument("--model", default="", help="Force a specific Gemini model first (optional)")
    parser.add_argument("--mode", choices=["auto", "full", "overlap"], default="auto",
                        help="auto=full for <=20m videos & overlapping 18m windows for >20m videos")
    parser.add_argument("--chunk-mins", type=int, default=18, help="Window length in minutes for overlap mode (default: 18)")
    parser.add_argument("--overlap-mins", type=int, default=4, help="Overlap length so boundary stories are never missed (default: 4)")
    parser.add_argument("--layout", choices=["smart-stack", "stack", "crop"], default="smart-stack",
                        help="9:16 Shorts layout (default: smart-stack)")
    parser.add_argument("--short-cta-mode", choices=["overlay", "bumper"], default="overlay",
                        help="Shorts Subscribe CTA mode: overlay (transparent/green-screen over gameplay) or bumper (full-screen)")
    parser.add_argument("--no-upscale", action="store_true", help="Keep long clips at 1080p instead of 1440p Lanczos upscale")
    parser.add_argument("--no-cta", action="store_true", help="Skip the 3s Subscribe/Like/Share CTA")
    parser.add_argument("--no-polish", action="store_true", help="Skip the Gemini 4 Hydrogen text-only title/hook polish pass")
    parser.add_argument("--polish-only", action="store_true",
                        help="Re-polish existing plan.json titles & KGX.Gaming branding (0 video download)")
    parser.add_argument("--render-only", action="store_true", help="Skip AI analysis and load saved plan.json")
    args = parser.parse_args()

    models = [args.model] + [m for m in DEFAULT_MODELS if m != args.model] if args.model else DEFAULT_MODELS
    auth_args = build_yt_auth_args(args.private, args.browser, args.cookies)

    canonical_url, vid = normalize_youtube_url(args.url)
    out_dir = Path("output") / vid
    shorts_dir = out_dir / "shorts"
    long_dir = out_dir / "long"
    assets_dir = Path("assets")
    shorts_dir.mkdir(parents=True, exist_ok=True)
    long_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "plan.json"
    meta_path = out_dir / "metadata.md"

    if args.test_auth:
        mode_label = f"PRIVATE ({args.cookies or args.browser})" if args.private else "PUBLIC"
        print(f"Testing {mode_label} access to {canonical_url}...")
        title, dur = get_video_info(canonical_url, auth_args, is_private=args.private)
        print(f"SUCCESS! Accessible video: {title} ({sec_to_mmss(dur)})")
        return

    if args.render_only:
        if not plan_path.exists():
            sys.exit(f"No saved plan at {plan_path}. Run without --render-only first.")
        all_clips = [ClipItem.model_validate(item) for item in json.loads(plan_path.read_text(encoding="utf-8"))]
        all_clips = ensure_mandatory_hooks(all_clips)
        print(f"Loaded {len(all_clips)} saved clips from {plan_path} (mandatory hooks verified).")
    elif args.polish_only:
        if not plan_path.exists():
            sys.exit(f"No saved plan at {plan_path}. Run analysis first.")
        if not os.getenv("GEMINI_API_KEY"):
            sys.exit("Error: GEMINI_API_KEY not found in .env")
        profile_path = Path("profiles") / f"{args.game}.md"
        if not profile_path.exists():
            sys.exit(f"Profile not found: {profile_path}")
        profile_text = profile_path.read_text(encoding="utf-8")

        all_clips = [ClipItem.model_validate(item) for item in json.loads(plan_path.read_text(encoding="utf-8"))]
        all_clips = ensure_mandatory_hooks(all_clips)
        client = genai.Client()
        all_clips = polish_clip_plan(client, all_clips, profile_text, forced_model=args.model)

        video_title = read_title_from_metadata(meta_path, fallback=vid)
        plan_path.write_text(
            json.dumps([c.model_dump() for c in all_clips], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        save_markdown_sheet(all_clips, video_title, canonical_url, meta_path)
        print(f"\nUpdated {plan_path} and {meta_path}")
    else:
        if not os.getenv("GEMINI_API_KEY"):
            sys.exit("Error: GEMINI_API_KEY not found in .env")
        profile_path = Path("profiles") / f"{args.game}.md"
        if not profile_path.exists():
            sys.exit(f"Profile not found: {profile_path}")
        profile_text = profile_path.read_text(encoding="utf-8")

        mode_label = f"PRIVATE ({args.cookies or args.browser})" if args.private else "PUBLIC"
        print(f"[{mode_label}] Fetching video info for {canonical_url}...")
        video_title, duration = get_video_info(canonical_url, auth_args, is_private=args.private)
        print(f"Title: {video_title} | Duration: {sec_to_mmss(duration)}")

        effective_mode = args.mode
        if effective_mode == "auto":
            effective_mode = "overlap" if duration > 20 * 60 else "full"
            print(f"[Free-Tier Auto Mode] Video is {sec_to_mmss(duration)} -> using '{effective_mode}' mode.")

        client = genai.Client()
        all_clips: list[ClipItem] = []
        proxy_path = out_dir / "proxy_360p.mp4"
        uploaded_file = None

        try:
            if args.private:
                print("\n[Private Mode] Downloading compact 360p proxy for private Gemini analysis...")
                download_proxy_360p(canonical_url, proxy_path, auth_args)
                uploaded_file = upload_proxy_to_gemini(client, proxy_path)
                media_uri = uploaded_file.uri
                media_mime = uploaded_file.mime_type or "video/mp4"
            else:
                media_uri = canonical_url
                media_mime = None

            if effective_mode == "full":
                print(f"\n[Pass: Full Video] Reading 00:00–{sec_to_mmss(duration)} at 0.3 FPS (low-res)...")
                all_clips = analyze_window(
                    client=client,
                    models=models,
                    media_uri=media_uri,
                    media_mime=media_mime,
                    profile_text=profile_text,
                    start_sec=0,
                    end_sec=duration,
                    fps=0.3,
                    num_shorts=6,
                    num_longs=3,
                    low_res=True,
                )
            else:
                window = args.chunk_mins * 60
                step = max(300, (args.chunk_mins - args.overlap_mins) * 60)
                candidates: list[ClipItem] = []
                c_start = 0

                while c_start < duration:
                    c_end = min(c_start + window, duration)
                    if c_end - c_start < 120 and c_start > 0:
                        break
                    print(f"\n[Overlap Window] Analyzing {sec_to_mmss(c_start)}–{sec_to_mmss(c_end)} at 0.3 FPS...")
                    found = analyze_window(
                        client=client,
                        models=models,
                        media_uri=media_uri,
                        media_mime=media_mime,
                        profile_text=profile_text,
                        start_sec=c_start,
                        end_sec=c_end,
                        fps=0.3,
                        num_shorts=2,
                        num_longs=1,
                        low_res=True,
                    )
                    print(f"  Found {len(found)} candidate clip(s).")
                    candidates.extend(found)
                    if c_end >= duration:
                        break
                    c_start += step
                    time.sleep(25)

                all_clips = deduplicate_and_rank(
                    client=client,
                    models=POLISH_MODELS + ["gemini-3.5-flash-lite"],
                    candidates=candidates,
                    profile_text=profile_text,
                    target_longs=3,
                    target_shorts=6,
                )

            all_clips = ensure_mandatory_hooks(
                all_clips,
                client=client,
                models=models,
                media_uri=media_uri,
                media_mime=media_mime,
            )

            if not args.no_polish:
                all_clips = polish_clip_plan(client, all_clips, profile_text, forced_model=args.model)
        finally:
            if uploaded_file is not None:
                try:
                    client.files.delete(name=uploaded_file.name)
                    print(f"Cleaned up temporary Gemini cloud file ({uploaded_file.name}).")
                except Exception:
                    pass
            if proxy_path.exists():
                proxy_path.unlink(missing_ok=True)
                print("Cleaned up local 360p proxy file.")

        plan_path.write_text(
            json.dumps([c.model_dump() for c in all_clips], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        save_markdown_sheet(all_clips, video_title, canonical_url, meta_path)
        print(f"\nSaved full details to: {meta_path}")

    print_clip_table(all_clips)
    selected = select_indices_interactive(all_clips)
    if not selected:
        print(f"Exiting without rendering. Full details are saved in {meta_path}")
        return

    upscale_1440p = not args.no_upscale
    enable_cta = not args.no_cta

    for idx in selected:
        c = all_clips[idx]
        num = idx + 1
        slug = safe_slug(c.title)
        target_dir = long_dir if c.clip_type == "long" else shorts_dir
        prefix = "long" if c.clip_type == "long" else "short"
        tmp_path = target_dir / f"tmp_{num:02d}.mp4"
        final_path = target_dir / f"{prefix}_{num:02d}_{slug}.mp4"

        quality_tag = "1440p 16:9" if (c.clip_type == "long" and upscale_1440p) else ("1080p 16:9" if c.clip_type == "long" else f"1080x1920 {args.layout}")
        print(f"\n[{num}] Fetching {c.start_mmss}–{c.end_mmss} & rendering {quality_tag} -> {final_path.name}")
        download_section_master(canonical_url, c.start_mmss, c.end_mmss, tmp_path, auth_args=auth_args, is_private=args.private)
        render_master_clip(
            raw_mp4=tmp_path,
            out_mp4=final_path,
            clip=c,
            layout=args.layout,
            upscale_1440p=upscale_1440p,
            enable_cta=enable_cta,
            assets_dir=assets_dir,
            short_cta_mode=args.short_cta_mode,
        )
        tmp_path.unlink(missing_ok=True)

    print(f"\nDone! Opening output folder: {out_dir}")
    subprocess.run(["open", str(out_dir)], check=False)


if __name__ == "__main__":
    main()
