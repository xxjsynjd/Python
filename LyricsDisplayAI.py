#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LyricsDisplayAI.py —— 歌词显示（AI 对齐 + 上滑 + 对齐/排版/排列方向）

功能:
  1. 读歌词（--lrc 优先 > 同目录 .lrc > ID3）
  2. --auto-vocals 用 Demucs 分离人声（带缓存，秒读）
  3. Whisper 对人声轨逐字对齐
  4. 唱到哪弹哪 + 上滑过渡 + 水平对齐 + 排版模式 + 排列方向
  5. 读取不到歌词时不退出：画面以跨平台等宽字体红字显示
     “fatal: Unable to read ID3 tag: No Lyrics”
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys

import bsod
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# av 19 裁剪版不认 metadata_errors：包装 av.open 剥掉该参数，兼容 faster-whisper 解码
try:
    import av as _av
    _orig_av_open = _av.open

    def _av_open_compat(*a, **k):
        k.pop("metadata_errors", None)
        return _orig_av_open(*a, **k)

    _av.open = _av_open_compat
except ImportError:
    pass

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

BG = (8, 9, 14)
COL_PAST = (120, 130, 145, 200)
COL_NOW_BASE = (225, 228, 235, 245)
COL_NOW_HL = (255, 80, 80, 255)
COL_FUTURE = (170, 178, 190, 225)
COL_SHADOW = (0, 0, 0, 190)

# 无歌词时画面红字报错文本（等宽字体渲染）
FATAL_TEXT = "fatal: Unable to read ID3 tag: No Lyrics"
COL_FATAL = (255, 56, 56, 255)


def _decode_ffmpeg(path):
    p = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True)
    line = p.stdout.strip().splitlines()[0]
    parts = line.split(",")
    sr = int(float(parts[0]))
    ch = int(float(parts[1]))
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", path,
         "-f", "f32le", "-ac", str(ch), "-ar", str(sr), "-"],
        capture_output=True, check=True).stdout
    data = np.frombuffer(raw, dtype="<f4").reshape(-1, ch).copy()
    return data, sr


def load_audio(path):
    if not os.path.isfile(path):
        raise SystemExit(f"找不到文件: {path}")
    if not FFMPEG or not FFPROBE:
        raise bsod.CriticalSoftwareNotFoundError("需要 ffmpeg 和 ffprobe")
    return _decode_ffmpeg(path)


LRC_TS = re.compile(r"\[(\d+):(\d+)(?:[.:](\d+))?\]")
LRC_META = re.compile(r"^\[(ti|ar|al|by|offset):(.*)\]$", re.IGNORECASE)


def parse_lrc(text):
    lines = []
    offset_ms = 0
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        m = LRC_META.match(raw)
        if m:
            if m.group(1).lower() == "offset":
                try:
                    offset_ms = int(m.group(2).strip())
                except ValueError:
                    pass
            continue
        stamps = list(LRC_TS.finditer(raw))
        if not stamps:
            continue
        content = raw[stamps[-1].end():].strip()
        for st in stamps:
            mm = int(st.group(1))
            ss = int(st.group(2))
            frac = st.group(3) or "0"
            if len(frac) == 1:
                ms = int(frac) * 100
            elif len(frac) == 2:
                ms = int(frac) * 10
            else:
                ms = int(frac[:3])
            t = mm * 60 + ss + ms / 1000.0 + offset_ms / 1000.0
            if content:
                lines.append((max(0.0, t), content))
    lines.sort(key=lambda x: x[0])
    return lines


def read_lrc_file(audio_path):
    base = os.path.splitext(audio_path)[0]
    for ext in (".lrc", ".LRC"):
        p = base + ext
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return parse_lrc(f.read())
            except UnicodeDecodeError:
                with open(p, "r", encoding="gbk", errors="ignore") as f:
                    return parse_lrc(f.read())
    return None


def read_id3_lyrics(audio_path):
    try:
        from mutagen import File as MFile
    except ImportError:
        return None
    try:
        m = MFile(audio_path)
    except Exception:
        return None
    if m is None:
        return None
    candidates = []
    for key in (m.keys() if hasattr(m, "keys") else []):
        if key.startswith("USLT"):
            try:
                candidates.append(str(m[key]))
            except Exception:
                pass
    for field in ("lyrics", "LYRICS", "unsyncedlyrics",
                  "UNSYNCEDLYRICS", "©lyr"):
        if field in m:
            try:
                val = m[field]
                if isinstance(val, list):
                    val = val[0]
                candidates.append(str(val))
            except Exception:
                pass
    for text in candidates:
        lines = parse_lrc(text)
        if lines:
            return lines
    return None


def load_lyrics(audio_path, lrc_path=None):
    if lrc_path and os.path.isfile(lrc_path):
        try:
            with open(lrc_path, "r", encoding="utf-8") as f:
                lines = parse_lrc(f.read())
        except UnicodeDecodeError:
            with open(lrc_path, "r", encoding="gbk", errors="ignore") as f:
                lines = parse_lrc(f.read())
        if lines:
            print(f"  歌词来源: 指定文件 {lrc_path} ({len(lines)} 行)",
                  file=sys.stderr)
            return lines

    lines = read_lrc_file(audio_path)
    if lines:
        print(f"  歌词来源: LRC ({len(lines)} 行)", file=sys.stderr)
        return lines

    lines = read_id3_lyrics(audio_path)
    if lines:
        print(f"  歌词来源: ID3 ({len(lines)} 行)", file=sys.stderr)
        return lines

    print("  未读取到歌词（无指定 .lrc / 同名 .lrc / ID3 歌词）",
          file=sys.stderr)
    return []


def find_or_create_vocals(audio_path, cache_dir=".vocals_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(audio_path))[0]
    cache_path = os.path.join(cache_dir, base + "_vocals.wav")
    if os.path.isfile(cache_path):
        print(f"      缓存命中: {cache_path}", file=sys.stderr)
        return cache_path
    demucs_bin = shutil.which("demucs")
    if not demucs_bin:
        print("      未找到 demucs，跳过分离", file=sys.stderr)
        return None
    print("      正在用 Demucs 分离人声...", file=sys.stderr)
    tmp_out = os.path.join(cache_dir, "_tmp_" + base)
    os.makedirs(tmp_out, exist_ok=True)
    cmd = [demucs_bin, "--two-stems", "vocals",
           "-o", tmp_out, "--float32",
           "-n", "htdemucs", "-d", "cpu", audio_path]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired:
        shutil.rmtree(tmp_out, ignore_errors=True)
        return None
    if p.returncode != 0:
        print(f"      分离失败: {p.stderr.strip()[-200:]}", file=sys.stderr)
        shutil.rmtree(tmp_out, ignore_errors=True)
        return None
    vocals_src = None
    inst_src = None
    for root, _, files in os.walk(tmp_out):
        for fn in files:
            if fn == "vocals.wav":
                vocals_src = os.path.join(root, fn)
            elif fn == "no_vocals.wav":
                inst_src = os.path.join(root, fn)
    if not vocals_src:
        shutil.rmtree(tmp_out, ignore_errors=True)
        return None
    shutil.move(vocals_src, cache_path)
    if inst_src:
        try:
            shutil.move(inst_src,
                        os.path.join(cache_dir, base + "_instrumental.wav"))
        except Exception:
            pass
    shutil.rmtree(tmp_out, ignore_errors=True)
    print(f"      人声已缓存: {cache_path}", file=sys.stderr)
    return cache_path


def align_words_with_whisper(audio_path, lrc_lines, model_size="base",
                             lang="zh", unit="char"):
    engine = None
    try:
        from faster_whisper import WhisperModel
        print(f"  使用 faster-whisper ({model_size})", file=sys.stderr)
        engine = ("faster", WhisperModel(model_size, device="cpu",
                                          compute_type="float32"))
    except ImportError:
        pass
    if engine is None:
        try:
            import whisper
            print(f"  使用 openai-whisper ({model_size})", file=sys.stderr)
            engine = ("whisper", whisper.load_model(model_size))
        except ImportError:
            print("  未找到 whisper 库，退回均匀分配", file=sys.stderr)
            return None

    print("  AI 对齐中…", file=sys.stderr)
    words = []
    if engine[0] == "faster":
        segments, _ = engine[1].transcribe(
            audio_path, language=lang,
            word_timestamps=True, beam_size=5)
        for seg in segments:
            if seg.words:
                for w in seg.words:
                    words.append((w.start, w.end, w.word.strip()))
    else:
        result = engine[1].transcribe(audio_path, language=lang,
                                       word_timestamps=True)
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                words.append((w["start"], w["end"], w["word"].strip()))

    if not words:
        print("  AI 未返回词时间戳，退回均匀分配", file=sys.stderr)
        return None

    print(f"  AI 识别到 {len(words)} 个词", file=sys.stderr)

    char_times = []
    for line_idx, (line_t, line_text) in enumerate(lrc_lines):
        t_start = line_t
        t_end = lrc_lines[line_idx + 1][0] if line_idx + 1 < len(lrc_lines) \
                else line_t + 4.0
        words_in = [(ws, we, w) for ws, we, w in words
                    if ws >= t_start - 0.3 and ws < t_end + 0.3]
        if not words_in:
            n = len(line_text)
            step = (t_end - t_start) / max(n, 1)
            for k, ch in enumerate(line_text):
                char_times.append((ch, t_start + k * step,
                                   t_start + (k + 1) * step))
            continue

        total_chars = len(line_text)
        total_word_chars = sum(len(w[2]) for w in words_in)
        if total_word_chars == 0:
            total_word_chars = 1

        char_idx = 0
        for ws, we, w in words_in:
            w_len = len(w)
            span = max(1, int(round(w_len * total_chars /
                                     total_word_chars)))
            span = min(span, total_chars - char_idx)
            if span <= 0:
                continue
            for j in range(span):
                if char_idx >= total_chars:
                    break
                ch = line_text[char_idx]
                if unit == "word":
                    # 整词模式：词内所有字符共享词的起止时间，整词同步变色/弹跳
                    cs, ce = ws, we
                else:
                    cs = ws + (we - ws) * j / span
                    ce = ws + (we - ws) * (j + 1) / span
                char_times.append((ch, cs, ce))
                char_idx += 1

        if char_idx < total_chars:
            n_rest = total_chars - char_idx
            step = max(0.05, (t_end - t_start) / max(total_chars, 1))
            for j in range(n_rest):
                ch = line_text[char_idx + j]
                cs = t_end - (n_rest - j) * step
                ce = cs + step
                char_times.append((ch, cs, ce))

    return char_times


def load_font(path, size):
    if path and os.path.isfile(path):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    for p in (
        "/system/fonts/NotoSansCJK-Regular.ttc",
        "/system/fonts/NotoSansSC-Regular.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def load_mono_font(size):
    """跨平台加载等宽字体（Android Termux / Linux / Windows / macOS）。

    找不到等宽字体时回退到通用字体，再退回 PIL 默认字体。
    """
    candidates = (
        # Android / Termux
        "/system/fonts/DroidSansMono.ttf",
        "/data/data/com.termux/files/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
        # Windows
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cour.ttf",
        # macOS
        "/System/Library/Fonts/Menlo.ttc",
    )
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return load_font(None, size)


def is_punct(ch):
    return ch in "，。！？、；：,.!?;:—… \t\n\"'（）()《》【】"


def collapse_to_words(text, row):
    """整词模式：按空格分词，词内所有字符共享该词的起止时间，整词同步变色/弹跳。
    词边界以 LRC 文本空格为准，避免 Whisper 子词切分造成半词高亮。
    row: [(ch, cs, ce), ...] 与 text 等长。"""
    out = list(row)
    n = len(text)
    k = 0
    while k < n:
        if text[k] == " ":
            k += 1
            continue
        j = k
        while j < n and text[j] != " ":
            j += 1
        if k < len(row) and j - 1 < len(row):
            ws = row[k][1]
            we = row[j - 1][2]
            for p in range(k, j):
                if p < len(row):
                    ch, _, _ = row[p]
                    out[p] = (ch, ws, we)
        k = j
    return out


WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[.\-'][A-Za-z0-9]+)*|\S")


def split_words(text):
    """把一行文本按空格切成词，返回 [(word, c_start, c_end), ...]（字符区间左闭右开）。"""
    return [(m.group(0), m.start(), m.end())
            for m in WORD_RE.finditer(text)]


def marks_path_for(audio_path, marks_arg=None):
    if marks_arg:
        return marks_arg
    base = os.path.splitext(audio_path)[0]
    return base + ".words.json"


def load_marks(path):
    """读取词级打点表；文件缺失或损坏返回 None。不清空、不修改原文件。"""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("lines"), list):
            return data
    except Exception as e:
        print(f"  打点表读取失败: {e}", file=sys.stderr)
    return None


def save_marks(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def marks_to_char_times(lyrics, marks):
    """按手动词级打点表生成 char_times_map：词内字符共享该词打点起点；
    未打点到的词在句长内均分兜底。返回 {行号: [(ch, cs, ce), ...]}。"""
    mlines = marks.get("lines", []) if marks else []
    cmap = {}
    for i, (t, txt) in enumerate(lyrics):
        t_end = lyrics[i + 1][0] if i + 1 < len(lyrics) else t + 4.0
        mline = mlines[i] if i < len(mlines) else None
        mwords = mline.get("words", []) if mline else []
        words = split_words(txt)

        # 每词打点时间（None 表示未打点）；e 为自定义出点（可空）
        w_times = []
        w_ends = []
        for wi in range(len(words)):
            wt = None
            we = None
            if wi < len(mwords):
                if mwords[wi].get("t") is not None:
                    try:
                        wt = float(mwords[wi]["t"])
                    except (TypeError, ValueError):
                        wt = None
                if mwords[wi].get("e") is not None:
                    try:
                        we = float(mwords[wi]["e"])
                    except (TypeError, ValueError):
                        we = None
            w_times.append(wt)
            w_ends.append(we)

        # 未打点词：按句内位置均分兜底
        n_w = max(len(words), 1)
        for wi, wt in enumerate(w_times):
            if wt is None:
                w_times[wi] = t + (t_end - t) * wi / n_w

        # 字符 -> 所属词索引
        char_w = [-1] * len(txt)
        for wi, (_, a, b) in enumerate(words):
            for k in range(a, min(b, len(txt))):
                char_w[k] = wi

        row = []
        for k, ch in enumerate(txt):
            wi = char_w[k]
            if wi >= 0:
                cs = w_times[wi]
                if w_ends[wi] is not None:
                    ce = w_ends[wi]
                else:
                    ce = w_times[wi + 1] if wi + 1 < len(w_times) else t_end
                ce = max(ce, cs + 1e-3)
            else:
                cs = t
                ce = t_end
            row.append((ch, cs, ce))
        cmap[i] = row
    return cmap


def char_bounce(cur_sec, t_start, max_scale=1.35, duration=0.18):
    dt = cur_sec - t_start
    if dt < 0 or dt >= duration or duration <= 1e-6:
        return 1.0, 0.0
    p = dt / duration
    rise = 0.55
    if p < rise:
        e = p / rise
        amp = math.sin(e * math.pi / 2)
    else:
        e = (p - rise) / (1 - rise)
        amp = math.cos(e * math.pi / 2)
    return 1.0 + (max_scale - 1.0) * amp, -8.0 * amp


def squash_scale(dt, dur, squash=0.7, ease_out=False):
    """星星模式：词被砸下后的垂直回弹，返回 sy 缩放。
    dt<0 未唱到为 1；p=0 立刻压到 squash，随后回弹；ease_out 开启时先快后慢（缓动出点）。"""
    if dt < 0 or dur <= 1e-6:
        return 1.0
    p = min(dt / dur, 1.0)
    e = 1.0 - (1.0 - p) ** 3 if ease_out else p
    return squash + (1.0 - squash) * e


def star_polygon(cx, cy, r_out, r_in=None, points=5, rot=-90.0):
    """五角星顶点坐标。"""
    if r_in is None:
        r_in = r_out * 0.45
    pts = []
    for i in range(points * 2):
        r = r_out if i % 2 == 0 else r_in
        ang = math.radians(rot + i * 180.0 / points)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def lerp(a, b, p):
    return a + (b - a) * p


# 星星颜色预设（供 TUI 循环选择）；默认第一项为酷狗官方亮蓝
STAR_COLOR_PRESETS = [
    ("亮蓝", (77, 196, 255)),
    ("金黄", (255, 214, 88)),
    ("粉红", (255, 150, 200)),
    ("嫩绿", (120, 230, 150)),
    ("纯白", (240, 240, 240)),
]
STAR_DEFAULT_COLOR = STAR_COLOR_PRESETS[0][1]


def parse_color(s):
    """解析 '#RRGGBB' 或 'r,g,b' 为 RGB 元组；非法值回退默认亮蓝。"""
    if isinstance(s, (tuple, list)):
        return tuple(int(x) for x in s[:3])
    if not s:
        return STAR_DEFAULT_COLOR
    s = str(s).strip()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 6:
            try:
                return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError:
                pass
    if "," in s:
        parts = [x.strip() for x in s.split(",")]
        if len(parts) == 3:
            try:
                return tuple(max(0, min(255, int(float(x)))) for x in parts)
            except ValueError:
                pass
    return STAR_DEFAULT_COLOR


def lighten(rgb, f=0.45):
    """向白色提亮，用于星星描边。"""
    return tuple(min(255, int(c + (255 - c) * f)) for c in rgb)


# 描边/发光八方向偏移
STROKE_DIRS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def _mask_dilate(mask, w):
    """二值字形 mask 按八方向膨胀 w px。"""
    a = np.asarray(mask)
    if w <= 0:
        return a
    out = a.copy()
    for dx, dy in STROKE_DIRS:
        out = np.maximum(out, np.roll(np.roll(a, dy * w, axis=0),
                                       dx * w, axis=1))
    return out


def _mask_erode(mask, w):
    """二值字形 mask 按八方向腐蚀 w px。"""
    a = np.asarray(mask)
    if w <= 0:
        return a
    out = a.copy()
    for dx, dy in STROKE_DIRS:
        out = np.minimum(out, np.roll(np.roll(a, dy * w, axis=0),
                                      dx * w, axis=1))
    return out


def parse_style(raw):
    """解析文字样式 {bold, italic, underline, strike, color}。

    缺省全关；color 为 '#RRGGBB' 或 None（None=沿用默认文字高亮/底色）。
    非法值回退默认。
    """
    d = {"bold": False, "italic": False, "underline": False,
         "strike": False, "color": None}
    if isinstance(raw, dict):
        for k in ("bold", "italic", "underline", "strike"):
            if k in raw:
                d[k] = bool(raw[k])
        if raw.get("color"):
            c = raw["color"]
            ok = isinstance(c, (tuple, list)) or (
                isinstance(c, str) and (
                    (c.startswith("#") and len(c) == 7) or "," in c))
            if ok:
                d["color"] = "#%02x%02x%02x" % parse_color(c)
    return d


def _clamp(v, lo, hi, default):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def parse_effects(raw):
    """解析文本效果（对齐 Word 文本效果：阴影 / 映像倒影 / 发光）。

    每项 {on, color, ...参数}；缺省全关，非法项回退默认。
    shadow:  color/distance/blur/opacity；reflection: opacity/distance/scale；
    glow:    color/size/opacity。
    """
    d = {
        "shadow": {"on": False, "color": "#000000", "distance": 4.0,
                    "blur": 3.0, "opacity": 128},
        "reflection": {"on": False, "opacity": 80, "distance": 6.0,
                       "scale": 0.5},
        "glow": {"on": False, "color": "#FFFFFF", "size": 4.0,
                 "opacity": 120},
    }
    if not isinstance(raw, dict):
        return d
    s = raw.get("shadow")
    if isinstance(s, dict):
        d["shadow"]["on"] = bool(s.get("on", False))
        if s.get("color"):
            d["shadow"]["color"] = "#%02x%02x%02x" % parse_color(s["color"])
        d["shadow"]["distance"] = _clamp(s.get("distance"), 0, 30, 4.0)
        d["shadow"]["blur"] = _clamp(s.get("blur"), 0, 20, 3.0)
        d["shadow"]["opacity"] = int(_clamp(s.get("opacity"), 0, 255, 128))
    r = raw.get("reflection")
    if isinstance(r, dict):
        d["reflection"]["on"] = bool(r.get("on", False))
        d["reflection"]["opacity"] = int(_clamp(r.get("opacity"), 0, 255, 80))
        d["reflection"]["distance"] = _clamp(r.get("distance"), 0, 40, 6.0)
        d["reflection"]["scale"] = _clamp(r.get("scale"), 0.1, 1.0, 0.5)
    g = raw.get("glow")
    if isinstance(g, dict):
        d["glow"]["on"] = bool(g.get("on", False))
        if g.get("color"):
            d["glow"]["color"] = "#%02x%02x%02x" % parse_color(g["color"])
        d["glow"]["size"] = _clamp(g.get("size"), 0, 20, 4.0)
        d["glow"]["opacity"] = int(_clamp(g.get("opacity"), 0, 255, 120))
    return d


LAYOUT_ALIGNS = ["left", "center", "right"]
LAYOUT_ARRANGES = ["h", "v", "h-stagger", "v-stagger"]


def parse_layout(raw, defaults):
    """解析排版设置 {align, arrange, line_gap}；非法项回退 defaults。"""
    d = dict(defaults)
    if not isinstance(raw, dict):
        return d
    if raw.get("align") in LAYOUT_ALIGNS:
        d["align"] = raw["align"]
    if raw.get("arrange") in LAYOUT_ARRANGES:
        d["arrange"] = raw["arrange"]
    try:
        g = float(raw["line_gap"])
        d["line_gap"] = max(0.8, min(3.0, g))
    except (TypeError, ValueError, KeyError):
        pass
    return d


def parse_strokes(raw):
    """解析描边/发光层列表；每层 {type, color, width, position}。非法项回退默认。

    position: outer(外侧 ]) / center(居中) / inner(内侧 [)；发光恒为外扩。
    """
    out = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        typ = item.get("type", "stroke")
        if typ not in ("stroke", "glow"):
            typ = "stroke"
        pos = item.get("position", "outer")
        if pos not in ("outer", "center", "inner"):
            pos = "outer"
        col = parse_color(item.get("color"))
        try:
            w = float(item.get("width", 2))
        except (TypeError, ValueError):
            w = 2.0
        out.append({"type": typ, "color": col,
                    "width": max(0.0, min(w, 20.0)), "position": pos})
    return out


def _text_bbox(font, text):
    return font.getbbox(text)


def _char_w(font, ch):
    bbox = font.getbbox(ch)
    return bbox[2] - bbox[0]


def _wrap_idx_h(font, text, max_w):
    """横排按宽度贪心折行，返回每行对应的原字符索引列表。
    英文/数字单词整体不拆，优先在空格处断行；单词自身超宽才逐字硬拆。"""
    n = len(text)
    if not max_w or max_w <= 0:
        return [list(range(n))]
    spans = [m.span() for m in re.finditer(
        r"[A-Za-z0-9]+(?:[.\-'][A-Za-z0-9]+)*|\s|.", text)]
    lines_idx, cur_idx, cur_w = [], [], 0
    for a, b in spans:
        idx = list(range(a, b))
        tw = sum(_char_w(font, text[k]) for k in idx)
        tok = text[a:b]
        is_word = bool(tok) and not tok.isspace() and re.match(r"[A-Za-z0-9]", tok[0])
        if cur_idx and cur_w + tw > max_w:
            lines_idx.append(cur_idx)
            cur_idx, cur_w = [], 0
        if is_word and tw > max_w:
            # 单词比可用宽度还宽：逐字硬拆，保证不横向溢出
            for k in idx:
                cw = _char_w(font, text[k])
                if cur_idx and cur_w + cw > max_w:
                    lines_idx.append(cur_idx)
                    cur_idx, cur_w = [k], cw
                else:
                    cur_idx.append(k)
                    cur_w += cw
        else:
            cur_idx += idx
            cur_w += tw
    if cur_idx:
        lines_idx.append(cur_idx)
    return [sl for sl in lines_idx if sl]


def wrap_text_h(font, text, max_w):
    """横排按最大宽度贪心折行，返回行文本列表；max_w 为空/<=0 时不折行。"""
    if not text:
        return []
    if not max_w or max_w <= 0:
        return [text]
    return [text[sl[0]:sl[-1] + 1].rstrip()
            for sl in _wrap_idx_h(font, text, max_w)]


def _draw_text_static(canvas, x, y, text, font, col, shadow_col):
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.text((x + 2, y + 2), text, font=font, fill=shadow_col)
    draw.text((x, y), text, font=font, fill=col)


def draw_line_h(canvas, cx, y, text, font, col, shadow_col, align, max_w=None):
    """横排静态句；超出 max_w 时自动折成多行，垂直居中堆叠。"""
    draw = ImageDraw.Draw(canvas, "RGBA")
    lines = wrap_text_h(font, text, max_w)
    lh = int(font.size * 1.35)
    total_h = lh * len(lines)
    for j, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if align == "center":
            x = cx - tw / 2 - bbox[0]
        elif align == "left":
            x = cx - bbox[0]
        else:
            x = cx - tw - bbox[0]
        line_y = y - total_h / 2 + j * lh
        yy = line_y + lh / 2 - th / 2 - bbox[1]
        _draw_text_static(canvas, x, yy, line, font, col, shadow_col)


def draw_line_v(canvas, cx, cy, text, font, col, shadow_col, align):
    """竖排一列：从上到下，每字一行（居中/顶/底 对齐）"""
    draw = ImageDraw.Draw(canvas, "RGBA")
    n = len(text)
    if n == 0:
        return
    ch_h = font.size
    gap = int(ch_h * 1.15)
    total_h = gap * n
    if align == "center":
        y0 = cy - total_h / 2
    elif align == "left":   # 竖排时，"left" = 顶端对齐
        y0 = cy
    else:                    # right = 底部对齐
        y0 = cy - total_h

    for k, ch in enumerate(text):
        bbox = draw.textbbox((0, 0), ch, font=font)
        cw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = cx - cw / 2 - bbox[0]
        y = y0 + k * gap - th / 2 - bbox[1]
        _draw_text_static(canvas, x, y, ch, font, col, shadow_col)


def draw_current_h(canvas, cx, y_center, text, font,
                   char_times, cur_sec,
                   base_col, hl_col, shadow_col,
                   bounce_scale=1.35, bounce_dur=0.18,
                   align="center", max_w=None,
                   anim="bounce", ease_out=False,
                   star_flight=0.16, star_r=11,
                   star_squash=0.72, star_turn=0.0,
                   star_flight_ratio=0.30,
                   star_color=STAR_DEFAULT_COLOR,
                   star_fade_in=1.5, star_fade_out=3.0,
                   strokes=None, style=None, effects=None, total_sec=0.0):
    """横排当前句；anim=bounce 逐字/整词弹跳，anim=star 酷狗式星星弹跳+字形下压。"""
    n = len(text)
    if n == 0:
        return
    strokes = parse_strokes(strokes)
    style = parse_style(style)
    effects = parse_effects(effects)
    stroke_pad = int(max((s["width"] for s in strokes), default=0)) + 2
    widths = [_char_w(font, ch) for ch in text]

    # 按宽度贪心分行，记录每行的原字符索引（英文单词整体不拆）
    if max_w and max_w > 0:
        lines_idx = _wrap_idx_h(font, text, max_w)
    else:
        lines_idx = [list(range(n))]

    row_w = [sum(widths[k] for k in idxs) for idxs in lines_idx]
    char_row, char_prefix = {}, {}
    for j, idxs in enumerate(lines_idx):
        run = 0
        for k in idxs:
            char_row[k] = j
            char_prefix[k] = run
            run += widths[k]

    base_bbox = font.getbbox("测Ag")
    line_h = base_bbox[3] - base_bbox[1]
    lh = int(line_h * 1.3)
    pad = int(line_h * 0.9)
    layer_w = int(max(row_w)) + pad * 2
    layer_h = int(lh * len(lines_idx)) + pad * 2
    layer = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))

    # 词级分组（星星模式按词下压与跳跃）
    words = split_words(text)
    char_widx = [-1] * n
    for wi, (_, a, b) in enumerate(words):
        for k in range(a, min(b, n)):
            char_widx[k] = wi
    w_cs = [None] * len(words)
    for wi, (_, a, b) in enumerate(words):
        if a < len(char_times):
            w_cs[wi] = char_times[a][1]
    cur_wi = -1
    for wi in range(len(words)):
        if w_cs[wi] is not None and cur_sec >= w_cs[wi]:
            cur_wi = wi

    char_xy = [(0.0, 0.0)] * n
    for k in range(n):
        ch = text[k]
        if k < len(char_times):
            _, cs, ce = char_times[k]
        else:
            cs = ce = 0.0
        bbox = font.getbbox(ch)
        cw = bbox[2] - bbox[0]
        ch_h = bbox[3] - bbox[1]

        j = char_row[k]
        if align == "center":
            row_x = (layer_w - row_w[j]) / 2
        elif align == "left":
            row_x = pad
        else:
            row_x = layer_w - pad - row_w[j]
        char_cx_layer = row_x + char_prefix[k] + cw / 2
        char_cy_layer = pad + lh * (j + 0.5)
        char_xy[k] = (char_cx_layer, char_cy_layer)

        wi = char_widx[k]
        if anim == "star" and wi >= 0:
            dt = cur_sec - w_cs[wi]
            is_sung = cur_sec >= w_cs[wi]
            if is_punct(ch):
                sx = sy = 1.0
                dy = 0.0
            else:
                sy = squash_scale(dt, bounce_dur, squash=star_squash,
                                  ease_out=ease_out)
                sx = 1.0
                dy = 0.0
        else:
            if is_punct(ch):
                sx = sy = 1.0
                dy = 0.0
            else:
                sx, dy = char_bounce(cur_sec, cs, bounce_scale, bounce_dur)
                sy = sx
            is_sung = cur_sec >= cs
        col = hl_col if is_sung else base_col
        if style["color"]:
            col = parse_color(style["color"])

        pad_c = int(ch_h) + 8 + stroke_pad
        cw_i = int(cw * sx) + pad_c * 2
        ch_i = int(ch_h * sy) + pad_c * 2
        cimg = Image.new("RGBA", (cw_i, ch_i), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cimg)
        ox = pad_c - bbox[0]
        oy = pad_c - bbox[1]
        cd.text((ox + 2, oy + 2), ch, font=font, fill=shadow_col)
        # 字形二值 mask，供多层描边/发光按位置派生边缘
        gm = Image.new("L", cimg.size, 0)
        ImageDraw.Draw(gm).text((ox, oy), ch, font=font, fill=255)
        gm_arr = np.asarray(gm)
        # 文本效果：阴影 / 发光（逐字底层叠加；映像倒影在整句层处理）
        sh = effects["shadow"]
        if sh["on"]:
            off = int(round(sh["distance"]))
            sm = _mask_dilate(gm_arr, max(1, int(sh["blur"])))
            sm_img = Image.fromarray(sm, "L").filter(
                ImageFilter.GaussianBlur(max(0.5, sh["blur"])))
            sa = np.asarray(sm_img).astype(np.float64) * sh["opacity"] / 255.0
            if off:
                sa = np.roll(sa, off, axis=0)
            sc = parse_color(sh["color"])
            slay = np.zeros((cimg.size[1], cimg.size[0], 4), dtype=np.uint8)
            slay[..., 0], slay[..., 1], slay[..., 2] = sc
            slay[..., 3] = sa.astype(np.uint8)
            cimg.alpha_composite(Image.fromarray(slay, "RGBA"))
        gl = effects["glow"]
        if gl["on"]:
            gm2 = _mask_dilate(gm_arr, max(1, int(gl["size"])))
            gi = Image.fromarray(gm2, "L").filter(
                ImageFilter.GaussianBlur(max(0.5, gl["size"])))
            ga = np.asarray(gi).astype(np.float64) * gl["opacity"] / 255.0
            gc = parse_color(gl["color"])
            glay = np.zeros((cimg.size[1], cimg.size[0], 4), dtype=np.uint8)
            glay[..., 0], glay[..., 1], glay[..., 2] = gc
            glay[..., 3] = ga.astype(np.uint8)
            cimg.alpha_composite(Image.fromarray(glay, "RGBA"))
        for st in strokes:
            w = int(round(st["width"]))
            if w <= 0:
                continue
            sc = st["color"]
            pos = st.get("position", "outer")
            if st["type"] == "glow":
                alpha, edge = 110, _mask_dilate(gm_arr, w + 1)
            elif pos == "inner":
                alpha = 255
                er = _mask_erode(gm_arr, w)
                edge = np.where(gm_arr > er, 255, 0).astype(np.uint8)
            elif pos == "center":
                alpha = 255
                edge = _mask_dilate(gm_arr, max(1, w // 2))
            else:  # outer 外侧
                alpha = 255
                d = _mask_dilate(gm_arr, w)
                edge = np.where(d > gm_arr, 255, 0).astype(np.uint8)
            lay = np.zeros((cimg.size[1], cimg.size[0], 4), dtype=np.uint8)
            lay[..., 0], lay[..., 1], lay[..., 2] = sc[0], sc[1], sc[2]
            lay[..., 3] = (edge.astype(np.float64) * alpha / 255).astype(np.uint8)
            cimg.alpha_composite(Image.fromarray(lay, "RGBA"))
        cd.text((ox, oy), ch, font=font, fill=col)

        # ---- 文字样式：粗体 / 下划线 / 斜体 ----
        if style["bold"]:
            bm = _mask_dilate(gm_arr, 1)
            blay = np.zeros((cimg.size[1], cimg.size[0], 4), dtype=np.uint8)
            blay[..., 0], blay[..., 1], blay[..., 2] = col[0], col[1], col[2]
            blay[..., 3] = bm
            cimg.alpha_composite(Image.fromarray(blay, "RGBA"))
        if style["underline"]:
            u_th = max(1, font.size // 18)
            uy = oy + bbox[3] + max(2, font.size // 12)
            cd.line([(ox + bbox[0], uy), (ox + bbox[2], uy)],
                    fill=col, width=u_th)
        if style["strike"]:
            s_th = max(1, font.size // 18)
            sm = oy + (bbox[1] + bbox[3]) // 2
            cd.line([(ox + bbox[0], sm), (ox + bbox[2], sm)],
                    fill=col, width=s_th)
        if style["italic"]:
            w0, h0 = cimg.size
            shear = 0.22
            cimg = cimg.transform((w0, h0), Image.AFFINE,
                                  (1, shear, 0, 0, 1, 0),
                                  resample=Image.BILINEAR)

        if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
            cimg = cimg.resize((max(1, int(cw_i * sx)),
                                max(1, int(ch_i * sy))),
                               Image.BILINEAR)
        paste_x = char_cx_layer - cimg.width / 2
        paste_y = char_cy_layer - cimg.height / 2 + dy
        layer.alpha_composite(cimg, (int(paste_x), int(paste_y)))

    # 星星：沿当前词位直线平滑跟随；全局开头淡入 / 结尾淡出（仅星星，文字不透明）
    if anim == "star" and cur_wi >= 0 and words:
        def word_center(wi):
            idxs = [k for k in range(n) if char_widx[k] == wi]
            if not idxs:
                return None
            x = sum(char_xy[k][0] for k in idxs) / len(idxs)
            y = sum(char_xy[k][1] for k in idxs) / len(idxs)
            return x, y

        cur = word_center(cur_wi)
        prev_wi = cur_wi - 1
        while prev_wi >= 0 and word_center(prev_wi) is None:
            prev_wi -= 1
        prev = word_center(prev_wi) if prev_wi >= 0 else None
        sd = ImageDraw.Draw(layer)

        # 全局淡入淡出：开头 star_fade_in 秒淡入，结尾 star_fade_out 秒淡出
        alpha = 255.0
        if total_sec and total_sec > 0:
            if cur_sec < star_fade_in:
                alpha *= max(0.0, cur_sec / star_fade_in)
            remain = total_sec - cur_sec
            if remain < star_fade_out:
                alpha *= max(0.0, remain / star_fade_out)

        # 当前词时长；过渡时长与（可选）旋转都随词时长自适应
        if cur_wi + 1 < len(w_cs) and w_cs[cur_wi + 1] is not None:
            dur_w = max(1e-3, w_cs[cur_wi + 1] - w_cs[cur_wi])
        else:
            dur_w = max(1e-3, bounce_dur)
        q = min(max((cur_sec - w_cs[cur_wi]) / dur_w, 0.0), 1.0)
        # star_turn=0 朝向固定（官方平滑跟随）；>0 时按词时长旋转，取 72° 倍数
        rot = -90.0 + (cur_wi + q) * star_turn if star_turn else -90.0

        fill = tuple(star_color)
        outline = lighten(star_color)

        def _draw_star(x, y, a, rot_angle):
            if a <= 4:
                return
            pts = star_polygon(x, y, star_r, rot=rot_angle)
            aa = int(max(0, min(255, a)))
            sd.polygon(pts, fill=(*fill, aa),
                       outline=(*outline, aa))

        if cur:
            cxx, cyy = cur
            dt = cur_sec - w_cs[cur_wi]
            # 平滑跟随：直线插值过渡，无抛物线弧；时长跟随当前词时长，star_flight 兜底
            flight_dur = min(dur_w, max(star_flight, star_flight_ratio * dur_w))
            p = min(max(dt / flight_dur, 0.0), 1.0) if flight_dur > 1e-6 else 1.0
            if prev and p < 1.0:
                px, py = prev
                sx = lerp(px, cxx, p)
                sy = lerp(py, cyy, p)
            else:
                sx, sy = cxx, cyy
            star_y = sy - font.size * 0.95
            _draw_star(sx, star_y, alpha, rot)

    if align == "center":
        layer_x = cx - layer_w / 2
    elif align == "left":
        layer_x = cx - pad
    else:
        layer_x = cx - layer_w + pad
    canvas.alpha_composite(layer, (int(layer_x),
                                   int(y_center - layer_h / 2)))

    # 映像（倒影）：整句垂直翻转，自上而下渐隐，贴在主层下方
    rf = effects["reflection"]
    if rf["on"]:
        refl = layer.transpose(Image.FLIP_TOP_BOTTOM)
        if abs(rf["scale"] - 1.0) > 1e-3:
            refl = refl.resize((max(1, int(refl.width * rf["scale"])),
                                max(1, int(refl.height * rf["scale"]))),
                               Image.BILINEAR)
        grad = np.linspace(rf["opacity"], 0, refl.height)[:, None]
        ra = np.asarray(refl).astype(np.float64)
        ra[..., 3] = ra[..., 3] * grad / 255.0
        refl = Image.fromarray(ra.astype(np.uint8), "RGBA")
        refl_x = layer_x + (layer_w - refl.width) / 2
        refl_y = y_center + layer_h / 2 + int(rf["distance"])
        canvas.alpha_composite(refl, (int(refl_x), int(refl_y)))


def draw_current_v(canvas, cx, cy_center, text, font,
                   char_times, cur_sec,
                   base_col, hl_col, shadow_col,
                   bounce_scale=1.35, bounce_dur=0.18,
                   align="center"):
    """竖排当前句：逐字弹跳，从下到上"""
    n = len(text)
    if n == 0:
        return
    ch_h = font.size
    gap = int(ch_h * 1.15)
    total_h = gap * n
    if align == "center":
        y0 = cy_center - total_h / 2
    elif align == "left":    # 顶端
        y0 = cy_center
    else:                     # 底部
        y0 = cy_center - total_h

    draw = ImageDraw.Draw(canvas, "RGBA")
    for k, ch in enumerate(text):
        if k < len(char_times):
            _, cs, ce = char_times[k]
        else:
            cs = ce = 0.0
        bbox = draw.textbbox((0, 0), ch, font=font)
        cw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        if is_punct(ch):
            sx = sy = 1.0
            dy = 0.0
        else:
            sx, dy = char_bounce(cur_sec, cs, bounce_scale, bounce_dur)
            sy = sx

        is_sung = cur_sec >= cs
        col = hl_col if is_sung else base_col

        c_x = cx - cw / 2 - bbox[0]
        c_y = y0 + k * gap - th / 2 - bbox[1]

        # 用临时图做缩放
        pad = int(th) + 8
        cimg = Image.new("RGBA", (int(cw * sx) + pad * 2,
                                  int(th * sy) + pad * 2), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cimg)
        ox = pad - bbox[0]
        oy = pad - bbox[1]
        cd.text((ox + 2, oy + 2), ch, font=font, fill=shadow_col)
        cd.text((ox, oy), ch, font=font, fill=col)
        if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
            cimg = cimg.resize((max(1, int(cimg.width * sx)),
                                max(1, int(cimg.height * sy))),
                               Image.BILINEAR)
        canvas.alpha_composite(cimg,
                               (int(c_x - pad + (cimg.width - cw * sx) / 2),
                                int(c_y - pad + dy)))


def draw_lyrics(canvas, cx, cy, lyrics, char_times_map, cur_sec,
                font_cur, font_other, visible_lines=5, line_gap=1.7,
                bounce_scale=1.35, bounce_dur=0.18,
                scroll_threshold=0.85, scroll_ease="smoothstep",
                align="center", layout="stack", arrange="h",
                stagger=60, max_w=None, anim="bounce", ease_out=False,
                star_squash=0.72, star_turn=0.0, star_flight=0.16,
                star_flight_ratio=0.30, star_r=11,
                star_color=STAR_DEFAULT_COLOR,
                star_fade_in=1.5, star_fade_out=3.0,
                strokes=None, style=None, total_sec=0.0):
    if not lyrics:
        return
    times = [t for t, _ in lyrics]
    n = len(lyrics)

    lo, hi = 0, n - 1
    idx = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if times[mid] <= cur_sec:
            idx = mid
            lo = mid + 1
        else:
            hi = mid - 1

    line_h = int(font_cur.size * line_gap)
    total_h = line_h * visible_lines
    y_start = cy - total_h // 2

    # ---- 上滑过渡 ----
    scroll_offset = 0
    if layout == "stack" and 0 <= idx < n - 1:
        t_now = times[idx]
        t_next = times[idx + 1]
        span = max(t_next - t_now, 1e-3)
        frac = (cur_sec - t_now) / span
        if frac > scroll_threshold:
            p = (frac - scroll_threshold) / max(1.0 - scroll_threshold, 1e-3)
            p = max(0.0, min(1.0, p))
            if scroll_ease == "smoothstep":
                p = p * p * (3 - 2 * p)
            elif scroll_ease == "smootherstep":
                p = p * p * p * (p * (p * 6 - 15) + 10)
            elif scroll_ease == "easeout":
                p = 1 - (1 - p) ** 3
            scroll_offset = -int(p * line_h)

    # ---- 错开量 ----
    def stagger_dx(i):
        if arrange != "h-stagger":
            return 0
        return stagger if (i % 2 == 0) else -stagger

    def stagger_dy(i):
        if arrange != "v-stagger":
            return 0
        return stagger if (i % 2 == 0) else -stagger

    # ---- 当前句折多行时的纵向避让：把上下紧邻句各推开溢出量的一半 ----
    h_ov = 0.0
    if arrange in ("h", "h-stagger") and 0 <= idx < n and max_w:
        rows_cur = len(wrap_text_h(font_cur, lyrics[idx][1], max_w))
        if rows_cur > 1:
            lh_cur = font_cur.size * 1.3
            pad_cur = font_cur.size * 0.9
            h_cur = lh_cur * rows_cur + pad_cur * 2
            h_ov = max(0.0, (h_cur - line_h) / 2.0)

    for slot in range(visible_lines):
        offset = slot - (visible_lines // 2)
        i = idx + offset
        if i < 0 or i >= n:
            continue

        y = y_start + slot * line_h + scroll_offset + stagger_dy(i)
        if arrange in ("h", "h-stagger"):
            if i < idx:
                y -= int(h_ov)
            elif i > idx:
                y += int(h_ov)
        x = cx + stagger_dx(i)
        text = lyrics[i][1]

        is_current = (i == idx)

        if arrange == "h":
            if is_current and i in char_times_map:
                draw_current_h(canvas, x, y, text, font_cur,
                               char_times_map[i], cur_sec,
                               COL_NOW_BASE, COL_NOW_HL, COL_SHADOW,
                               bounce_scale, bounce_dur, align, max_w,
                               anim=anim, ease_out=ease_out,
                               star_squash=star_squash, star_turn=star_turn,
                               star_flight=star_flight,
                               star_flight_ratio=star_flight_ratio,
                               star_r=star_r, star_color=star_color,
                               star_fade_in=star_fade_in,
                               star_fade_out=star_fade_out,
                               strokes=strokes, style=style, total_sec=total_sec)
            else:
                col = COL_PAST if i < idx else COL_FUTURE
                draw_line_h(canvas, x, y, text, font_other,
                            col, COL_SHADOW, align, max_w)
        elif arrange == "h-stagger":
            if is_current and i in char_times_map:
                draw_current_h(canvas, x, y, text, font_cur,
                               char_times_map[i], cur_sec,
                               COL_NOW_BASE, COL_NOW_HL, COL_SHADOW,
                               bounce_scale, bounce_dur, align, max_w,
                               anim=anim, ease_out=ease_out,
                               star_squash=star_squash, star_turn=star_turn,
                               star_flight=star_flight,
                               star_flight_ratio=star_flight_ratio,
                               star_r=star_r, star_color=star_color,
                               star_fade_in=star_fade_in,
                               star_fade_out=star_fade_out,
                               strokes=strokes, style=style, total_sec=total_sec)
            else:
                col = COL_PAST if i < idx else COL_FUTURE
                draw_line_h(canvas, x, y, text, font_other,
                            col, COL_SHADOW, align, max_w)
        elif arrange == "v":
            if is_current and i in char_times_map:
                draw_current_v(canvas, x, y, text, font_cur,
                               char_times_map[i], cur_sec,
                               COL_NOW_BASE, COL_NOW_HL, COL_SHADOW,
                               bounce_scale, bounce_dur, align)
            else:
                col = COL_PAST if i < idx else COL_FUTURE
                draw_line_v(canvas, x, y, text, font_other,
                            col, COL_SHADOW, align)
        elif arrange == "v-stagger":
            if is_current and i in char_times_map:
                draw_current_v(canvas, x, y, text, font_cur,
                               char_times_map[i], cur_sec,
                               COL_NOW_BASE, COL_NOW_HL, COL_SHADOW,
                               bounce_scale, bounce_dur, align)
            else:
                col = COL_PAST if i < idx else COL_FUTURE
                draw_line_v(canvas, x, y, text, font_other,
                            col, COL_SHADOW, align)


def render(lyrics, char_times_map, total_sec, cfg, out_path):
    W = cfg["width"] // 2 * 2
    H = cfg["height"] // 2 * 2
    fps = cfg["fps"]
    ratio = cfg.get("width_ratio", 0.8)
    # 可用宽度占视频宽度的比例，限制在 70%~100%，不按很小的固定值折行
    ratio = min(1.0, max(0.7, float(ratio)))
    max_w = int(W * ratio)
    n_frames = max(1, int(math.ceil(total_sec * fps)))
    font_cur = load_font(cfg["font"], cfg["font_size_cur"])
    font_other = load_font(cfg["font"], cfg["font_size_other"])

    # 无歌词报错模式：等宽红字，字号自适应到整行不超出可用宽度
    fatal = bool(cfg.get("fatal_error", False))
    mono_font = None
    if fatal:
        avail_w = int(W * 0.9)
        mono_size = max(16, int(H * 0.045))
        mono_font = load_mono_font(mono_size)
        while mono_size > 12:
            bb = mono_font.getbbox(FATAL_TEXT)
            if bb[2] - bb[0] <= avail_w:
                break
            mono_size -= 2
            mono_font = load_mono_font(mono_size)

    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-i", cfg["input"],
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    report = max(1, n_frames // 100)
    try:
        for i in range(n_frames):
            base = Image.new("RGB", (W, H), BG)
            canvas = base.convert("RGBA")
            cur_sec = i / float(fps)
            if fatal:
                d = ImageDraw.Draw(canvas)
                bb = mono_font.getbbox(FATAL_TEXT)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                tx = (W - tw) // 2 - bb[0]
                ty = (H - th) // 2 - bb[1]
                d.text((tx, ty), FATAL_TEXT, font=mono_font, fill=COL_FATAL)
            else:
                draw_lyrics(canvas, W // 2, int(H * cfg["y_ratio"]),
                            lyrics, char_times_map, cur_sec,
                            font_cur, font_other,
                            visible_lines=cfg["visible_lines"],
                            line_gap=cfg["line_gap"],
                            bounce_scale=cfg["bounce_scale"],
                            bounce_dur=cfg["bounce_dur"],
                            scroll_threshold=cfg["scroll_threshold"],
                            scroll_ease=cfg["scroll_ease"],
                            align=cfg["align"],
                            layout=cfg["layout"],
                            arrange=cfg["arrange"],
                            stagger=cfg["stagger"],
                            max_w=max_w,
                            anim=cfg.get("anim", "bounce"),
                            ease_out=cfg.get("ease_out", False),
                            star_squash=cfg.get("star_squash", 0.72),
                            star_turn=cfg.get("star_turn", 0.0),
                            star_flight=cfg.get("star_flight", 0.16),
                            star_flight_ratio=cfg.get("star_flight_ratio", 0.30),
                            star_r=cfg.get("star_r", 11),
                            star_color=cfg.get("star_color", STAR_DEFAULT_COLOR),
                            star_fade_in=cfg.get("star_fade_in", 1.5),
                            star_fade_out=cfg.get("star_fade_out", 3.0),
                            strokes=cfg.get("strokes"),
                            style=cfg.get("text_style"),
                            effects=cfg.get("text_effects"),
                            total_sec=total_sec)
            proc.stdin.write(canvas.convert("RGB").tobytes("raw", "RGB"))
            if i % report == 0:
                print(f"\r渲染中… {i * 100 // n_frames:3d}%",
                      end="", file=sys.stderr, flush=True)
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait()
    print("\r渲染完成 ✔", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="歌词显示（AI 对齐 + 全排版）")
    ap.add_argument("input", help="输入音频文件（mp3 / wav / flac / m4a …）")
    ap.add_argument("-o", "--output", default=None, help="输出视频文件")
    ap.add_argument("--fps", type=int, default=30, help="视频帧率")
    ap.add_argument("--width", type=int, default=720, help="画面宽度（px）")
    ap.add_argument("--height", type=int, default=1280, help="画面高度（px）")
    ap.add_argument("--model", default="base",
                    help="whisper 模型: tiny / base / small / medium")
    ap.add_argument("--lang", default="zh", help="语言代码")
    ap.add_argument("--auto-vocals", dest="auto_vocals",
                    action="store_true", help="Demucs 分离人声后再对齐")
    ap.add_argument("--cache-dir", default=".vocals_cache", help="人声分离中间结果缓存目录")
    ap.add_argument("--vocals", default=None, help="直接指定已分离好的人声音频文件（跳过分离）")
    ap.add_argument("--lrc", default=None,
                    help="手动指定 .lrc 文件路径")
    ap.add_argument("--bounce-by", choices=["char", "word"], default="char",
                    help="高亮/弹跳粒度：char=逐字母跳动（默认）；word=整词同步变色与弹跳")
    ap.add_argument("-m", "--editor", action="store_true",
                    help="打开终端歌词/节拍编辑器（鼠标选词、空格词级打点），打点表保存后退出")
    ap.add_argument("--marks", default=None,
                    help="词级打点表路径（默认与音频同名 .words.json）")
    ap.add_argument("--anim", choices=["bounce", "star"], default="bounce",
                    help="跳动动画：bounce=常规弹跳（默认）；star=酷狗式星星弹跳+字形下压")
    ap.add_argument("--star-ease-out", dest="star_ease_out", action="store_true",
                    help="星星模式：字被砸下后慢速回弹（缓动出点 ease-out）")
    ap.add_argument("--star-squash", type=float, default=0.72,
                    help="星星模式下压程度：当前词被压到的最低纵向缩放 0.3~1.0，越小越扁（默认 0.72）")
    ap.add_argument("--star-turn", type=float, default=0.0,
                    help="星星每词旋转角度（度，默认 0=不转、朝向固定；>0 时随词时长旋转，建议 72 倍数）")
    ap.add_argument("--star-flight-ratio", type=float, default=0.30,
                    help="词间平滑跟随过渡占当前词时长比例（默认 0.30），词越长过渡越从容；下限见 --star-flight")
    ap.add_argument("--star-flight", type=float, default=0.16,
                    help="跟随过渡时长下限（秒，默认 0.16），避免超短词瞬间跳位")
    ap.add_argument("--star-size", type=float, default=11.0,
                    help="星星半径（px，默认 11）")
    ap.add_argument("--star-color", default=None,
                    help="星星颜色：#RRGGBB 或 r,g,b（默认官方亮蓝；预设：亮蓝/金黄/粉红/嫩绿/纯白）")
    ap.add_argument("--star-fade-in", type=float, default=1.5,
                    help="星星开头淡入时长（秒，默认 1.5；仅星星，文字不透明）")
    ap.add_argument("--star-fade-out", type=float, default=3.0,
                    help="星星结尾淡出时长（秒，默认 3.0，距唱完该时长整体淡出）")
    ap.add_argument("--font", default=None, help="中文字体路径")
    ap.add_argument("--font-size-cur", type=int, default=52, help="当前高亮行字号（px）")
    ap.add_argument("--font-size-other", type=int, default=36, help="其它行字号（px）")
    ap.add_argument("--visible-lines", type=int, default=5, help="屏幕同时显示的歌词行数")
    ap.add_argument("--line-gap", type=float, default=1.7, help="行间距倍数（相对行高）")
    ap.add_argument("--y-ratio", type=float, default=0.5, help="歌词整体纵向位置 0~1")
    ap.add_argument("--bounce-scale", type=float, default=1.35, help="当前行弹跳放大倍数")
    ap.add_argument("--bounce-dur", type=float, default=0.18, help="弹跳动画时长（秒）")
    ap.add_argument("--scroll-threshold", type=float, default=0.85, help="触发滚动的进度阈值 0~1")
    ap.add_argument("--scroll-ease", default="smoothstep",
                    choices=["linear", "smoothstep", "smootherstep", "easeout"],
                    help="滚动缓动曲线")
    ap.add_argument("--align", default="center",
                    choices=["left", "center", "right"],
                    help="水平对齐（或竖排时的顶/中/底对齐）")
    ap.add_argument("--layout", default="stack",
                    choices=["stack", "scroll"],
                    help="stack=上滑过渡；scroll=硬切")
    ap.add_argument("--arrange", default="h",
                    choices=["h", "v", "h-stagger", "v-stagger"],
                    help="排列方式：h=横排；v=竖排；h-stagger=横排错开；v-stagger=竖排错开")
    ap.add_argument("--stagger", type=int, default=60,
                    help="错开模式下的像素偏移量")
    ap.add_argument("--width-ratio", type=float, default=0.8,
                    help="横排可用宽度占视频宽度的比例（0.7~1.0），默认 0.8；"
                         "超出该宽度的句子自动折行")
    a = ap.parse_args()

    if not FFMPEG:
        raise bsod.CriticalSoftwareNotFoundError("未找到 ffmpeg")
    out_path = a.output
    if out_path is None:
        base = os.path.splitext(os.path.basename(a.input))[0]
        out_path = base + "_lyrics_ai.mp4"

    print("[1/4] 读取音频", file=sys.stderr)
    data, sr = load_audio(a.input)
    total_sec = len(data) / sr
    print(f"      {sr} Hz, {data.shape[1]}ch, {total_sec:.2f}s",
          file=sys.stderr)

    print("[2/4] 读取歌词", file=sys.stderr)
    lyrics = load_lyrics(a.input, a.lrc)
    no_lyrics = len(lyrics) == 0
    if no_lyrics:
        print("      未读取到歌词：画面将以等宽红字报错提示", file=sys.stderr)
    else:
        for t, txt in lyrics[:3]:
            print(f"      [{t:6.2f}s] {txt}", file=sys.stderr)

    marks_path = marks_path_for(a.input, a.marks)
    marks = load_marks(marks_path)

    # -m：进入终端歌词/节拍编辑器，打点保存后退出，不渲染视频
    if a.editor:
        if no_lyrics:
            raise SystemExit("无歌词，无法打开编辑器")
        import LyricsEditor
        LyricsEditor.run_editor(a.input, lyrics, marks_path,
                                marks=marks, anim=a.anim,
                                ease_out=a.star_ease_out, lang=a.lang,
                                total_sec=total_sec, model=a.model,
                                fps=a.fps)
        return

    char_times_map = {}
    if not no_lyrics:
        has_marks = bool(marks) and any(
            w.get("t") is not None
            for line in marks.get("lines", [])
            for w in line.get("words", []))
        if has_marks:
            char_times_map = marks_to_char_times(lyrics, marks)
            print("      使用手动词级打点表", file=sys.stderr)
        else:
            align_path = a.input
            if a.vocals and os.path.isfile(a.vocals):
                align_path = a.vocals
                print(f"      人声轨: {a.vocals}", file=sys.stderr)
            elif a.auto_vocals:
                vp = find_or_create_vocals(a.input, a.cache_dir)
                if vp:
                    align_path = vp
                    print(f"      使用人声: {vp}", file=sys.stderr)
                else:
                    print("      分离失败，退回原曲", file=sys.stderr)

            print("[3/4] AI 逐字对齐", file=sys.stderr)
            print(f"      跳动粒度: {'整词同步' if a.bounce_by == 'word' else '逐字母'}",
                  file=sys.stderr)
            char_times = align_words_with_whisper(align_path, lyrics,
                                                  a.model, a.lang,
                                                  unit=a.bounce_by)

            if char_times:
                pos = 0
                for i, (t, txt) in enumerate(lyrics):
                    n = len(txt)
                    row = char_times[pos:pos + n]
                    if a.bounce_by == "word":
                        row = collapse_to_words(txt, row)
                    char_times_map[i] = row
                    pos += n
                print(f"      对齐 {len(char_times)} 个字", file=sys.stderr)
            else:
                for i, (t, txt) in enumerate(lyrics):
                    t_end = lyrics[i + 1][0] if i + 1 < len(lyrics) else t + 4.0
                    n = len(txt)
                    step = (t_end - t) / max(n, 1)
                    char_times_map[i] = [(txt[k], t + k * step, t + (k + 1) * step)
                                         for k in range(n)]
                print("      使用均匀分配（无 AI 时间戳）", file=sys.stderr)
    else:
        print("[3/4] 跳过 AI 对齐（无歌词）", file=sys.stderr)

    cfg = dict(
        input=a.input, fps=a.fps, width=a.width, height=a.height,
        font=a.font,
        font_size_cur=a.font_size_cur,
        font_size_other=a.font_size_other,
        visible_lines=a.visible_lines,
        line_gap=a.line_gap,
        y_ratio=a.y_ratio,
        bounce_scale=a.bounce_scale,
        bounce_dur=a.bounce_dur,
        scroll_threshold=a.scroll_threshold,
        scroll_ease=a.scroll_ease,
        align=a.align,
        layout=a.layout,
        arrange=a.arrange,
        stagger=a.stagger,
        width_ratio=a.width_ratio,
        anim=a.anim, ease_out=a.star_ease_out,
        star_squash=a.star_squash, star_turn=a.star_turn,
        star_flight=a.star_flight, star_flight_ratio=a.star_flight_ratio,
        star_r=a.star_size,
        star_color=parse_color(a.star_color) if a.star_color else STAR_DEFAULT_COLOR,
        star_fade_in=a.star_fade_in, star_fade_out=a.star_fade_out,
        strokes=[],
        text_style=parse_style(None),
        text_effects=parse_effects(None),
        fatal_error=no_lyrics,
    )

    # 打点表顶层 / star 段覆盖命令行默认值（编辑器 TUI 调好的参数随表保存）
    if marks:
        cfg["anim"] = marks.get("anim", cfg["anim"])
        cfg["ease_out"] = bool(marks.get("ease_out", cfg["ease_out"]))
        st = marks.get("star") or {}
        for mk, ck in (("squash", "star_squash"), ("turn", "star_turn"),
                       ("flight", "star_flight"), ("flight_ratio", "star_flight_ratio"),
                       ("r", "star_r"), ("fade_in", "star_fade_in"),
                       ("fade_out", "star_fade_out")):
            if mk in st:
                cfg[ck] = st[mk]
        if "color" in st:
            cfg["star_color"] = parse_color(st["color"])
        if "strokes" in marks:
            cfg["strokes"] = parse_strokes(marks["strokes"])
        if "text_style" in marks:
            cfg["text_style"] = parse_style(marks["text_style"])
        if "text_effects" in marks:
            cfg["text_effects"] = parse_effects(marks["text_effects"])
        if "layout" in marks:
            ld = parse_layout(marks["layout"],
                              {"align": cfg["align"], "arrange": cfg["arrange"],
                               "line_gap": cfg["line_gap"]})
            cfg["align"], cfg["arrange"], cfg["line_gap"] = (
                ld["align"], ld["arrange"], ld["line_gap"])

    print(f"[4/4] 渲染 {int(total_sec * a.fps)} 帧 → {out_path}",
          file=sys.stderr)
    render(lyrics, char_times_map, total_sec, cfg, out_path)
    print(f"输出: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    import bsod
    bsod.install()
    bsod.guard(main)
