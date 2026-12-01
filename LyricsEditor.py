#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LyricsEditor.py —— 终端歌词/节拍编辑器（curses，鼠标 + 键盘）

- 线框图显示歌词，鼠标点击选词 / 选行
- 空格：按当前播放进度给当前词打点（保留原有打点，不清空）
- 时间线面板：每条可见歌词句一轨，句内词画彩色方块（入点→出点），
  按行循环配色，当前词加粗高亮；红色竖条为播放指示器
- 底部按钮条可鼠标点击，也保留对应快捷键：
  - ``a`` / ``p`` 播放/暂停歌词预演
  - `,` 上一个点 `.` 下一个点（跳到最近已打点词并定位）
  - `[` 后退一帧 `]` 前进一帧（按 fps 刮擦 seek）
  - 空格 / `＋` 当前词打点；`d` / `－` 删除当前词打点
  - `I` 入点修剪：当前词入点剪到播放头；`O` 出点修剪：当前词出点剪到播放头
  - `i` AI 自动分析：调用 Whisper 对齐，只在时间轴上生成词级打点，不渲染视频
  - `m` 动画 bounce/star；`e` 星星缓动出点
  - `c` 颜色 `t` 旋转 `=/-` 大小 `1/2` 下压 `3/4` 过渡
    `5/6` 淡入 `7/8` 淡出
  - `Ctrl+B` 粗体、`Ctrl+I` 斜体、`Ctrl+U` 下划线（按钮上标 `^B/^I/^U`；
    终端里 `Ctrl+I` 与 Tab 同码，按 Tab 也会触发斜体）
  - 线框区右下角 `↘` 打开字体对话框：「字体属性」(粗/斜/下划/删除线/字体颜色 Aa)
    与「文本效果」(阴影/映像倒影/发光) 双标签；`f` 描边/发光多层子页面；
    `l` 排版设置（对齐/排列/行距）
- ``s`` 保存打点表并退出；``q`` 放弃退出

由 ``LyricsDisplayAI.py -m`` 调用，也可独立运行：
    python3 LyricsEditor.py 音频.mp3 [--lrc 歌词.lrc] [--marks 表.json]
"""

import argparse
import curses
import os
import subprocess
import sys
import time

from LyricsDisplayAI import (split_words, save_marks, load_marks,
                             marks_path_for, load_lyrics,
                             STAR_COLOR_PRESETS, STAR_DEFAULT_COLOR,
                             parse_color, align_words_with_whisper,
                             collapse_to_words, LAYOUT_ALIGNS,
                             LAYOUT_ARRANGES)

# 样式快捷键：Ctrl+B / Ctrl+I / Ctrl+U（curses 控制码）
# 注意：Ctrl+I 在终端与 Tab 同为 ASCII 9，无法区分；按 Tab 也会触发斜体。
CTRL_B = ord("B") & 0x1F   # 2
CTRL_I = ord("I") & 0x1F   # 9（= Tab）
CTRL_U = ord("U") & 0x1F   # 21


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(x))) for x in rgb)


# 星星参数默认值（与 LyricsDisplayAI 命令行默认一致）
def _default_star():
    return {
        "squash": 0.72, "turn": 0.0, "flight": 0.16,
        "flight_ratio": 0.30, "r": 11,
        "color": _hex(STAR_DEFAULT_COLOR),
        "fade_in": 1.5, "fade_out": 3.0,
    }


# 描边/发光层宽度范围（px）
_STROKE_W_MIN, _STROKE_W_MAX = 1, 10

# 描边位置：outer 外侧 ] / center 居中 / inner 内侧 [
_STROKE_POS = ["outer", "center", "inner"]
_POS_LABEL = {"outer": "]", "center": "中", "inner": "["}


def _default_stroke():
    return {"type": "stroke", "color": "#ff0000", "width": 3,
            "position": "outer"}


def _norm_stroke(item):
    """归一化单层描边/发光；非法项回退默认。"""
    if not isinstance(item, dict):
        return _default_stroke()
    typ = item.get("type", "stroke")
    if typ not in ("stroke", "glow"):
        typ = "stroke"
    pos = item.get("position", "outer")
    if pos not in _STROKE_POS:
        pos = "outer"
    col = _hex(parse_color(item.get("color")))
    try:
        w = float(item.get("width", 3))
    except (TypeError, ValueError):
        w = 3.0
    w = max(_STROKE_W_MIN, min(_STROKE_W_MAX, w))
    return {"type": typ, "color": col, "width": w, "position": pos}


def _norm_strokes(raw):
    return [_norm_stroke(x) for x in (raw or [])]


def _default_style():
    return {"bold": False, "italic": False, "underline": False,
            "strike": False, "color": None}


def _norm_style(raw):
    d = _default_style()
    if isinstance(raw, dict):
        for k in ("bold", "italic", "underline", "strike"):
            if k in raw:
                d[k] = bool(raw[k])
        if raw.get("color"):
            d["color"] = _valid_hex(raw["color"])
    return d


def _default_effects():
    return {
        "shadow": {"on": False, "color": "#000000", "distance": 4.0,
                   "blur": 3.0, "opacity": 128},
        "reflection": {"on": False, "opacity": 80, "distance": 6.0,
                       "scale": 0.5},
        "glow": {"on": False, "color": "#ffffff", "size": 4.0,
                 "opacity": 120},
    }


def _clamp(v, lo, hi, default):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def _norm_effects(raw):
    d = _default_effects()
    if not isinstance(raw, dict):
        return d
    s = raw.get("shadow")
    if isinstance(s, dict):
        d["shadow"]["on"] = bool(s.get("on", False))
        if _valid_hex(s.get("color")):
            d["shadow"]["color"] = _valid_hex(s["color"])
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
        if _valid_hex(g.get("color")):
            d["glow"]["color"] = _valid_hex(g["color"])
        d["glow"]["size"] = _clamp(g.get("size"), 0, 20, 4.0)
        d["glow"]["opacity"] = int(_clamp(g.get("opacity"), 0, 255, 120))
    return d


def _default_layout():
    return {"align": "center", "arrange": "h", "line_gap": 1.7}


def _norm_layout(raw):
    d = _default_layout()
    if not isinstance(raw, dict):
        return d
    if raw.get("align") in LAYOUT_ALIGNS:
        d["align"] = raw["align"]
    if raw.get("arrange") in LAYOUT_ARRANGES:
        d["arrange"] = raw["arrange"]
    try:
        g = float(raw.get("line_gap"))
        d["line_gap"] = max(0.8, min(3.0, g))
    except (TypeError, ValueError):
        pass
    return d


def _valid_hex(s):
    """校验 #RRGGBB / RRGGBB，返回小写 #rrggbb；非法返回 None。"""
    if not s:
        return None
    s = s.strip().lstrip("#")
    if len(s) == 6:
        try:
            int(s, 16)
            return "#" + s.lower()
        except ValueError:
            return None
    return None


def _valid_hex_list(text):
    """从文本提取全部 #RRGGBB / RRGGBB，返回合法小写 hex 列表。"""
    import re
    out = []
    for m in re.findall(r"#?[0-9a-fA-F]{6}", str(text)):
        v = _valid_hex(m)
        if v:
            out.append(v)
    return out


# 现有 curses 颜色对编号 → 基础 RGB（与 init_pair 一致）
_PAIR_RGB = {
    1: (255, 0, 0), 2: (255, 255, 0), 3: (0, 255, 255),
    4: (255, 255, 255), 5: (0, 255, 0), 6: (255, 0, 255),
    7: (0, 0, 255), 8: (255, 255, 0),
}


def _hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _hex_to_pair(h):
    """把 #rrggbb 映射到现有最接近的 curses 颜色对编号；近黑回退白色对。"""
    rgb = _hex_rgb(h)
    if sum(rgb) < 60:
        return 4
    best, bd = 4, 1e18
    for p, c in _PAIR_RGB.items():
        d = sum((a - b) ** 2 for a, b in zip(rgb, c))
        if d < bd:
            bd, best = d, p
    return best


# 旋转角度档位：0=不转，其余为 72° 五重对称倍数
_TURN_STEPS = [0, 72, 144, 216, 288, 360]


def _fmt_t(t):
    if t is None:
        return "--:--.-"
    m = int(t // 60)
    s = t - m * 60
    return f"{m:02d}:{s:04.1f}"


def _disp_w(ch):
    """粗略显示宽度：CJK 及全角算 2 列，其余 1 列。"""
    return 2 if ord(ch) > 0x2E7F else 1


def _text_w(text):
    return sum(_disp_w(c) for c in text)


class Player:
    """ffplay 后台播放跟随；无可用后端 / 无声卡时退化为静音时钟。"""

    def __init__(self, audio_path, total_sec):
        self.audio = audio_path
        self.total = max(total_sec, 1e-3)
        self.proc = None
        self.playing = False
        self.base = 0.0
        self.start_wall = 0.0

    @staticmethod
    def _has_ffplay():
        return subprocess.run(["which", "ffplay"], capture_output=True
                              ).returncode == 0

    def cur_sec(self):
        if self.playing:
            return min(self.total,
                       self.base + (time.monotonic() - self.start_wall))
        return self.base

    def play(self):
        if self.playing:
            return
        if self._has_ffplay():
            try:
                self.proc = subprocess.Popen(
                    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                     "-ss", f"{self.base:.3f}", self.audio],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                self.proc = None
        else:
            self.proc = None
        self.start_wall = time.monotonic()
        self.playing = True

    def pause(self):
        if not self.playing:
            return
        self.base = self.cur_sec()
        self.playing = False
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1)
            except Exception:
                pass
            self.proc = None

    def seek(self, t):
        was = self.playing
        self.pause()
        self.base = max(0.0, min(self.total, t))
        if was:
            self.play()

    def stop(self):
        self.pause()
        self.base = 0.0


def _build_lines(lyrics, marks):
    """把 LRC 行拆成词级状态；已有打点保留，未打点词 t=None。"""
    lines = []
    mlines = marks.get("lines", []) if marks else []
    for i, (t, txt) in enumerate(lyrics):
        words = split_words(txt)
        mline = mlines[i] if i < len(mlines) else None
        mwords = mline.get("words", []) if mline else []
        wlist = []
        for wi, (w, _, _) in enumerate(words):
            wt = None
            if wi < len(mwords) and mwords[wi].get("t") is not None:
                try:
                    wt = float(mwords[wi]["t"])
                except (TypeError, ValueError):
                    wt = None
            we = None
            if wi < len(mwords) and mwords[wi].get("e") is not None:
                try:
                    we = float(mwords[wi]["e"])
                except (TypeError, ValueError):
                    we = None
            wlist.append({"w": w, "t": wt, "e": we})
        lines.append({"text": txt, "words": wlist, "start": t})
    return lines


def _word_col_spans(text, words, left, max_w):
    """返回每个词在屏幕上的 (col_start, col_end)，按左对齐排布。"""
    spans = []
    col = left
    for w, a, b in words:
        ww = _text_w(w)
        spans.append((col, col + ww))
        col += ww + 1  # 词间空格
    return spans


def _draw_box(stdscr, top, bottom, left, right):
    for y in range(top, bottom + 1):
        stdscr.addch(y, left, curses.ACS_VLINE)
        stdscr.addch(y, right, curses.ACS_VLINE)
    for x in range(left, right + 1):
        stdscr.addch(top, x, curses.ACS_HLINE)
        stdscr.addch(bottom, x, curses.ACS_HLINE)
    stdscr.addch(top, left, curses.ACS_ULCORNER)
    stdscr.addch(top, right, curses.ACS_URCORNER)
    stdscr.addch(bottom, left, curses.ACS_LLCORNER)
    stdscr.addch(bottom, right, curses.ACS_LRCORNER)


def _font_page(stdscr, style, effects, layout):
    """Word 风格字体对话框：标签0 字体属性(粗/斜/下划/删除线/颜色)，
    标签1 文本效果(阴影/映像倒影/发光)，标签2 Markdown 源码视图。
    就地修改 style/effects/layout，返回是否改动。"""
    curses.curs_set(1)
    tab = 0
    sel = 0
    msg = ""
    hits = []
    live_md = False

    preset_hex = ["#%02x%02x%02x" % rgb for _, rgb in STAR_COLOR_PRESETS]
    prop_rows = [("bold", "粗体"), ("italic", "斜体"),
                 ("underline", "下划线"), ("strike", "删除线"),
                 ("color", "字体颜色(Aa)")]
    eff_rows = [
        ("shadow", "on", "阴影", "bool", 0, 0, 1),
        ("shadow", "distance", "阴影 距离", "num", 0, 30, 1),
        ("shadow", "blur", "阴影 模糊", "num", 0, 20, 1),
        ("shadow", "opacity", "阴影 不透明", "num", 0, 255, 10),
        ("shadow", "color", "阴影 颜色", "color", 0, 0, 1),
        ("reflection", "on", "映像(倒影)", "bool", 0, 0, 1),
        ("reflection", "opacity", "映像 不透明", "num", 0, 255, 10),
        ("reflection", "distance", "映像 距离", "num", 0, 40, 1),
        ("reflection", "scale", "映像 缩放", "num", 0.1, 1.0, 0.1),
        ("glow", "on", "发光", "bool", 0, 0, 1),
        ("glow", "size", "发光 大小", "num", 0, 20, 1),
        ("glow", "opacity", "发光 不透明", "num", 0, 255, 10),
        ("glow", "color", "发光 颜色", "color", 0, 0, 1),
    ]

    def rows():
        return prop_rows if tab == 0 else eff_rows

    def _cycle(seq, cur):
        i = seq.index(cur) if cur in seq else -1
        return seq[(i + 1) % len(seq)]

    def prop_label(key, name):
        if key == "color":
            return f"{name} {style['color'] or '默认'}"
        return f"{name} {'●' if style[key] else '○'}"

    def eff_label(g, k, name):
        e = effects[g]
        if k == "on":
            return f"{name} {'●开' if e['on'] else '○关'}"
        if k == "color":
            return f"{name} {e['color']}"
        if k == "scale":
            return f"{name} {e[k]:.1f}"
        return f"{name} {e[k]:g}"

    def activate(r):
        if tab == 0:
            key, name = prop_rows[r]
            if key == "color":
                style["color"] = _cycle([None] + preset_hex, style["color"])
            else:
                style[key] = not style[key]
        else:
            g, k, name, kind, lo, hi, step = eff_rows[r]
            if kind == "bool":
                effects[g]["on"] = not effects[g]["on"]
            elif kind == "color":
                effects[g]["color"] = _cycle(preset_hex, effects[g]["color"])
            else:
                effects[g][k] = round(
                    max(lo, min(hi, effects[g][k] + step)), 2)

    def adj_num(r, d):
        g, k, name, kind, lo, hi, step = eff_rows[r]
        if kind != "num":
            return
        effects[g][k] = round(
            max(lo, min(hi, effects[g][k] + step * d)), 2)

    align_lbl = {"left": "左", "center": "中", "right": "右"}
    arrange_lbl = {"h": "横排", "v": "竖排", "h-stagger": "横交错",
                   "v-stagger": "竖交错"}

    def md_source():
        L = ["# 字体属性 (text_style)",
             f"- 粗体: {'**粗体**' if style['bold'] else '粗体(关)'}",
             f"- 斜体: {'*斜体*' if style['italic'] else '斜体(关)'}",
             f"- 下划线: {'<u>下划线</u>' if style['underline'] else '下划线(关)'}",
             f"- 删除线: {'~~删除线~~' if style['strike'] else '删除线(关)'}",
             f"- 字体颜色: {style['color'] or '默认'}",
             "",
             "# 文本效果 (text_effects)"]
        sh = effects["shadow"]
        L.append(f"- 阴影: {'开' if sh['on'] else '关'} 距离{sh['distance']:g} "
                 f"模糊{sh['blur']:g} 不透明{sh['opacity']} {sh['color']}")
        rf = effects["reflection"]
        L.append(f"- 映像: {'开' if rf['on'] else '关'} 不透明{rf['opacity']} "
                 f"距离{rf['distance']:g} 缩放{rf['scale']:.1f}")
        gl = effects["glow"]
        L.append(f"- 发光: {'开' if gl['on'] else '关'} 大小{gl['size']:g} "
                 f"不透明{gl['opacity']} {gl['color']}")
        L += ["", "# 排版 (layout)",
              f"- 对齐: {align_lbl[layout['align']]}",
              f"- 排列: {arrange_lbl[layout['arrange']]}",
              f"- 行距: {layout['line_gap']:.2f}"]
        return L

    def parse_md(text):
        """从 Markdown 行内标记解析字体属性回写 style；返回是否改动。"""
        changed = False
        bold = "**" in text
        italic = "*" in text.replace("**", "")
        strike = "~~" in text
        underline = "<u>" in text
        for key, val in (("bold", bold), ("italic", italic),
                         ("strike", strike), ("underline", underline)):
            if style[key] != val:
                style[key] = val
                changed = True
        cols = [c for c in _valid_hex_list(text)]
        if cols:
            c = cols[-1]
            if style["color"] != c:
                style["color"] = c
                changed = True
        return changed

    def _md_plain_attr(line):
        """把一行 Markdown 拆成纯文本与 curses 预览属性（含颜色对映射）。"""
        bold = "**" in line
        underline = "<u>" in line
        plain = line.replace("**", "").replace("~~", "")
        plain = plain.replace("<u>", "").replace("</u>", "").replace("*", "")
        cols = _valid_hex_list(line)
        pair = _hex_to_pair(cols[-1]) if cols else 4
        attr = curses.color_pair(pair)
        if bold:
            attr |= curses.A_BOLD
        if underline:
            attr |= curses.A_UNDERLINE
        return plain, attr

    while True:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        hits.clear()
        tabs = ["字体属性", "文本效果", "Markdown"]
        tx = 2
        for ti, t in enumerate(tabs):
            lab = f"[{t}]"
            attr = curses.A_BOLD if ti == tab else curses.color_pair(3)
            stdscr.addstr(0, tx, lab, attr)
            hits.append(("tab", ti, 0, tx, tx + _text_w(lab)))
            tx += _text_w(lab) + 2
        stdscr.addstr(0, max(tx, w - 12), "Esc 返回", curses.color_pair(3))

        if tab == 2:
            md = md_source()
            for i, line in enumerate(md):
                y = 2 + i
                attr = curses.A_BOLD if line.startswith("#") else curses.color_pair(4)
                try:
                    stdscr.addstr(y, 2, line[:w - 3], attr)
                except curses.error:
                    pass
            chk_y = 2 + len(md) + 1
            chk_lab = ("[x] " if live_md else "[ ] ") + "实时 Markdown 渲染"
            chk_attr = curses.A_BOLD if sel == len(md) else curses.color_pair(4)
            try:
                stdscr.addstr(chk_y, 2, chk_lab, chk_attr)
            except curses.error:
                pass
            hits.append(("chk", len(md), chk_y, 2, 2 + _text_w(chk_lab)))
            if live_md:
                py = chk_y + 1
                try:
                    stdscr.addstr(py, 2, "── 实时预览 ──", curses.color_pair(3))
                except curses.error:
                    pass
                for line in md:
                    plain, attr = _md_plain_attr(line)
                    if not plain.strip():
                        continue
                    py += 1
                    try:
                        stdscr.addstr(py, 4, plain[:w - 5], attr)
                    except curses.error:
                        pass
            rws = md + ["__chk__"]
        else:
            rws = rows()
            for i, item in enumerate(rws):
                y = 2 + i
                if tab == 0:
                    key, name = item
                    txt = prop_label(key, name)
                else:
                    g, k, name = item[0], item[1], item[2]
                    txt = eff_label(g, k, name)
                attr = curses.A_BOLD if i == sel else curses.color_pair(4)
                stdscr.addstr(y, 2, txt, attr)
                hits.append(("row", i, y, 2, 2 + _text_w(txt)))

        if tab == 2:
            tip = "Markdown 源码：**粗** *斜* ~~删~~ <u>下划</u> #颜色  ↓ 到复选框回车开启实时渲染  Tab 切标签  Esc 返回"
        else:
            tip = "Tab/←→ 切换标签  ↑↓ 选择  回车/点击 切换  Esc 返回"
        stdscr.addstr(h - 2, 2, (msg or tip)[:w - 3], curses.color_pair(3))
        stdscr.refresh()

        ch = stdscr.getch()
        msg = ""

        if ch == curses.KEY_MOUSE:
            try:
                _id, mx, my, _bz, _bs = curses.getmouse()
            except curses.error:
                continue
            hit = None
            for zone, a, ry, x0, x1 in hits:
                if ry == my and x0 <= mx < x1:
                    hit = (zone, a, ry)
                    break
            if hit is None:
                continue
            zone, a, ry = hit
            if zone == "tab":
                tab = a
                sel = 0
                continue
            if zone == "chk":
                live_md = not live_md
                continue
            sel = a
            activate(sel)
            continue

        if ch == 27:
            return True
        if ch == 9:  # Tab 循环切换标签
            tab = (tab + 1) % 3
            sel = 0
        elif ch == curses.KEY_LEFT:
            if tab == 1:
                adj_num(sel, -1)
            else:
                tab = (tab - 1) % 3
                sel = 0
        elif ch == curses.KEY_RIGHT:
            if tab == 1:
                adj_num(sel, +1)
            else:
                tab = (tab + 1) % 3
                sel = 0
        elif ch == curses.KEY_UP:
            sel = (sel - 1) % len(rws)
        elif ch == curses.KEY_DOWN:
            sel = (sel + 1) % len(rws)
        elif ch in (10, 13):
            if tab == 2:
                if sel == len(md_source()):
                    live_md = not live_md
                elif parse_md("\n".join(md_source())):
                    msg = "已按 Markdown 标记解析回灌"
            else:
                activate(sel)
        elif ch == curses.KEY_RESIZE:
            continue


def _layout_page(stdscr, layout):
    """歌词线框区对应的排版设置子页面；就地修改 layout，返回是否改动。"""
    curses.curs_set(1)
    sel = 0
    msg = ""
    rows = ["align", "arrange", "gap"]
    align_lbl = {"left": "左", "center": "中", "right": "右"}
    arrange_lbl = {"h": "横排", "v": "竖排",
                   "h-stagger": "横交错", "v-stagger": "竖交错"}
    hits = []

    def cycle(key, choices):
        idx = choices.index(layout[key]) if layout[key] in choices else 0
        layout[key] = choices[(idx + 1) % len(choices)]

    def adj_gap(d):
        layout["line_gap"] = round(max(0.8, min(3.0, layout["line_gap"] + d)), 2)

    def activate(row):
        if row == 0:
            cycle("align", LAYOUT_ALIGNS)
        elif row == 1:
            cycle("arrange", LAYOUT_ARRANGES)
        else:
            adj_gap(0.1)

    while True:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        hits.clear()
        stdscr.addstr(0, 0, "文本排版设置（歌词线框区）  Esc 返回", curses.A_BOLD)

        labels = [
            f"对齐: {align_lbl[layout['align']]}",
            f"排列: {arrange_lbl[layout['arrange']]}",
            f"行距: {layout['line_gap']:.2f}",
        ]
        for i, txt in enumerate(labels):
            y = 2 + i
            attr = curses.A_BOLD if i == sel else curses.color_pair(3)
            stdscr.addstr(y, 2, txt, attr)
            hits.append((rows[i], y, 2, 2 + _text_w(txt)))

        tip = ("↑↓ 选择  回车/点击 切换或行距+0.1  "
               "←→ 行距增减  Esc 返回")
        if msg:
            tip = msg
        stdscr.addstr(h - 2, 2, tip[:w - 3], curses.color_pair(3))
        stdscr.refresh()

        ch = stdscr.getch()
        msg = ""

        if ch == curses.KEY_MOUSE:
            try:
                _id, mx, my, _bz, _bs = curses.getmouse()
            except curses.error:
                continue
            hit = None
            for zone, ry, x0, x1 in hits:
                if ry == my and x0 <= mx < x1:
                    hit = (zone, ry)
                    break
            if hit is None:
                continue
            zone, ry = hit
            sel = ry - 2
            activate(sel)
            continue

        if ch == 27:
            return True
        if ch == curses.KEY_UP:
            sel = (sel - 1) % len(rows)
        elif ch == curses.KEY_DOWN:
            sel = (sel + 1) % len(rows)
        elif ch in (10, 13):
            activate(sel)
        elif ch == curses.KEY_RIGHT:
            adj_gap(0.1)
        elif ch == curses.KEY_LEFT:
            adj_gap(-0.1)
        elif ch == curses.KEY_RESIZE:
            continue


def _strokes_page(stdscr, strokes):
    """描边/发光多层子页面；就地修改 strokes，返回是否有改动。"""
    curses.curs_set(1)
    sel = 0
    mode = "view"        # view / count / color / width
    reorder = False
    buf = ""
    msg = ""
    SL = 14              # 滑块总长
    hits = []            # (zone, row_y, x0, x1)

    def clamp_sel():
        nonlocal sel
        sel = 0 if not strokes else max(0, min(sel, len(strokes) - 1))

    def slider(w):
        pos = round((w - _STROKE_W_MIN) /
                    (_STROKE_W_MAX - _STROKE_W_MIN) * (SL - 1))
        return "-" * pos + "○" + "-" * (SL - 1 - pos)

    while True:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        hits.clear()
        stdscr.addstr(0, 0, "描边/发光效果（作用于歌词文字）  Esc/F 返回",
                      curses.A_BOLD)

        # 首行：层数
        cnt = len(strokes)
        y = 2
        head = "层数: "
        count_txt = f"{head}{cnt}"
        stdscr.addstr(y, 2, count_txt, curses.color_pair(3))
        hits.append(("count", y, 2, 2 + _text_w(count_txt)))
        if mode == "count":
            stdscr.addstr(y, 2 + _text_w(head), buf or "_", curses.A_UNDERLINE)

        hy = 4
        stdscr.addstr(hy, 2, "#  ↕  -  类型 位置 色块 颜色      粗细  滑块",
                      curses.A_DIM)

        for i, st in enumerate(strokes):
            ry = hy + 1 + i
            if ry >= h - 3:
                break
            mark = ">" if i == sel else " "
            typ = "发光" if st["type"] == "glow" else "描边"
            pos = st.get("position", "outer")
            pos_lbl = _POS_LABEL.get(pos, "]")
            col = st["color"]
            wd = st["width"]
            x = 2
            stdscr.addstr(ry, x, mark,
                          curses.A_BOLD if i == sel else 0)
            x += 2
            stdscr.addstr(ry, x, "↕", curses.color_pair(6))
            hits.append(("reorder", ry, x, x + 1))
            x += 3
            stdscr.addstr(ry, x, "-", curses.color_pair(1))
            hits.append(("del", ry, x, x + 1))
            x += 3
            stdscr.addstr(ry, x, typ, curses.color_pair(3))
            hits.append(("type", ry, x, x + _text_w(typ)))
            x += _text_w(typ) + 2
            stdscr.addstr(ry, x, pos_lbl, curses.color_pair(8))
            hits.append(("pos", ry, x, x + _text_w(pos_lbl)))
            x += _text_w(pos_lbl) + 2
            stdscr.addstr(ry, x, "██", curses.A_REVERSE)
            hits.append(("color", ry, x, x + 2))
            x += 4
            hexs = col
            stdscr.addstr(ry, x, hexs, curses.color_pair(4))
            hits.append(("color", ry, x, x + _text_w(hexs)))
            x += _text_w(hexs) + 2
            wtxt = f"{wd:g}"
            attr = curses.A_UNDERLINE if mode == "width" and i == sel else 0
            stdscr.addstr(ry, x, wtxt, attr)
            hits.append(("width", ry, x, x + _text_w(wtxt)))
            x += _text_w(wtxt) + 2
            stdscr.addstr(ry, x, slider(wd), curses.color_pair(7))
            hits.append(("slider", ry, x, x + SL))

        ty = h - 2
        if mode == "count":
            tip = "输入层数数字，回车确认，Esc 取消"
        elif mode == "color":
            tip = "输入 #RRGGBB 十六进制颜色，回车确认，Esc 取消"
        elif mode == "width":
            tip = f"输入粗细 {_STROKE_W_MIN}-{_STROKE_W_MAX}，回车确认，Esc 取消"
        elif reorder:
            tip = "排序中：↑↓ 移动该层，回车确认"
        else:
            tip = "↑↓ 选层  回车排序  t 类型  p 位置(]中[)  点击色块/数字编辑  - 删除  Esc 返回"
        if msg:
            tip = msg
        stdscr.addstr(ty, 2, tip[:w - 5], curses.color_pair(3))
        # 右下角 ↘ 启动器（收起返回主界面）
        try:
            stdscr.addstr(ty, w - 3, "↘", curses.color_pair(6) | curses.A_BOLD)
        except curses.error:
            pass
        hits.append(("back", ty, w - 3, w - 2))
        stdscr.refresh()

        ch = stdscr.getch()
        msg = ""

        if ch == curses.KEY_MOUSE:
            try:
                _id, mx, my, _bz, _bs = curses.getmouse()
            except curses.error:
                continue
            hit = None
            for zone, ry, x0, x1 in hits:
                if ry == my and x0 <= mx < x1:
                    hit = (zone, ry, x0, x1)
                    break
            if hit is None:
                continue
            zone, ry, x0, x1 = hit
            if zone == "back":
                return True
            row = ry - (hy + 1)
            if zone == "count":
                mode = "count"
                buf = str(cnt)
                continue
            if not (0 <= row < len(strokes)):
                continue
            sel = row
            if zone == "del":
                del strokes[row]
                clamp_sel()
                mode, reorder = "view", False
                msg = "已删除一层"
            elif zone == "reorder":
                reorder = not reorder
                mode = "view"
            elif zone == "type":
                st = strokes[sel]
                st["type"] = "glow" if st["type"] == "stroke" else "stroke"
            elif zone == "pos":
                st = strokes[sel]
                pi = _STROKE_POS.index(st.get("position", "outer"))
                st["position"] = _STROKE_POS[(pi + 1) % len(_STROKE_POS)]
            elif zone == "color":
                mode = "color"
                buf = strokes[sel]["color"].lstrip("#")
            elif zone == "width":
                mode = "width"
                buf = f"{strokes[sel]['width']:g}"
            elif zone == "slider":
                frac = (mx - x0) / max(1, SL - 1)
                v = _STROKE_W_MIN + frac * (_STROKE_W_MAX - _STROKE_W_MIN)
                strokes[sel]["width"] = round(
                    max(_STROKE_W_MIN, min(_STROKE_W_MAX, v)))
            continue

        # 退出（仅查看态）
        if ch in (27, ord("f"), ord("F")) and mode == "view" and not reorder:
            return True

        if mode == "count":
            if ch in (10, 13):
                try:
                    n = max(0, min(12, int(buf)))
                except ValueError:
                    msg = "层数须为整数"
                    mode = "view"
                    continue
                while len(strokes) < n:
                    strokes.append(_default_stroke())
                del strokes[n:]
                clamp_sel()
                mode = "view"
                msg = f"层数 {n}"
            elif ch in (8, 127, curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif 48 <= ch <= 57:
                buf += chr(ch)
            elif ch == 27:
                mode = "view"
            continue

        if mode == "color":
            if ch in (10, 13):
                v = _valid_hex(buf)
                if v:
                    strokes[sel]["color"] = v
                    mode = "view"
                    msg = "颜色已更新"
                else:
                    msg = "颜色非法，须为 #RRGGBB"
            elif ch in (8, 127, curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif ((48 <= ch <= 57) or (97 <= ch <= 102)
                  or (65 <= ch <= 70)) and len(buf) < 6:
                buf += chr(ch)
            elif ch == 27:
                mode = "view"
            continue

        if mode == "width":
            if ch in (10, 13):
                try:
                    v = float(buf)
                    v = max(_STROKE_W_MIN, min(_STROKE_W_MAX, v))
                    strokes[sel]["width"] = v
                    mode = "view"
                    msg = f"粗细 {v:g}"
                except ValueError:
                    msg = "粗细须为数字"
            elif ch in (8, 127, curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif (48 <= ch <= 57) or ch == 46:
                buf += chr(ch)
            elif ch == 27:
                mode = "view"
            continue

        # view 模式
        if ch == curses.KEY_UP:
            if reorder and sel > 0:
                strokes[sel - 1], strokes[sel] = strokes[sel], strokes[sel - 1]
                sel -= 1
            elif sel > 0:
                sel -= 1
        elif ch == curses.KEY_DOWN:
            if reorder and sel < len(strokes) - 1:
                strokes[sel + 1], strokes[sel] = strokes[sel], strokes[sel + 1]
                sel += 1
            elif sel < len(strokes) - 1:
                sel += 1
        elif ch in (10, 13):
            if strokes:
                reorder = not reorder
        elif ch in (ord("t"), ord("T")):
            if strokes:
                st = strokes[sel]
                st["type"] = "glow" if st["type"] == "stroke" else "stroke"
        elif ch in (ord("p"), ord("P")):
            if strokes:
                st = strokes[sel]
                pi = _STROKE_POS.index(st.get("position", "outer"))
                st["position"] = _STROKE_POS[(pi + 1) % len(_STROKE_POS)]
        elif ch in (ord("-"), ord("x"), ord("X")):
            if strokes:
                del strokes[sel]
                clamp_sel()
                msg = "已删除一层"
        elif ch == curses.KEY_RESIZE:
            continue


def _main_loop(stdscr, lines, player, marks_path, anim, ease_out, star,
               strokes, style, effects, layout, audio_path, lyrics,
               model="base", lang="zh", fps=30.0):
    curses.curs_set(1)
    stdscr.keypad(True)
    curses.mouseinterval(0)
    curses.mousemask(curses.ALL_MOUSE_EVENTS)
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_RED, -1)       # 当前词
    curses.init_pair(2, curses.COLOR_YELLOW, -1)    # 已打点
    curses.init_pair(3, curses.COLOR_CYAN, -1)      # 信息
    curses.init_pair(4, curses.COLOR_WHITE, -1)
    curses.init_pair(5, curses.COLOR_GREEN, -1)     # 轨道方块色
    curses.init_pair(6, curses.COLOR_MAGENTA, -1)
    curses.init_pair(7, curses.COLOR_BLUE, -1)
    curses.init_pair(8, curses.COLOR_YELLOW, -1)
    TRACK_PAIRS = [5, 6, 7, 3, 8]                   # 按行循环的轨色

    cur_line = 0
    cur_word = 0
    dirty = False
    n_lines = len(lines)

    def clamp_word():
        nonlocal cur_word
        if not lines[cur_line]["words"]:
            cur_word = 0
        else:
            cur_word = max(0, min(cur_word, len(lines[cur_line]["words"]) - 1))

    def next_word():
        nonlocal cur_line, cur_word
        if cur_word < len(lines[cur_line]["words"]) - 1:
            cur_word += 1
        elif cur_line < n_lines - 1:
            cur_line += 1
            cur_word = 0

    def prev_word():
        nonlocal cur_line, cur_word
        if cur_word > 0:
            cur_word -= 1
        elif cur_line > 0:
            cur_line -= 1
            cur_word = max(0, len(lines[cur_line]["words"]) - 1)

    frame_dur = 1.0 / max(fps, 1.0)

    def _flat_words():
        """展开为 [(line_i, word_i, t), ...]，按歌词顺序。"""
        arr = []
        for li, ln in enumerate(lines):
            for wi, wd in enumerate(ln["words"]):
                arr.append((li, wi, wd["t"]))
        return arr

    def _goto_point(direction):
        """跳到上一个 / 下一个已打点词并 seek 到该点；找不到则不动。"""
        nonlocal cur_line, cur_word
        arr = _flat_words()
        cur_idx = next((idx for idx, (li, wi, _) in enumerate(arr)
                        if li == cur_line and wi == cur_word), None)
        if cur_idx is None:
            return
        j = cur_idx + direction
        while 0 <= j < len(arr):
            li, wi, t = arr[j]
            if t is not None:
                cur_line, cur_word = li, wi
                player.seek(t)
                return
            j += direction

    def save():
        data = {
            "version": 1,
            "audio": os.path.basename(marks_path),
            "anim": anim,
            "ease_out": bool(ease_out),
            "star": dict(star),
            "strokes": [dict(s) for s in strokes],
            "text_style": dict(style),
            "text_effects": {k: dict(v) for k, v in effects.items()},
            "layout": dict(layout),
            "lines": [{"text": ln["text"], "words": ln["words"]}
                      for ln in lines],
        }
        save_marks(marks_path, data)

    def color_name():
        hx = (star.get("color") or "").lower()
        for name, rgb in STAR_COLOR_PRESETS:
            if _hex(rgb).lower() == hx:
                return name
        return star.get("color", "--")

    # ---------- 动作闭包（按钮与快捷键共用） ----------
    def act_play_pause():
        if player.playing:
            player.pause()
        else:
            player.play()

    def act_stop():
        player.stop()

    def act_prev_point():
        _goto_point(-1)

    def act_next_point():
        _goto_point(1)

    def act_frame_back():
        player.seek(player.cur_sec() - frame_dur)

    def act_frame_fwd():
        player.seek(player.cur_sec() + frame_dur)

    def act_add_point():
        nonlocal dirty, msg
        if lines[cur_line]["words"]:
            lines[cur_line]["words"][cur_word]["t"] = player.cur_sec()
            dirty = True
            msg = (f"已打点 [{_fmt_t(player.cur_sec())}] "
                   f"{lines[cur_line]['words'][cur_word]['w']}")

    def act_del_point():
        nonlocal dirty, msg
        wd = lines[cur_line]["words"][cur_word] if lines[cur_line]["words"] else None
        if wd is not None and wd["t"] is not None:
            wd["t"] = None
            dirty = True
            msg = "已删除当前词打点"

    def act_trim_in():
        nonlocal dirty, msg
        wd = lines[cur_line]["words"][cur_word] if lines[cur_line]["words"] else None
        if wd is not None:
            wd["t"] = player.cur_sec()
            dirty = True
            msg = f"入点修剪 @ {_fmt_t(player.cur_sec())} {wd['w']}"

    def act_trim_out():
        nonlocal dirty, msg
        wd = lines[cur_line]["words"][cur_word] if lines[cur_line]["words"] else None
        if wd is not None:
            wd["e"] = player.cur_sec()
            dirty = True
            msg = f"出点修剪 @ {_fmt_t(player.cur_sec())} {wd['w']}"

    def act_anim():
        nonlocal anim
        anim = "star" if anim == "bounce" else "bounce"
        nonlocal dirty
        dirty = True

    def act_ease():
        nonlocal ease_out, dirty
        ease_out = not ease_out
        dirty = True

    def act_color():
        nonlocal dirty, msg
        cur = (star.get("color") or "").lower()
        idx = next((i for i, (_, rgb) in enumerate(STAR_COLOR_PRESETS)
                    if _hex(rgb).lower() == cur), -1)
        nxt = STAR_COLOR_PRESETS[(idx + 1) % len(STAR_COLOR_PRESETS)]
        star["color"] = _hex(nxt[1])
        dirty = True
        msg = f"星星颜色: {nxt[0]}"

    def act_turn():
        nonlocal dirty, msg
        idx = next((i for i, v in enumerate(_TURN_STEPS)
                    if abs(v - star["turn"]) < 1e-6), -1)
        star["turn"] = _TURN_STEPS[(idx + 1) % len(_TURN_STEPS)]
        dirty = True
        msg = f"每词旋转: {star['turn']:.0f}°"

    def act_r_up():
        nonlocal dirty
        star["r"] = min(20, star["r"] + 1); dirty = True

    def act_r_down():
        nonlocal dirty
        star["r"] = max(6, star["r"] - 1); dirty = True

    def act_squash_up():
        nonlocal dirty
        star["squash"] = min(1.0, round(star["squash"] + 0.05, 2)); dirty = True

    def act_squash_down():
        nonlocal dirty
        star["squash"] = max(0.30, round(star["squash"] - 0.05, 2)); dirty = True

    def act_ratio_up():
        nonlocal dirty
        star["flight_ratio"] = min(1.0, round(star["flight_ratio"] + 0.05, 2)); dirty = True

    def act_ratio_down():
        nonlocal dirty
        star["flight_ratio"] = max(0.10, round(star["flight_ratio"] - 0.05, 2)); dirty = True

    def act_fadein_up():
        nonlocal dirty
        star["fade_in"] = min(5.0, round(star["fade_in"] + 0.25, 2)); dirty = True

    def act_fadein_down():
        nonlocal dirty
        star["fade_in"] = max(0.0, round(star["fade_in"] - 0.25, 2)); dirty = True

    def act_fadeout_up():
        nonlocal dirty
        star["fade_out"] = min(6.0, round(star["fade_out"] + 0.5, 2)); dirty = True

    def act_fadeout_down():
        nonlocal dirty
        star["fade_out"] = max(0.0, round(star["fade_out"] - 0.5, 2)); dirty = True

    def act_ai():
        """AI 自动分析：只在时间轴上生成词级打点，不渲染视频。"""
        nonlocal dirty, msg
        player.pause()
        msg = "AI 对齐中，请稍候…"
        stdscr.refresh()
        try:
            char_times = align_words_with_whisper(audio_path, lyrics, model,
                                                 lang, unit="word")
        except Exception as e:
            print(f"  AI 对齐失败: {e}", file=sys.stderr)
            char_times = None
            msg = "AI 对齐失败，已按行时长均分兜底"
        n_marked = 0
        if char_times:
            pos = 0
            for i, (t, txt) in enumerate(lyrics):
                n = len(txt)
                row = char_times[pos:pos + n]
                pos += n
                if len(row) == n:
                    row = collapse_to_words(txt, row)
                words = split_words(txt)
                wlist = lines[i]["words"]
                for wi, (w, a, b) in enumerate(words):
                    if wi < len(wlist) and a < len(row):
                        wlist[wi]["t"] = row[a][1]
                        n_marked += 1
        else:
            # 无 AI 时间戳：按 LRC 行时长在词间均分兜底
            for i, (t, txt) in enumerate(lyrics):
                t_end = lyrics[i + 1][0] if i + 1 < len(lyrics) else t + 4.0
                words = split_words(txt)
                wlist = lines[i]["words"]
                n_w = max(len(words), 1)
                for wi in range(len(words)):
                    if wi < len(wlist):
                        wlist[wi]["t"] = t + (t_end - t) * wi / n_w
                        n_marked += 1
        dirty = True
        msg = f"AI 分析完成，已打点 {n_marked} 个词"

    def act_open_strokes():
        nonlocal dirty, msg
        changed = _strokes_page(stdscr, strokes)
        if changed:
            dirty = True
            msg = "描边/发光已调整"

    def act_open_layout():
        nonlocal dirty, msg
        changed = _layout_page(stdscr, layout)
        if changed:
            dirty = True
            msg = "排版已调整"

    def act_open_font():
        nonlocal dirty, msg
        changed = _font_page(stdscr, style, effects, layout)
        if changed:
            dirty = True
            msg = "字体/文本效果已调整"

    def act_toggle_bold():
        nonlocal dirty, msg
        style["bold"] = not style["bold"]
        dirty = True
        msg = f"粗体: {'开' if style['bold'] else '关'}"

    def act_toggle_italic():
        nonlocal dirty, msg
        style["italic"] = not style["italic"]
        dirty = True
        msg = f"斜体: {'开' if style['italic'] else '关'}"

    def act_toggle_underline():
        nonlocal dirty, msg
        style["underline"] = not style["underline"]
        dirty = True
        msg = f"下划线: {'开' if style['underline'] else '关'}"

    def act_save():
        save()
        nonlocal msg
        msg = f"已保存打点表 → {marks_path}"
        stdscr.refresh()
        time.sleep(0.6)

    def act_quit():
        nonlocal dirty, msg
        if dirty:
            msg = "有未保存改动，再点退出或按 q 确认放弃"
            stdscr.refresh()
            time.sleep(0.6)
            ch2 = stdscr.getch()
            if ch2 not in (ord("q"), ord("Q")):
                return False
        return True

    stdscr.timeout(80)
    msg = ""
    button_hits = []  # [(id, y, x0, x1, action)]，每轮重绘后刷新
    launcher_hits = []  # [(id, y, x0, x1, action)] 面板右下角 ↘ 启动器

    while True:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        total = player.total

        # ---- 顶部状态 ----
        mode_txt = "星星 star" if anim == "star" else "弹跳 bounce"
        ease_txt = "缓出开" if ease_out else "缓出关"
        status = (f"  动画: {mode_txt}  {ease_txt}  "
                  f"进度: {_fmt_t(player.cur_sec())} / {_fmt_t(total)}")
        stdscr.addstr(0, 0, status[:w - 1], curses.color_pair(3))
        if anim == "star":
            star_txt = (f"  颜色:{color_name()}  旋转:{star['turn']:.0f}°  "
                        f"大小:{star['r']:.0f}  下压:{star['squash']:.2f}  "
                        f"过渡:{star['flight_ratio']:.2f}  "
                        f"淡入:{star['fade_in']:.1f}  淡出:{star['fade_out']:.1f}")
            stdscr.addstr(1, 0, star_txt[:w - 1], curses.color_pair(3))

        # ---- 歌词线框区（文本行）+ 时间线面板（整句一轨） ----
        avail = h - 8
        visible = max(2, avail // 2)
        box_top, box_bottom = 3, 3 + visible
        _draw_box(stdscr, box_top, box_bottom, 1, w - 2)
        # 线框区右下角 ↘ 对话框启动器 → 排版设置页
        lx, ly = w - 3, box_bottom - 1
        try:
            stdscr.addstr(ly, lx, "↘", curses.color_pair(6) | curses.A_BOLD)
        except curses.error:
            pass
        launcher_hits.append(("font", ly, lx, lx + 1, act_open_font))
        # 当前行居中滚动
        first = max(0, min(cur_line - visible // 2,
                           max(0, n_lines - visible)))
        sattr = 0
        if style["bold"]:
            sattr |= curses.A_BOLD
        if style.get("italic"):
            sattr |= getattr(curses, "A_ITALIC", 0)
        if style["underline"]:
            sattr |= curses.A_UNDERLINE
        for slot in range(visible):
            i = first + slot
            if i >= n_lines:
                break
            ln = lines[i]
            y = box_top + 1 + slot
            words = ln["words"]
            spans = _word_col_spans(ln["text"], words, 3, w - 4)
            # 整行默认色
            attr = curses.color_pair(4)
            if i < cur_line:
                attr = curses.A_DIM
            stdscr.addstr(y, 3, ln["text"][:w - 6], attr | sattr)
            # 逐词上色：已打点黄，当前词红
            for wi, wd in enumerate(words):
                cs, ce = spans[wi]
                if i == cur_line and wi == cur_word:
                    col = curses.color_pair(1) | curses.A_BOLD | sattr
                elif wd["t"] is not None:
                    col = curses.color_pair(2) | sattr
                else:
                    continue
                seg = wd["w"]
                try:
                    stdscr.addstr(y, cs, seg, col)
                except curses.error:
                    pass

        # ---- 时间线面板：每条可见歌词句一轨，句内词为彩色方块 ----
        panel_top = box_bottom + 1
        panel_left = 3
        panel_w = w - 6
        cur_sec = player.cur_sec()
        prog_col = panel_left + int(cur_sec / max(total, 1e-3) * panel_w)
        prog_col = max(panel_left, min(prog_col, w - 3))
        for slot in range(visible):
            i = first + slot
            if i >= n_lines:
                break
            ln = lines[i]
            words = ln["words"]
            y = panel_top + slot
            pair = TRACK_PAIRS[i % len(TRACK_PAIRS)]
            # 轨首色点
            try:
                stdscr.addch(y, 1, ord("■"), curses.color_pair(pair))
            except curses.error:
                pass
            for wi, wd in enumerate(words):
                if wd["t"] is None:
                    continue
                c0 = panel_left + int(wd["t"] / max(total, 1e-3) * panel_w)
                e = wd.get("e")
                if e is None:
                    nxt = (words[wi + 1]["t"]
                           if wi + 1 < len(words)
                           and words[wi + 1]["t"] is not None else total)
                    e = nxt
                c1 = panel_left + int(e / max(total, 1e-3) * panel_w)
                c0 = max(panel_left, min(c0, w - 3))
                c1 = max(c0, min(c1, w - 2))
                attr = curses.color_pair(pair)
                if i == cur_line and wi == cur_word:
                    attr |= curses.A_BOLD
                for cx in range(c0, c1):
                    try:
                        stdscr.addch(y, cx, ord("█"), attr)
                    except curses.error:
                        pass
            # 播放头竖线贯穿本轨
            try:
                stdscr.addch(y, prog_col, ord("▊"),
                             curses.color_pair(1) | curses.A_BOLD)
            except curses.error:
                pass

        # ---- 底部按钮条 ----
        button_hits.clear()
        launcher_hits.clear()

        def _draw_bar(y, defs):
            x = 1
            for bid, label, act in defs:
                txt = f"[{label}]"
                ww = _text_w(txt)
                if x + ww > w - 1:
                    break
                try:
                    stdscr.addstr(y, x, txt, curses.A_BOLD)
                except curses.error:
                    pass
                button_hits.append((bid, y, x, x + ww, act))
                x += ww + 1

        bar1 = [
            ("prev_point", "◀上点(,)", act_prev_point),
            ("frame_back", "◀◀退帧([)", act_frame_back),
            ("frame_fwd", "▶▶进帧(])", act_frame_fwd),
            ("next_point", "▶下点(.)", act_next_point),
            ("play", f"{'暂停' if player.playing else '播放'}(a/p)", act_play_pause),
            ("stop", "归零(r)", act_stop),
            ("add", "＋加点(空格)", act_add_point),
            ("del", "－删点(d)", act_del_point),
            ("trim_in", "入点修剪(I)", act_trim_in),
            ("trim_out", "出点修剪(O)", act_trim_out),
            ("ai", "AI分析(i)", act_ai),
        ]
        bar2 = [
            ("anim", f"动画:{mode_txt}(m)", act_anim),
            ("ease", f"缓出:{ease_txt}(e)", act_ease),
            ("color", f"颜色:{color_name()}(c)", act_color),
            ("turn", f"旋转:{star['turn']:.0f}°(t)", act_turn),
            ("r+", "大小+(=)", act_r_up),
            ("r-", "大小-(-)", act_r_down),
            ("sq+", "下压+(2)", act_squash_up),
            ("sq-", "下压-(1)", act_squash_down),
            ("fr+", "过渡+(4)", act_ratio_up),
            ("fr-", "过渡-(3)", act_ratio_down),
            ("fi+", "淡入+(6)", act_fadein_up),
            ("fi-", "淡入-(5)", act_fadein_down),
            ("fo+", "淡出+(8)", act_fadeout_up),
            ("fo-", "淡出-(7)", act_fadeout_down),
            ("bold", f"B{'●' if style['bold'] else '○'}(^B)", act_toggle_bold),
            ("italic", f"I{'●' if style['italic'] else '○'}(^I)", act_toggle_italic),
            ("underline", f"U{'●' if style['underline'] else '○'}(^U)", act_toggle_underline),
            ("strokes", f"描边({len(strokes)}层)(f)", act_open_strokes),
            ("layout", "排版(l)", act_open_layout),
            ("save", "保存(s)", act_save),
            ("quit", "退出(q)", act_quit),
        ]
        _draw_bar(h - 4, bar1)
        _draw_bar(h - 3, bar2)
        if msg:
            stdscr.addstr(h - 1, 1, msg[:w - 2], curses.color_pair(3))
        stdscr.refresh()

        # ---- 输入 ----
        ch = stdscr.getch()
        msg = ""
        if ch == curses.KEY_MOUSE:
            try:
                _id, mx, my, _bz, _bstate = curses.getmouse()
            except curses.error:
                continue
            # 先命中底部按钮
            hit = None
            for bid, by, x0, x1, act in button_hits:
                if by == my and x0 <= mx < x1:
                    hit = (bid, act)
                    break
            if hit is not None:
                bid, act = hit
                if bid == "save":
                    act_save()
                    break
                if bid == "quit":
                    if act_quit():
                        break
                else:
                    act()
                continue
            # 面板右下角 ↘ 启动器
            for lid, ly, x0, x1, act in launcher_hits:
                if ly == my and x0 <= mx < x1:
                    act()
                    break
            else:
                if box_top < my < box_bottom:
                    slot = my - box_top - 1
                    i = first + slot
                    if 0 <= i < n_lines:
                        cur_line = i
                        words = lines[i]["words"]
                        spans = _word_col_spans(lines[i]["text"], words, 3, w - 4)
                        hitw = None
                        for wi, (cs, ce) in enumerate(spans):
                            if cs <= mx < ce:
                                hitw = wi
                                break
                        if hitw is not None:
                            cur_word = hitw
                        else:
                            clamp_word()
            continue

        if ch in (ord(" "),):
            # 空格：当前词打点（保留其它原有打点）
            if lines[cur_line]["words"]:
                lines[cur_line]["words"][cur_word]["t"] = player.cur_sec()
                dirty = True
                msg = f"已打点 [{_fmt_t(player.cur_sec())}] " \
                      f"{lines[cur_line]['words'][cur_word]['w']}"
                next_word()
        elif ch == curses.KEY_RIGHT:
            next_word()
        elif ch == curses.KEY_LEFT:
            prev_word()
        elif ch == curses.KEY_DOWN:
            if cur_line < n_lines - 1:
                cur_line += 1
                clamp_word()
        elif ch == curses.KEY_UP:
            if cur_line > 0:
                cur_line -= 1
                clamp_word()
        elif ch == ord(","):
            act_prev_point()
        elif ch == ord("."):
            act_next_point()
        elif ch == ord("["):
            act_frame_back()
        elif ch == ord("]"):
            act_frame_fwd()
        elif ch in (ord("d"), ord("D")):
            act_del_point()
        elif ch == ord("I"):
            act_trim_in()
        elif ch in (ord("o"), ord("O")):
            act_trim_out()
        elif ch in (ord("a"), ord("A"), ord("p"), ord("P")):
            act_play_pause()
        elif ch in (ord("r"), ord("R")):
            act_stop()
        elif ch == ord("i"):
            act_ai()
        elif ch in (ord("f"), ord("F")):
            act_open_strokes()
        elif ch in (ord("l"), ord("L")):
            act_open_layout()
        elif ch == CTRL_B:
            act_toggle_bold()
        elif ch == CTRL_I:
            act_toggle_italic()
        elif ch == CTRL_U:
            act_toggle_underline()
        elif ch in (ord("m"), ord("M")):
            act_anim()
        elif ch in (ord("e"), ord("E")):
            act_ease()
        elif ch in (ord("c"), ord("C")):
            act_color()
        elif ch in (ord("t"), ord("T")):
            act_turn()
        elif ch in (ord("="), ord("+")):
            act_r_up()
        elif ch in (ord("-"), ord("_")):
            act_r_down()
        elif ch == ord("2"):
            act_squash_up()
        elif ch == ord("1"):
            act_squash_down()
        elif ch == ord("4"):
            act_ratio_up()
        elif ch == ord("3"):
            act_ratio_down()
        elif ch == ord("6"):
            act_fadein_up()
        elif ch == ord("5"):
            act_fadein_down()
        elif ch == ord("8"):
            act_fadeout_up()
        elif ch == ord("7"):
            act_fadeout_down()
        elif ch in (ord("s"), ord("S")):
            act_save()
            break
        elif ch in (ord("q"), ord("Q")):
            if act_quit():
                break
        elif ch == curses.KEY_RESIZE:
            continue

    player.stop()


def run_editor(audio_path, lyrics, marks_path, marks=None,
               anim="bounce", ease_out=False, lang="zh", total_sec=0.0,
               model="base", fps=30.0):
    lines = _build_lines(lyrics, marks)
    star = _default_star()
    if marks:
        anim = marks.get("anim", anim)
        ease_out = bool(marks.get("ease_out", ease_out))
        st = marks.get("star") or {}
        for k in star:
            if k in st:
                star[k] = st[k]
        star["color"] = _hex(parse_color(star["color"]))
    strokes = _norm_strokes(marks.get("strokes") if marks else None)
    style = _norm_style(marks.get("text_style") if marks else None)
    effects = _norm_effects(marks.get("text_effects") if marks else None)
    layout = _norm_layout(marks.get("layout") if marks else None)
    player = Player(audio_path, total_sec)
    print(f"  编辑器: {len(lines)} 行, 打点表 {marks_path}", file=sys.stderr)
    curses.wrapper(_main_loop, lines, player, marks_path, anim, ease_out, star,
                   strokes, style, effects, layout, audio_path, lyrics,
                   model=model, lang=lang, fps=fps)


def _cli():
    ap = argparse.ArgumentParser(description="终端歌词/节拍编辑器")
    ap.add_argument("input", help="音频文件")
    ap.add_argument("--lrc", default=None, help="指定 .lrc")
    ap.add_argument("--marks", default=None, help="打点表路径")
    ap.add_argument("--anim", choices=["bounce", "star"], default="bounce")
    ap.add_argument("--star-ease-out", dest="star_ease_out",
                    action="store_true")
    ap.add_argument("--model", default="base", help="Whisper 模型尺寸")
    ap.add_argument("--lang", default="zh", help="语言代码")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="刮擦步进帧率（默认 30，一帧 = 1/fps 秒）")
    a = ap.parse_args()

    lyrics = load_lyrics(a.input, a.lrc)
    if not lyrics:
        raise SystemExit("无歌词，无法打开编辑器")
    marks_path = marks_path_for(a.input, a.marks)
    marks = load_marks(marks_path)

    import subprocess as _sp
    probe = _sp.run(["ffprobe", "-v", "error", "-show_entries",
                     "format=duration", "-of", "csv=p=0", a.input],
                    capture_output=True, text=True)
    try:
        total_sec = float(probe.stdout.strip())
    except ValueError:
        total_sec = 0.0

    run_editor(a.input, lyrics, marks_path, marks=marks,
               anim=a.anim, ease_out=a.star_ease_out,
               lang=a.lang, total_sec=total_sec, model=a.model, fps=a.fps)


if __name__ == "__main__":
    import bsod
    bsod.install()
    bsod.guard(_cli)
