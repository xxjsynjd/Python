#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LyricsEditor.py —— 终端歌词/节拍编辑器（curses，鼠标 + 键盘）

- 线框图显示歌词，鼠标点击选词 / 选行
- 空格：按当前播放进度给当前词打点（保留原有打点，不清空）
- 时间轴上排竖线 ``|`` 表示已打点；下排朝上三角 ``▲`` 表示当前播放进度
- ``m`` 切换跳动动画 bounce / star；``e`` 切换星星缓动出点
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
                             parse_color)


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
            wlist.append({"w": w, "t": wt})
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


def _main_loop(stdscr, lines, player, marks_path, anim, ease_out, star):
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

    def save():
        data = {
            "version": 1,
            "audio": os.path.basename(marks_path),
            "anim": anim,
            "ease_out": bool(ease_out),
            "star": dict(star),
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

    stdscr.timeout(80)
    msg = ""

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

        # ---- 歌词线框区 ----
        box_top, box_bottom = 3, h - 6
        _draw_box(stdscr, box_top, box_bottom, 1, w - 2)
        visible = box_bottom - box_top - 1
        # 当前行居中滚动
        first = max(0, min(cur_line - visible // 2,
                           max(0, n_lines - visible)))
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
            stdscr.addstr(y, 3, ln["text"][:w - 6], attr)
            # 逐词上色：已打点黄，当前词红
            for wi, wd in enumerate(words):
                cs, ce = spans[wi]
                if i == cur_line and wi == cur_word:
                    col = curses.color_pair(1) | curses.A_BOLD
                elif wd["t"] is not None:
                    col = curses.color_pair(2)
                else:
                    continue
                seg = wd["w"]
                try:
                    stdscr.addstr(y, cs, seg, col)
                except curses.error:
                    pass

        # ---- 时间轴 ----
        axis_top = box_bottom + 1
        axis_w = w - 4
        # 上排：已打点竖线
        stdscr.addstr(axis_top, 2, "├" + "─" * axis_w + "┤")
        for ln in lines:
            for wd in ln["words"]:
                if wd["t"] is not None:
                    col = 2 + int(wd["t"] / total * axis_w)
                    if 2 <= col < w - 2:
                        try:
                            stdscr.addch(axis_top, col, ord("|"),
                                         curses.color_pair(2))
                        except curses.error:
                            pass
        # 下排：朝上三角 ▲ 当前播放进度
        prog_col = 2 + int(player.cur_sec() / total * axis_w)
        prog_col = max(2, min(prog_col, w - 3))
        stdscr.addstr(axis_top + 1, 2, " " * axis_w)
        try:
            stdscr.addch(axis_top + 1, prog_col, ord("▲"),
                         curses.color_pair(1) | curses.A_BOLD)
        except curses.error:
            pass

        # ---- 底部提示 ----
        help_txt = (" 空格 打点 ←/→ 选词 ↑/↓ 选行 a 播放/暂停 r 归零 "
                    "m 动画 e 缓出 | c 颜色 t 旋转 -/+ 大小 1/2 下压 "
                    "3/4 过渡 5/6 淡入 7/8 淡出 s 保存 q 退出")
        stdscr.addstr(h - 2, 1, help_txt[:w - 2], curses.A_DIM)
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
            if box_top < my < box_bottom:
                slot = my - box_top - 1
                i = first + slot
                if 0 <= i < n_lines:
                    cur_line = i
                    words = lines[i]["words"]
                    spans = _word_col_spans(lines[i]["text"], words, 3, w - 4)
                    hit = None
                    for wi, (cs, ce) in enumerate(spans):
                        if cs <= mx < ce:
                            hit = wi
                            break
                    if hit is not None:
                        cur_word = hit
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
        elif ch in (ord("a"), ord("A")):
            if player.playing:
                player.pause()
            else:
                player.play()
        elif ch in (ord("r"), ord("R")):
            player.stop()
        elif ch in (ord("m"), ord("M")):
            anim = "star" if anim == "bounce" else "bounce"
            dirty = True
        elif ch in (ord("e"), ord("E")):
            ease_out = not ease_out
            dirty = True
        elif ch in (ord("c"), ord("C")):
            # 颜色循环（预设）
            cur = (star.get("color") or "").lower()
            idx = next((i for i, (_, rgb) in enumerate(STAR_COLOR_PRESETS)
                        if _hex(rgb).lower() == cur), -1)
            nxt = STAR_COLOR_PRESETS[(idx + 1) % len(STAR_COLOR_PRESETS)]
            star["color"] = _hex(nxt[1])
            dirty = True
            msg = f"星星颜色: {nxt[0]}"
        elif ch in (ord("t"), ord("T")):
            idx = next((i for i, v in enumerate(_TURN_STEPS)
                        if abs(v - star["turn"]) < 1e-6), -1)
            star["turn"] = _TURN_STEPS[(idx + 1) % len(_TURN_STEPS)]
            dirty = True
            msg = f"每词旋转: {star['turn']:.0f}°"
        elif ch in (ord("="), ord("+")):
            star["r"] = min(20, star["r"] + 1); dirty = True
        elif ch in (ord("-"), ord("_")):
            star["r"] = max(6, star["r"] - 1); dirty = True
        elif ch == ord("2"):
            star["squash"] = min(1.0, round(star["squash"] + 0.05, 2)); dirty = True
        elif ch == ord("1"):
            star["squash"] = max(0.30, round(star["squash"] - 0.05, 2)); dirty = True
        elif ch == ord("4"):
            star["flight_ratio"] = min(1.0, round(star["flight_ratio"] + 0.05, 2)); dirty = True
        elif ch == ord("3"):
            star["flight_ratio"] = max(0.10, round(star["flight_ratio"] - 0.05, 2)); dirty = True
        elif ch == ord("6"):
            star["fade_in"] = min(5.0, round(star["fade_in"] + 0.25, 2)); dirty = True
        elif ch == ord("5"):
            star["fade_in"] = max(0.0, round(star["fade_in"] - 0.25, 2)); dirty = True
        elif ch == ord("8"):
            star["fade_out"] = min(6.0, round(star["fade_out"] + 0.5, 2)); dirty = True
        elif ch == ord("7"):
            star["fade_out"] = max(0.0, round(star["fade_out"] - 0.5, 2)); dirty = True
        elif ch in (ord("s"), ord("S")):
            save()
            msg = f"已保存打点表 → {marks_path}"
            stdscr.refresh()
            time.sleep(0.6)
            break
        elif ch in (ord("q"), ord("Q")):
            if dirty:
                msg = "有未保存改动，再按 q 确认放弃"
                stdscr.refresh()
                time.sleep(0.6)
                ch2 = stdscr.getch()
                if ch2 not in (ord("q"), ord("Q")):
                    continue
            break
        elif ch == curses.KEY_RESIZE:
            continue

    player.stop()


def run_editor(audio_path, lyrics, marks_path, marks=None,
               anim="bounce", ease_out=False, lang="zh", total_sec=0.0):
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
    player = Player(audio_path, total_sec)
    print(f"  编辑器: {len(lines)} 行, 打点表 {marks_path}", file=sys.stderr)
    curses.wrapper(_main_loop, lines, player, marks_path, anim, ease_out, star)


def _cli():
    ap = argparse.ArgumentParser(description="终端歌词/节拍编辑器")
    ap.add_argument("input", help="音频文件")
    ap.add_argument("--lrc", default=None, help="指定 .lrc")
    ap.add_argument("--marks", default=None, help="打点表路径")
    ap.add_argument("--anim", choices=["bounce", "star"], default="bounce")
    ap.add_argument("--star-ease-out", dest="star_ease_out",
                    action="store_true")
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
               total_sec=total_sec)


if __name__ == "__main__":
    _cli()
