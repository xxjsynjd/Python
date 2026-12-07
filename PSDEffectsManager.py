#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PSDEffectsManager.py —— PSD 图层与图层效果管理器（curses TUI + 无头 CLI）

一个跑在终端里的 Photoshop Design Document Effects Manager：打开一份 PSD，
把图层树、显隐、不透明度、混合模式、以及每层的图层效果（投影/内阴影/外发光/
内发光/描边/斜面和浮雕/颜色叠加/渐变叠加/图案叠加/光泽）全部摊平在终端里，
用键盘逐项查看与修改，改完直接写回 PSD。

依赖：
    pip install psd-tools pillow
    （Termux: pkg install python && pip install psd-tools pillow）

用法：
    python3 PSDEffectsManager.py 文件.psd              # TUI
    python3 PSDEffectsManager.py 文件.psd --tree       # 只打印图层树
    python3 PSDEffectsManager.py 文件.psd --effects    # 打印每层效果明细
    python3 PSDEffectsManager.py 文件.psd --json       # 结构化输出，给脚本吃
    python3 PSDEffectsManager.py 文件.psd --md 报告.md # 生成 Markdown 报告
    python3 PSDEffectsManager.py 文件.psd --export 目录 # 每层导出 PNG
    python3 PSDEffectsManager.py --demo 演示.psd       # 造一份带效果的示例 PSD

批处理（改完写回，--out 另存）：
    ... --hide "Shapes/Blue Circle"             隐藏图层
    ... --show "Red Circle"                     显示图层
    ... --opacity "Red Circle=45"               不透明度 45%
    ... --blend "Red Circle=MULTIPLY"           混合模式
    ... --fx-off "Red Circle=1"                 关掉第 1 个效果
    ... --fx-on  "Red Circle=2"                 打开第 2 个效果
    ... --fx-opacity "Red Circle=1=30"          效果不透明度 30%
    ... --out 输出.psd                          另存（不给则覆盖原文件）

TUI 快捷键：
    ↑↓ / jk     移动光标            PgUp/PgDn  翻页
    ←→ / hl     收起 / 展开分组
    space       显示 / 隐藏当前层
    [ ]         不透明度 -10 / +10
    b           循环切换混合模式
    n           重命名当前层
    f           进入效果面板（该层的 fx 列表）
    x / X       导出当前层 / 全部图层 PNG
    w / W       保存 / 另存为 .copy.psd
    u           撤销上一步
    /           按名字过滤
    ?           帮助；q 退出

关于效果编辑的边界（psd-tools 的现状，不吹）：
    - 效果参数可读，且可以通过改 descriptor 回写：开关（enabled）与不透明度
      都验证过能存进 PSD 再读出来；
    - 但没法“新增/删除效果”，也没有逐项渲染预览——Photoshop 的 fx 渲染要
      scipy/aggdraw 的 composite 依赖，Termux 上不保证；
    - 所以这里的定位是：批量查看 + 批量开关/调透明度 + 图层级管理，不是
      “替代 Photoshop 做设计”。

作者：LIUZHOU
"""

import argparse
import contextlib
import curses
import json
import logging
import os
import re
import sys
import unicodedata

# psd-tools 是可选依赖：缺了也能给出明确提示，而不是甩一屏 Traceback
try:
    from psd_tools import PSDImage
    from psd_tools.constants import BlendMode, Tag
    from psd_tools.psd.descriptor import (
        Bool,
        Descriptor,
        Double,
        Enumerated,
        Integer,
        UnitFloat,
    )
    from psd_tools.terminology import Key, Unit
except ImportError:  # pragma: no cover
    print("缺少依赖 psd-tools：\n    pip install psd-tools pillow")
    print("Termux 上：pkg install python && pip install psd-tools pillow")
    raise SystemExit(2)

# psd_tools 在保存时会往 stdout 打“preview 没更新”之类的日志，
# TUI 下会直接把界面打花，所以统一压到 ERROR。
logging.getLogger("psd_tools").setLevel(logging.ERROR)

# ---------------------------------------------------------------- 常量

# 图层效果类名 → (英文名, 中文名)
EFFECT_LABELS = {
    "DropShadow":      ("Drop Shadow",      "投影"),
    "InnerShadow":     ("Inner Shadow",     "内阴影"),
    "OuterGlow":       ("Outer Glow",       "外发光"),
    "InnerGlow":       ("Inner Glow",       "内发光"),
    "BevelEmboss":     ("Bevel & Emboss",   "斜面和浮雕"),
    "Satin":           ("Satin",            "光泽"),
    "ColorOverlay":    ("Color Overlay",    "颜色叠加"),
    "GradientOverlay": ("Gradient Overlay", "渐变叠加"),
    "PatternOverlay":  ("Pattern Overlay",  "图案叠加"),
    "Stroke":          ("Stroke",           "描边"),
}

# 效果参数按这个顺序取，取不到的跳过；同一份 descriptor 在不同版本字段名不同，
# 所以全部走 getattr + try，宁缺勿炸。
EFFECT_ATTRS = [
    ("enabled", "开关"),
    ("blend_mode", "混合"),
    ("opacity", "不透明度"),
    ("color", "颜色"),
    ("size", "大小"),
    ("spread", "扩展"),
    ("choke", "阻塞"),
    ("angle", "角度"),
    ("distance", "距离"),
    ("position", "位置"),
    ("fill_type", "填充"),
    ("style", "样式"),
    ("technique", "方法"),
    ("direction", "方向"),
    ("depth", "深度"),
    ("soften", "软化"),
    ("altitude", "高度"),
    ("highlight_opacity", "高光不透明度"),
    ("shadow_opacity", "阴影不透明度"),
    ("use_global_light", "全局光"),
    ("invert", "反相"),
    ("scale", "缩放"),
    ("source", "来源"),
]

# 混合模式循环表：只挑常用的一圈，太长的列表在 TUI 里反而碍事
BLEND_CYCLE = [
    BlendMode.NORMAL, BlendMode.DISSOLVE, BlendMode.MULTIPLY, BlendMode.SCREEN,
    BlendMode.OVERLAY, BlendMode.SOFT_LIGHT, BlendMode.HARD_LIGHT,
    BlendMode.COLOR_DODGE, BlendMode.COLOR_BURN, BlendMode.DARKEN,
    BlendMode.LIGHTEN, BlendMode.DIFFERENCE, BlendMode.LUMINOSITY,
]

BLEND_LABEL = {
    BlendMode.NORMAL: "normal", BlendMode.DISSOLVE: "dissolve",
    BlendMode.DARKEN: "darken", BlendMode.MULTIPLY: "multiply",
    BlendMode.COLOR_BURN: "color burn", BlendMode.LINEAR_BURN: "linear burn",
    BlendMode.LIGHTEN: "lighten", BlendMode.SCREEN: "screen",
    BlendMode.COLOR_DODGE: "color dodge", BlendMode.LINEAR_DODGE: "linear dodge",
    BlendMode.OVERLAY: "overlay", BlendMode.SOFT_LIGHT: "soft light",
    BlendMode.HARD_LIGHT: "hard light", BlendMode.VIVID_LIGHT: "vivid light",
    BlendMode.LINEAR_LIGHT: "linear light", BlendMode.PIN_LIGHT: "pin light",
    BlendMode.DIFFERENCE: "difference", BlendMode.EXCLUSION: "exclusion",
    BlendMode.HUE: "hue", BlendMode.SATURATION: "saturation",
    BlendMode.COLOR: "color", BlendMode.LUMINOSITY: "luminosity",
    BlendMode.PASS_THROUGH: "pass through", BlendMode.NORMAL: "normal",
}

KIND_LABEL = {
    "pixel": "pixel", "group": "group", "type": "text", "shape": "shape",
    "smartobject": "smart", "adjustment": "adjust", "fill": "fill",
    "gradient": "grad", "pattern": "pattern", "solidcolor": "solid",
}

KIND_GLYPH = {
    "group": "▸", "pixel": "▪", "type": "T", "shape": "▲",
    "smartobject": "◆", "adjustment": "◐", "fill": "▧",
}

# ---------------------------------------------------------------- 小工具


def wlen(text):
    """终端列宽：中日韩全角算 2。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def fit(text, width):
    """按显示宽度截断并补空格，超宽用 … 收尾。"""
    if width <= 0:
        return ""
    if wlen(text) <= width:
        return text + " " * (width - wlen(text))
    out, used = "", 0
    for ch in text:
        w = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
        if used + w > width - 1:
            break
        out += ch
        used += w
    return out + "…" + " " * max(0, width - used - 1)


def pct(value):
    """把 0-255 的不透明度转成人读的百分比。"""
    try:
        return int(round(float(value) / 255.0 * 100))
    except (TypeError, ValueError):
        return 0


def blend_name(mode):
    return BLEND_LABEL.get(mode, getattr(mode, "name", str(mode)).lower())


def slug(text):
    """图层名 → 安全的文件名片段。"""
    text = re.sub(r"[\\/:*?\"<>|]+", "_", text).strip()
    return text or "layer"


def fmt_color(color):
    """效果颜色：descriptor 里是 Rd/Gr/B/H/S 一组字段，尽量转成 #RRGGBB。"""
    if color is None:
        return ""
    try:  # 有些版本直接给三元组
        if isinstance(color, (tuple, list)) and len(color) >= 3:
            r, g, b = [int(color[i]) for i in range(3)]
            return "#%02x%02x%02x" % (r, g, b)
    except (TypeError, ValueError):
        pass
    try:  # 常见：Descriptor{b'Rd  ': Double, b'Grn ': Double, b'Bl  ': Double}
        r = float(color.get(b"Rd  ") or color.get(b"Rd  "))
        g = float(color.get(b"Grn ") or 0.0)
        b = float(color.get(b"Bl  ") or 0.0)
        return "#%02x%02x%02x" % (int(r), int(g), int(b))
    except (AttributeError, TypeError, ValueError, KeyError):
        pass
    return "?"


def fmt_value(value):
    """把效果属性值转成一行文本。"""
    if isinstance(value, bool):
        return "on" if value else "off"
    if value is None:
        return ""
    name = type(value).__name__
    if name in ("UnitFloat", "Double", "Integer"):
        try:
            unit = bytes(value.unit).decode("ascii", "ignore")
        except AttributeError:
            unit = ""
        if unit in ("#Prc", "%"):
            return "%g%%" % float(value.value)
        if unit in ("#Pxl", "Px"):
            return "%gpx" % float(value.value)
        return "%g" % float(value.value) if hasattr(value, "value") else str(value)
    if name == "Descriptor":
        return fmt_color(value) if b"Rd  " in value or b"Rd  " in value else "…"
    if hasattr(value, "name"):
        return str(value.name).lower()
    if isinstance(value, float):
        return "%g" % value
    return str(value)


# ---------------------------------------------------------------- 数据访问


def layer_path(layer):
    """从 layer 一路往上拼出 Group/Layer 形式的路径。"""
    parts, cur = [], layer
    while cur is not None:
        if getattr(cur, "kind", None) in ("root", "psdimage"):  # 最外层容器，不算路径
            break
        name = getattr(cur, "name", None)
        if name:
            parts.append(name)
        cur = getattr(cur, "parent", None)
    return "/".join(reversed(parts))


def walk_layers(container, depth=0):
    """深度优先遍历图层树，返回 [(layer, depth)]，顺序同 Photoshop 面板（上→下）。"""
    rows = []
    for layer in container:
        rows.append((layer, depth))
        if layer.is_group():
            rows.extend(walk_layers(layer, depth + 1))
    return rows


def layer_effects(layer):
    """读该层的效果列表；解析失败就当没有，不让一个坏块炸掉整个文档。"""
    try:
        return list(layer.effects)
    except Exception:  # noqa: BLE001 - psd-tools 对坏块会抛各种解析异常
        return []


def effect_descriptor(effect):
    """拿到效果底层 descriptor：1.27 叫 descriptor，1.10 叫 value。"""
    for name in ("descriptor", "value"):
        data = getattr(effect, name, None)
        if data is not None:
            return data
    raise AttributeError("effect 没有可写的 descriptor")


def effect_title(effect):
    return EFFECT_LABELS.get(type(effect).__name__, (type(effect).__name__, type(effect).__name__))


def effect_attrs(effect):
    """(标签, 文本) 列表，供详情面板用。"""
    out = []
    for attr, label in EFFECT_ATTRS:
        if not hasattr(effect, attr):
            continue
        try:
            value = getattr(effect, attr)
        except Exception:  # noqa: BLE001
            continue
        text = fmt_value(value)
        if text in ("", None):
            continue
        if attr == "opacity" and "%" not in text:
            text += "%"
        elif attr in ("size", "spread", "choke", "distance", "soften") and text.replace(".", "").isdigit():
            text += "px"
        elif attr == "angle" and text.replace(".", "").lstrip("-").isdigit():
            text += "°"
        out.append((label, text))
    return out


def find_layer(psd, spec):
    """按 '名字' / 'Group/Layer' / '#序号(1 起)' 找图层。"""
    if not spec:
        return None
    spec = spec.strip()
    if spec.startswith("#"):
        try:
            idx = int(spec[1:]) - 1
        except ValueError:
            return None
        rows = walk_layers(psd)
        return rows[idx][0] if 0 <= idx < len(rows) else None
    rows = walk_layers(psd)
    for layer, _depth in rows:
        if layer.name == spec or layer_path(layer) == spec:
            return layer
    for layer, _depth in rows:  # 退一步：唯一子串匹配
        if spec in layer.name:
            return layer
    return None


# ---------------------------------------------------------------- 文档模型


class Document:
    """对 PSDImage 的一层薄封装：所有修改都走这里，便于撤销与保存。"""

    def __init__(self, path, psd):
        self.path = path
        self.psd = psd
        self.undo = []

    # ---- 读 ----
    @property
    def name(self):
        return os.path.basename(self.path)

    def rows(self, collapsed=None):
        """返回可见行 [(layer, depth)]，折叠的分组不展开。"""
        collapsed = collapsed or set()
        out = []
        for layer, depth in walk_layers(self.psd):
            if depth > 0:
                # 任一祖先被折叠就不显示
                parent = layer.parent
                hidden = False
                while parent is not None:
                    if id(parent) in collapsed:
                        hidden = True
                        break
                    parent = getattr(parent, "parent", None)
                if hidden:
                    continue
            out.append((layer, depth))
        return out

    # ---- 改 ----
    def _push(self, layer, attr, old):
        self.undo.append((layer, attr, old))
        if len(self.undo) > 50:
            del self.undo[0]

    def set_visible(self, layer, value=None):
        self._push(layer, "visible", layer.visible)
        layer.visible = (not layer.visible) if value is None else bool(value)

    def nudge_opacity(self, layer, delta):
        old = layer.opacity
        self._push(layer, "opacity", old)
        layer.opacity = max(0, min(255, int(old) + delta))

    def set_opacity(self, layer, value):
        self._push(layer, "opacity", layer.opacity)
        layer.opacity = max(0, min(255, int(value)))

    def set_blend(self, layer, mode):
        self._push(layer, "blend_mode", layer.blend_mode)
        layer.blend_mode = mode

    def cycle_blend(self, layer, step=1):
        cur = layer.blend_mode
        try:
            idx = BLEND_CYCLE.index(cur)
        except ValueError:
            idx = -step
        self.set_blend(layer, BLEND_CYCLE[(idx + step) % len(BLEND_CYCLE)])

    def rename(self, layer, name):
        name = (name or "").strip()
        if not name or name == layer.name:
            return False
        self._push(layer, "name", layer.name)
        layer.name = name
        return True

    def set_effect_enabled(self, effect, value):
        effect_descriptor(effect)[Key.Enabled] = Bool(bool(value))

    def nudge_effect_opacity(self, effect, delta):
        try:
            current = float(effect.opacity)
        except Exception:  # noqa: BLE001
            current = 100.0
        value = max(0.0, min(100.0, current + delta))
        effect_descriptor(effect)[Key.Opacity] = UnitFloat(value, Unit.Percent)
        return value

    def undo_last(self):
        if not self.undo:
            return False
        layer, attr, old = self.undo.pop()
        try:
            setattr(layer, attr, old)
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---- 存 / 导 ----
    def save(self, path=None):
        """写回 PSD。psd-tools 更新预览图的日志在这里静音，不影响 TUI。"""
        target = path or self.path
        with open(os.devnull, "w") as null:
            with contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
                self.psd.save(target)
        if path:
            self.path = path
        self.undo.clear()
        return target

    def export_layer(self, layer, directory):
        os.makedirs(directory, exist_ok=True)
        image = None
        try:
            image = layer.composite()
        except Exception:  # noqa: BLE001 - 有 fx 时可能缺 scipy
            try:
                image = layer.topil()
            except Exception:  # noqa: BLE001
                return None
        if image is None:
            return None
        name = slug(layer_path(layer).replace("/", "_")) + ".png"
        target = os.path.join(directory, name)
        image.save(target)
        return target


# ---------------------------------------------------------------- 无头输出


def text_tree(doc):
    lines = []
    for layer, depth in walk_layers(doc.psd):
        mark = "●" if layer.visible else "○"
        fx = layer_effects(layer)
        fx_txt = (" fx%d" % len(fx)) if fx else ""
        lines.append("%s %s%s  %s  %d%%  %s%s" % (
            "  " * (depth + 1), mark, layer.name, KIND_LABEL.get(layer.kind, layer.kind),
            pct(layer.opacity), blend_name(layer.blend_mode), fx_txt))
    return "\n".join(lines)


def text_effects(doc):
    lines = []
    total = 0
    for layer, depth in walk_layers(doc.psd):
        fx = layer_effects(layer)
        if not fx:
            continue
        total += len(fx)
        lines.append("%s%s" % ("  " * (depth + 1), layer_path(layer)))
        for i, effect in enumerate(fx, 1):
            en, cn = effect_title(effect)
            state = "on " if effect.enabled else "off"
            lines.append("    %d. [%s] %-16s %s" % (i, state, en, cn))
            for label, value in effect_attrs(effect):
                lines.append("         %-12s %s" % (label, value))
    if not lines:
        return "（这份 PSD 里没有可读的图层效果）"
    lines.insert(0, "共 %d 个效果" % total)
    return "\n".join(lines)


def to_json(doc):
    layers = []
    for layer, depth in walk_layers(doc.psd):
        layers.append({
            "path": layer_path(layer),
            "name": layer.name,
            "depth": depth,
            "kind": layer.kind,
            "visible": bool(layer.visible),
            "opacity": int(layer.opacity),
            "opacity_pct": pct(layer.opacity),
            "blend": blend_name(layer.blend_mode),
            "bbox": list(layer.bbox) if layer.bbox else None,
            "effects": [{
                "type": type(e).__name__,
                "name_en": effect_title(e)[0],
                "name_cn": effect_title(e)[1],
                "enabled": bool(e.enabled),
                "attrs": dict(effect_attrs(e)),
            } for e in layer_effects(layer)],
        })
    return json.dumps({
        "file": os.path.basename(doc.path),
        "size": list(doc.psd.size),
        "channel": doc.psd.channels,
        "layers": layers,
    }, ensure_ascii=False, indent=2)


def to_markdown(doc):
    lines = ["# %s 图层与效果清单" % os.path.basename(doc.path), ""]
    channels = {1: "GRAY", 3: "RGB", 4: "RGBA"}.get(doc.psd.channels, "%d 通道" % doc.psd.channels)
    lines.append("- 画布：%d × %d，%s" % (doc.psd.size[0], doc.psd.size[1], channels))
    lines.append("- 图层数：%d（含分组 %d）" % (
        len(walk_layers(doc.psd)),
        sum(1 for l, _ in walk_layers(doc.psd) if l.is_group())))
    lines.append("")
    lines.append("| 图层 | 类型 | 显隐 | 不透明度 | 混合 | 效果 |")
    lines.append("|---|---|---|---|---|---|")
    for layer, depth in walk_layers(doc.psd):
        fx = [effect_title(e)[1] for e in layer_effects(layer)]
        lines.append("| %s%s | %s | %s | %d%% | %s | %s |" % (
            "&nbsp;&nbsp;" * depth, layer.name.replace("|", "\\|"),
            KIND_LABEL.get(layer.kind, layer.kind),
            "显示" if layer.visible else "隐藏",
            pct(layer.opacity), blend_name(layer.blend_mode),
            "、".join(fx) or "—"))
    lines.append("")
    detail = text_effects(doc)
    if not detail.startswith("（"):
        lines.append("## 效果明细")
        lines.append("")
        lines.append("```")
        lines.append(detail)
        lines.append("```")
    return "\n".join(lines)


def apply_patches(doc, args):
    """按命令行参数改图层，返回 (改动条数, 错误列表)。"""
    ops, errors = 0, []

    def pick(spec):
        layer = find_layer(doc.psd, spec)
        if layer is None:
            errors.append("找不到图层：%s" % spec)
        return layer

    for spec in args.hide or []:
        layer = pick(spec)
        if layer:
            doc.set_visible(layer, False)
            ops += 1
    for spec in args.show or []:
        layer = pick(spec)
        if layer:
            doc.set_visible(layer, True)
            ops += 1
    for pair in args.opacity or []:
        if "=" not in pair:
            errors.append("--opacity 需要 名字=数值：%s" % pair)
            continue
        spec, value = pair.rsplit("=", 1)
        layer = pick(spec)
        if layer:
            try:
                doc.set_opacity(layer, int(round(float(value[:-1]) * 2.55))
                                if value.endswith("%") else int(value))
                ops += 1
            except ValueError:
                errors.append("--opacity 数值不合法：%s" % pair)
    for pair in args.blend or []:
        if "=" not in pair:
            errors.append("--blend 需要 名字=模式：%s" % pair)
            continue
        spec, mode = pair.rsplit("=", 1)
        layer = pick(spec)
        if not layer:
            continue
        mode = mode.strip().upper().replace(" ", "_").replace("-", "_")
        try:
            doc.set_blend(layer, BlendMode[mode])
            ops += 1
        except KeyError:
            errors.append("--blend 不认识的模式：%s" % mode)
    for pair in args.fx_off or []:
        layer, idx, err = _fx_target(doc, pair)
        if err:
            errors.append(err)
            continue
        doc.set_effect_enabled(layer_effects(layer)[idx], False)
        ops += 1
    for pair in args.fx_on or []:
        layer, idx, err = _fx_target(doc, pair)
        if err:
            errors.append(err)
            continue
        doc.set_effect_enabled(layer_effects(layer)[idx], True)
        ops += 1
    for spec in args.fx_opacity or []:
        parts = spec.rsplit("=", 2)
        if len(parts) != 3:
            errors.append("--fx-opacity 需要 名字=序号=数值：%s" % spec)
            continue
        layer = pick(parts[0])
        if not layer:
            continue
        try:
            idx = int(parts[1]) - 1
            fx = layer_effects(layer)
            if not 0 <= idx < len(fx):
                errors.append("%s 没有第 %s 个效果" % (parts[0], parts[1]))
                continue
            effect_descriptor(fx[idx])[Key.Opacity] = UnitFloat(
                max(0.0, min(100.0, float(parts[2]))), Unit.Percent)
            ops += 1
        except ValueError:
            errors.append("--fx-opacity 数值不合法：%s" % spec)
    return ops, errors


def _fx_target(doc, spec):
    """解析 '图层=序号'。"""
    if "=" not in spec:
        return None, -1, "效果参数需要 图层=序号：%s" % spec
    name, num = spec.rsplit("=", 1)
    layer = find_layer(doc.psd, name)
    if layer is None:
        return None, -1, "找不到图层：%s" % name
    try:
        idx = int(num) - 1
    except ValueError:
        return None, -1, "效果序号不合法：%s" % spec
    fx = layer_effects(layer)
    if not 0 <= idx < len(fx):
        return None, -1, "%s 没有第 %s 个效果" % (name, num)
    return layer, idx, None


def _demo_canvas(width, height):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([220, 200, 520, 500], fill=(80, 160, 255, 190))
    draw.ellipse([60, 60, 340, 340], fill=(255, 90, 90, 220))
    return canvas


def _add_pixel_layer(psd, image, name, opacity):
    """psd-tools 1.27 有 create_pixel_layer，1.10 没有 → 降级为单层文档。"""
    if hasattr(psd, "create_pixel_layer"):
        return psd.create_pixel_layer(image, name=name, opacity=opacity)
    return None


def build_demo(path):
    """造一份带图层效果的示例 PSD，方便没素材时先玩起来。"""
    width, height = 800, 600
    psd = PSDImage.new("RGBA", (width, height))
    red = _add_pixel_layer(psd, _demo_canvas(width, height), "Red Circle", 85)
    if red is None:
        # 老版本 psd-tools：直接拿合成图建单层文档，效果照样能挂上去
        psd = PSDImage.frompil(_demo_canvas(width, height))
        red = psd[0]
        red.name = "Red Circle"

    # 给图层挂两个效果：投影 + 描边（Photoshop 的 'lfx2' 描述符结构）。
    # 参数要写全：只给 enab/present 的“空壳效果”，读得出来但渲染器画不出东西，
    # 描边少了 PntT（填充类型）甚至会直接抛 AttributeError。
    def color(r, g, b):
        return Descriptor({b"Rd  ": Double(r), b"Grn ": Double(g), b"Bl  ": Double(b)})

    drop_shadow = Descriptor({
        b"present": Bool(True), b"enab": Bool(True),
        b"Md  ": Enumerated(b"BlnM", b"Nrml"),          # 混合模式：正常
        b"Clr ": color(0, 0, 0),                        # 阴影颜色
        b"Opct": UnitFloat(75, Unit.Percent),
        b"uglg": Bool(True),                            # 使用全局光
        b"lagl": UnitFloat(120, Unit.Angle),            # 光源角度
        b"Dstn": UnitFloat(20, Unit.Pixels),            # 偏移距离
        b"Sz  ": UnitFloat(15, Unit.Pixels),            # 模糊大小
        b"Ckmt": UnitFloat(0, Unit.Pixels),             # 杂色
        b"AntA": Bool(True), b"layerConceals": Bool(True),
    })
    drop_shadow.classID = b"DrSh"

    stroke = Descriptor({
        b"present": Bool(True), b"enab": Bool(True),
        b"Md  ": Enumerated(b"BlnM", b"Nrml"),
        b"PntT": Enumerated(b"FrFl", b"SClr"),          # 填充类型：纯色（缺这行会崩）
        b"Styl": Enumerated(b"FStl", b"Otsd"),           # 位置：外部
        b"Clr ": color(255, 60, 60),
        b"Opct": UnitFloat(80, Unit.Percent),
        b"Sz  ": UnitFloat(6, Unit.Pixels),
    })
    stroke.classID = b"FrFX"

    fx = Descriptor({b"Vrsn": Integer(1), b"masterFXSwitch": Bool(True),
                     b"DrSh": drop_shadow, b"FrFX": stroke})
    red.tagged_blocks.set_data(Tag.OBJECT_BASED_EFFECTS_LAYER_INFO, fx)

    psd.save(path)
    return path


# ---------------------------------------------------------------- TUI


class App:
    """curses 界面：左图层树，右详情，f 进效果面板。"""

    def __init__(self, doc, screen):
        self.doc = doc
        self.scr = screen
        self.cursor = 0
        self.offset = 0
        self.collapsed = set()
        self.fx_mode = False
        self.fx_cursor = 0
        self.filter_text = ""
        self.status = ""
        self.status_kind = 0
        self.quit = False

    # ---- 基础设施 ----
    def init_screen(self):
        curses.curs_set(0)
        self.scr.keypad(True)
        try:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_RED, -1)
            curses.init_pair(5, curses.COLOR_MAGENTA, -1)
            curses.init_pair(6, curses.COLOR_BLUE, -1)
        except curses.error:
            pass

    def attr(self, pair, bold=False):
        try:
            a = curses.color_pair(pair)
        except curses.error:
            a = 0
        return a | (curses.A_BOLD if bold else 0)

    def rows(self):
        rows = self.doc.rows(self.collapsed)
        if self.filter_text:
            needle = self.filter_text.lower()
            rows = [r for r in rows if needle in r[0].name.lower()
                    or needle in layer_path(r[0]).lower()]
        return rows

    def current(self):
        rows = self.rows()
        if not rows:
            return None
        self.cursor = max(0, min(self.cursor, len(rows) - 1))
        return rows[self.cursor][0]

    def flash(self, text, kind=0):
        self.status, self.status_kind = text, kind

    # ---- 绘制 ----
    def draw(self):
        scr = self.scr
        scr.erase()
        height, width = scr.getmaxyx()
        if height < 10 or width < 60:
            self._put(0, 0, "终端太小，至少 60×10", self.attr(4))
            scr.refresh()
            return

        left = max(34, int(width * 0.48))
        divider = left
        header = " %s  %d×%d  %d 层  %s" % (
            self.doc.name, self.doc.psd.size[0], self.doc.psd.size[1],
            len(walk_layers(self.doc.psd)),
            "  [筛选: %s]" % self.filter_text if self.filter_text else "")
        self._put(0, 0, fit(header, width), self.attr(1, True) | curses.A_REVERSE)

        body_top, body_bottom = 1, height - 3
        self._draw_layers(body_top, body_bottom, left, height)
        self._draw_divider(body_top, body_bottom, divider, height)
        self._draw_detail(body_top, body_bottom, divider, width, height)
        self._draw_footer(height, width)
        scr.refresh()

    def _put(self, y, x, text, attr=0):
        try:
            self.scr.addstr(y, x, text, attr)
        except curses.error:
            pass

    def _addstr_clipped(self, y, x, text, width, attr=0):
        if width <= 0:
            return
        try:
            self.scr.addstr(y, x, fit(text, width), attr)
        except curses.error:
            pass

    def _draw_layers(self, top, bottom, left, height):
        rows = self.rows()
        visible = bottom - top
        if self.cursor < self.offset:
            self.offset = self.cursor
        if self.cursor >= self.offset + visible:
            self.offset = self.cursor - visible + 1

        self._put(top - 1 if top else 0, 0, "")
        for i in range(top, bottom + 1):
            self._put(i, 0, " " * (left - 1))
        # 表头
        self._addstr_clipped(top, 1, fit("图层", 30), left - 1, self.attr(2, True))

        for idx in range(self.offset, min(len(rows), self.offset + visible)):
            layer, depth = rows[idx]
            y = top + 1 + (idx - self.offset)
            if y > bottom:
                break
            selected = idx == self.cursor
            glyph = KIND_GLYPH.get(layer.kind, "·")
            if layer.is_group():
                glyph = "▾" if id(layer) not in self.collapsed else "▸"
            prefix = "  " * depth
            eye = "●" if layer.visible else "○"
            fx = len(layer_effects(layer))
            tail = "%3d%% %s%s" % (pct(layer.opacity), blend_name(layer.blend_mode)[:6],
                                   (" fx%d" % fx) if fx else "")
            name_w = max(6, left - 3 - wlen(prefix) - 6 - wlen(tail) - 1)
            text = "%s%s%s %s" % (" ", prefix, glyph, fit(layer.name, name_w))
            line = text + tail
            attr = curses.A_REVERSE if selected else 0
            if not layer.visible:
                attr |= curses.A_DIM
            if layer.is_group():
                attr |= self.attr(5)
            if fx:
                attr |= self.attr(3)
            self._addstr_clipped(y, 1, line, left - 2, attr)

        if not rows:
            self._addstr_clipped(top + 1, 2, "（没有匹配的图层）", left - 4, curses.A_DIM)

    def _draw_divider(self, top, bottom, x, height):
        for y in range(top, bottom + 1):
            self._put(y, x - 1, "│", self.attr(6) | curses.A_DIM)

    def _draw_detail(self, top, bottom, x, width, height):
        layer = self.current()
        panel = width - x - 1
        if panel <= 8:
            return
        if layer is None:
            self._addstr_clipped(top, x, "没有选中图层", panel, curses.A_DIM)
            return

        lines = []
        lines.append(("名称", layer.name, 1))
        lines.append(("路径", layer_path(layer), 0))
        lines.append(("类型", KIND_LABEL.get(layer.kind, layer.kind), 0))
        lines.append(("显隐", "显示" if layer.visible else "隐藏", 2 if layer.visible else 4))
        lines.append(("不透明度", "%d%% (%d/255)" % (pct(layer.opacity), layer.opacity), 0))
        lines.append(("混合模式", blend_name(layer.blend_mode), 0))
        if layer.bbox:
            box = layer.bbox
            lines.append(("位置", "(%d,%d)  %d×%d" % (box[0], box[1], box[2] - box[0], box[3] - box[1]), 0))
        if layer.is_group():
            lines.append(("成员", "%d 个子层" % len(list(layer)), 0))
        try:
            clipping = bool(getattr(layer, "clipping", False))
            lines.append(("裁剪", "剪贴蒙版" if clipping else "无", 0))
        except Exception:  # noqa: BLE001
            pass
        try:
            if layer.has_mask():
                lines.append(("蒙版", "有", 3))
        except Exception:  # noqa: BLE001
            pass

        y = top
        for label, value, color in lines:
            if y > bottom:
                return
            self._addstr_clipped(y, x, fit(label, 10), panel, self.attr(2))
            self._addstr_clipped(y, x + 11, value, panel - 11,
                                 self.attr(color, color == 1))
            y += 1

        # 效果区
        fx = layer_effects(layer)
        y += 1
        if y <= bottom:
            head = "效果  %d 个" % len(fx) if fx else "效果  无"
            self._addstr_clipped(y, x, head, panel, self.attr(3, True))
            y += 1
        if not fx and y <= bottom:
            self._addstr_clipped(y, x, "（这层没有图层效果）", panel, curses.A_DIM)
        for i, effect in enumerate(fx, 1):
            if y > bottom - 1:
                if y <= bottom:
                    self._addstr_clipped(y, x, "…", panel, curses.A_DIM)
                break
            en, cn = effect_title(effect)
            mark = "●" if effect.enabled else "○"
            head = "%s%d %-15s %s" % (mark, i, en, cn)
            focused = self.fx_mode and (i - 1) == self.fx_cursor
            attr = curses.A_REVERSE if focused else (self.attr(3) if effect.enabled else curses.A_DIM)
            self._addstr_clipped(y, x, head, panel, attr)
            y += 1
            key = ", ".join("%s %s" % (k, v) for k, v in effect_attrs(effect) if k in ("混合", "不透明度"))
            if key and y <= bottom:
                self._addstr_clipped(y, x + 3, key, panel - 3, curses.A_DIM)
                y += 1

        if self.fx_mode and y <= bottom:
            y += 1
            self._addstr_clipped(y, x, "空格 开关效果   [ ] 调不透明度   Esc 返回", panel, curses.A_DIM)

    def _draw_footer(self, height, width):
        status_y = height - 3
        help_y = height - 2
        keys_y = height - 1
        status = self.status or "就绪"
        color = {0: 1, 1: 2, 2: 4}.get(self.status_kind, 1)
        self._addstr_clipped(status_y, 1, status, width - 2, self.attr(color))
        help_txt = ("↑↓ 移动  ←→ 展开/收起  空格 显隐  [ ] 不透明度  b 混合  n 改名  "
                    "f 效果  x 导出  w 保存  u 撤销  / 筛选  ? 帮助  q 退出")
        self._addstr_clipped(help_y, 1, help_txt, width - 2, curses.A_DIM)
        tip = "fx 面板：空格 开关  [ ] 透明度" if self.fx_mode else "按 f 进入效果面板"
        self._addstr_clipped(keys_y, 1, tip, width - 2, curses.A_DIM)

    # ---- 交互 ----
    def prompt(self, label):
        """行内输入，返回字符串或 None。"""
        height, width = self.scr.getmaxyx()
        curses.curs_set(1)
        curses.echo()
        try:
            self._addstr_clipped(height - 3, 1, " " * (width - 2), width - 2, 0)
            self._addstr_clipped(height - 3, 1, label, width - 2, self.attr(3, True))
            x = 1 + wlen(label) + 1
            self.scr.move(height - 3, x)
            raw = self.scr.getstr(height - 3, x, max(1, width - x - 2))
            text = raw.decode("utf-8", "ignore")
        except (curses.error, KeyboardInterrupt):
            text = ""
        finally:
            curses.noecho()
            curses.curs_set(0)
        return text

    def help_overlay(self):
        pairs = [
            ("↑↓ / jk", "上下移动"), ("←→ / hl", "收起 / 展开分组"),
            ("空格", "显示 / 隐藏当前图层"), ("[ ]", "不透明度 -10 / +10"),
            ("b", "循环切换混合模式（正片叠底等）"), ("n", "重命名当前图层"),
            ("f", "进入效果面板，逐项开关 fx"), ("x / X", "导出当前层 / 全部图层 PNG"),
            ("w / W", "保存 / 另存为 .copy.psd"), ("u", "撤销上一步修改"),
            ("/", "按名字筛选图层"), ("q", "退出（有未保存改动会提醒）"),
        ]
        height, width = self.scr.getmaxyx()
        box_w = min(width - 6, 64)
        box_h = len(pairs) + 4
        top = max(1, (height - box_h) // 2)
        left = max(1, (width - box_w) // 2)
        for y in range(top, top + box_h):
            self._addstr_clipped(y, left, " " * box_w, box_w, self.attr(6))
        self._addstr_clipped(top, left, fit(" 快捷键 ", box_w), box_w, self.attr(1, True) | curses.A_REVERSE)
        for i, (key, desc) in enumerate(pairs):
            self._addstr_clipped(top + 1 + i, left + 2, fit(key, 12), box_w - 4, self.attr(3, True))
            self._addstr_clipped(top + 1 + i, left + 15, desc, box_w - 16, 0)
        self._addstr_clipped(top + box_h - 1, left, fit(" 任意键返回 ", box_w), box_w, curses.A_DIM)
        self.scr.refresh()
        self.scr.getch()

    def run(self):
        self.init_screen()
        dirty = False
        while not self.quit:
            self.draw()
            try:
                key = self.scr.getch()
            except KeyboardInterrupt:
                break
            layer = self.current()
            rows = self.rows()

            # ---- 效果面板 ----
            if self.fx_mode:
                fx = layer_effects(layer) if layer else []
                if key in (27, ord("q")):
                    self.fx_mode = False
                    self.status = ""
                    continue
                if not fx:
                    self.fx_mode = False
                    self.flash("这层没有可操作的效果", 2)
                    continue
                if key in (curses.KEY_UP, ord("k")) and self.fx_cursor > 0:
                    self.fx_cursor -= 1
                    continue
                if key in (curses.KEY_DOWN, ord("j")) and self.fx_cursor < len(fx) - 1:
                    self.fx_cursor += 1
                    continue
                if not 0 <= self.fx_cursor < len(fx):
                    self.fx_cursor = 0
                    continue
                target = fx[self.fx_cursor]
                if key == ord(" "):
                    self.doc.set_effect_enabled(target, not target.enabled)
                    dirty = True
                    self.flash("%s → %s" % (effect_title(target)[1],
                                            "开" if target.enabled else "关"), 1)
                    continue
                if key == ord("["):
                    value = self.doc.nudge_effect_opacity(target, -10)
                    dirty = True
                    self.flash("效果不透明度 %.0f%%" % value, 1)
                    continue
                if key == ord("]"):
                    value = self.doc.nudge_effect_opacity(target, 10)
                    dirty = True
                    self.flash("效果不透明度 %.0f%%" % value, 1)
                    continue
                continue

            # ---- 主界面 ----
            if key in (ord("q"),):
                break
            if key in (curses.KEY_UP, ord("k")):
                self.cursor = max(0, self.cursor - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                self.cursor = min(max(0, len(rows) - 1), self.cursor + 1)
            elif key == curses.KEY_PPAGE:
                self.cursor = max(0, self.cursor - 10)
            elif key == curses.KEY_NPAGE:
                self.cursor = min(max(0, len(rows) - 1), self.cursor + 10)
            elif key in (curses.KEY_LEFT, ord("h")) and layer and layer.is_group():
                if id(layer) in self.collapsed:
                    self.cursor -= 1
                else:
                    self.collapsed.add(id(layer))
                    self.cursor = min(self.cursor, max(0, len(self.rows()) - 1))
            elif key in (curses.KEY_RIGHT, ord("l")) and layer and layer.is_group():
                self.collapsed.discard(id(layer))
            elif key == ord(" ") and layer:
                self.doc.set_visible(layer)
                dirty = True
                self.flash("%s：%s" % (layer.name, "显示" if layer.visible else "隐藏"), 1)
            elif key == ord("[") and layer:
                self.doc.nudge_opacity(layer, -10)
                dirty = True
                self.flash("不透明度 %d%%" % pct(layer.opacity), 1)
            elif key == ord("]") and layer:
                self.doc.nudge_opacity(layer, 10)
                dirty = True
                self.flash("不透明度 %d%%" % pct(layer.opacity), 1)
            elif key == ord("b") and layer:
                self.doc.cycle_blend(layer)
                dirty = True
                self.flash("混合模式：%s" % blend_name(layer.blend_mode), 1)
            elif key == ord("n") and layer:
                name = self.prompt("新名字：")
                if name and self.doc.rename(layer, name):
                    dirty = True
                    self.flash("已改名：%s" % name, 1)
            elif key == ord("f"):
                if layer and layer_effects(layer):
                    self.fx_mode = True
                    self.fx_cursor = 0
                else:
                    self.flash("这层没有图层效果（或该 PSD 没保存 fx 块）", 2)
            elif key == ord("x") and layer:
                out = self.doc.export_layer(layer, "psd_export")
                self.flash(("已导出 %s" % out) if out else "导出失败", 1 if out else 2)
            elif key == ord("X"):
                count = 0
                for l, _d in walk_layers(self.doc.psd):
                    if l.is_group():
                        continue
                    if self.doc.export_layer(l, "psd_export"):
                        count += 1
                self.flash("已导出 %d 个图层到 psd_export/" % count, 1)
            elif key == ord("w"):
                try:
                    target = self.doc.save()
                    dirty = False
                    self.flash("已保存 %s" % os.path.basename(target), 1)
                except Exception as err:  # noqa: BLE001
                    self.flash("保存失败：%s" % str(err)[:60], 2)
            elif key == ord("W"):
                base = os.path.splitext(self.doc.path)[0]
                target = base + ".copy.psd"
                try:
                    self.doc.save(target)
                    dirty = False
                    self.flash("已另存 %s" % os.path.basename(target), 1)
                except Exception as err:  # noqa: BLE001
                    self.flash("另存失败：%s" % str(err)[:60], 2)
            elif key == ord("u"):
                ok = self.doc.undo_last()
                dirty = ok or dirty
                self.flash("已撤销" if ok else "没有可撤销的修改", 1 if ok else 2)
            elif key == ord("/"):
                self.filter_text = self.prompt("筛选（留空清除）：") or ""
                self.cursor = 0
            elif key == ord("?"):
                self.help_overlay()
            elif key == 27:
                if self.filter_text:
                    self.filter_text = ""
                else:
                    break

        if dirty:
            height, _width = self.scr.getmaxyx()
            self._addstr_clipped(height - 3, 1, "有未保存的修改，按 y 保存 / 其它键放弃", 60, self.attr(3, True))
            self.scr.refresh()
            if self.scr.getch() in (ord("y"), ord("Y")):
                try:
                    self.doc.save()
                except Exception:  # noqa: BLE001
                    pass


# ---------------------------------------------------------------- 入口


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="PSD 图层与图层效果管理器（curses TUI + 无头 CLI）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n  python3 PSDEffectsManager.py a.psd --effects\n"
               "  python3 PSDEffectsManager.py a.psd --fx-off 'Red Circle=1' --out b.psd")
    parser.add_argument("psd", nargs="?", help="PSD 文件路径")
    parser.add_argument("--tree", action="store_true", help="打印图层树")
    parser.add_argument("--effects", action="store_true", help="打印效果明细")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--md", metavar="FILE", help="生成 Markdown 报告")
    parser.add_argument("--export", metavar="DIR", help="每层导出 PNG 到目录")
    parser.add_argument("--hide", action="append", metavar="LAYER", help="隐藏图层（可重复）")
    parser.add_argument("--show", action="append", metavar="LAYER", help="显示图层（可重复）")
    parser.add_argument("--opacity", action="append", metavar="LAYER=N", help="设置不透明度 0-255")
    parser.add_argument("--blend", action="append", metavar="LAYER=MODE", help="设置混合模式")
    parser.add_argument("--fx-off", action="append", metavar="LAYER=N", help="关闭第 N 个效果")
    parser.add_argument("--fx-on", action="append", metavar="LAYER=N", help="开启第 N 个效果")
    parser.add_argument("--fx-opacity", action="append", metavar="LAYER=N=P",
                        help="设置第 N 个效果的不透明度 0-100")
    parser.add_argument("--out", metavar="FILE", help="修改后另存到该路径")
    parser.add_argument("--demo", metavar="FILE", help="生成一份带效果的示例 PSD")
    parser.add_argument("--tui", action="store_true", help="强制进入 TUI（默认：无参数时进 TUI）")
    args = parser.parse_args(argv)

    if args.demo:
        build_demo(args.demo)
        print("已生成示例：%s" % args.demo)
        return 0

    if not args.psd:
        parser.print_help()
        return 1

    if not os.path.exists(args.psd):
        print("文件不存在：%s" % args.psd)
        return 1

    doc = Document(args.psd, PSDImage.open(args.psd))

    patches = any([args.hide, args.show, args.opacity, args.blend,
                   args.fx_off, args.fx_on, args.fx_opacity])
    if patches:
        ops, errors = apply_patches(doc, args)
        for err in errors:
            print("! %s" % err, file=sys.stderr)
        if args.out:
            doc.save(args.out)
            print("已改动 %d 处，另存到 %s" % (ops, args.out))
        else:
            doc.save()
            print("已改动 %d 处，写回 %s" % (ops, args.psd))

    # 只做批处理时不进 TUI（否则 ssh 无 tty 环境会直接 setupterm 报错）
    if patches and not args.tui and not any([args.json, args.md, args.effects, args.tree]):
        return 0

    if args.export:
        count = 0
        for layer, _depth in walk_layers(doc.psd):
            if layer.is_group():
                continue
            if doc.export_layer(layer, args.export):
                count += 1
        print("已导出 %d 个图层到 %s" % (count, args.export))

    if args.json:
        print(to_json(doc))
    elif args.md:
        with open(args.md, "w", encoding="utf-8") as fp:
            fp.write(to_markdown(doc))
        print("报告已写入 %s" % args.md)
    elif args.effects:
        print(text_effects(doc))
    elif args.tree:
        print(text_tree(doc))
    elif args.tui or not any([args.tree, args.effects, args.json, args.md]):
        curses.wrapper(lambda scr: App(doc, scr).run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
