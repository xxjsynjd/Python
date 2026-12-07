#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bsod.py —— Windows 蓝屏(BSOD)风格终端报错界面

把缺值 / 类型 / 未捕获异常统一渲染成蓝屏画面：
  :( 你的设备遇到问题，需要立即重新启动程序。
  我们只收集某些错误信息，然后立即为您重新启动。
  <终端二维码(扫码跳转 B 站空间)>
  STOP_CODE: <错误码>
  如有任何疑问，请致电：<热线>

依赖：仅标准库；二维码渲染可选 qrcode 库，未安装时降级打印链接文本。
"""

import shutil
import sys

# 扫码跳转地址（B 站空间）
BSOD_URL = "https://space.bilibili.com/3493107893012794"

# 蓝屏底部联系热线
BSOD_HOTLINE = "如有任何疑问，请致电：13656275846"

# 蓝屏底色（青蓝 cyan-blue，真彩色 RGB，白字）
_BG_RGB = (0, 125, 156)

# ANSI 样式（青蓝底白字，模拟 Win10/11 蓝屏）
_ANSI_BLUE = (f"\033[48;2;{_BG_RGB[0]};{_BG_RGB[1]};{_BG_RGB[2]};97m")
_ANSI_RESET = "\033[0m"

# 常见异常 → 蓝屏停止代码（大写下划线风格）
_CODE_MAP = {
    "KeyError": "KEY_ERROR",
    "IndexError": "INDEX_ERROR",
    "TypeError": "TYPE_ERROR",
    "ValueError": "VALUE_ERROR",
    "AttributeError": "ATTRIBUTE_ERROR",
    "NameError": "NAME_ERROR",
    "FileNotFoundError": "FILE_NOT_FOUND",
    "FileExistsError": "FILE_EXISTS",
    "PermissionError": "ACCESS_DENIED",
    "ZeroDivisionError": "DIVIDE_BY_ZERO",
    "ImportError": "LIBRARY_IMPORT_ERROR",
    "ModuleNotFoundError": "LIBRARY_IMPORT_ERROR",
    "LibraryImportError": "LIBRARY_IMPORT_ERROR",
    "RuntimeError": "RUNTIME_FAULT",
    "OSError": "IO_DEVICE_ERROR",
    "CriticalSoftwareNotFoundError": "CRITICAL_SOFTWARE_NOTFOUND",
    "AudioError": "AUDIO_ERROR",
}


class CriticalSoftwareNotFoundError(RuntimeError):
    """关键外部软件 / 依赖未安装或不在 PATH 时抛出（如 ffmpeg、ffprobe、mpv）。"""


class AudioError(RuntimeError):
    """音频解码 / 读取 / 处理失败时抛出（文件可打开但音频流异常、解码失败、无有效音频）。"""


class LibraryImportError(ImportError):
    """第三方库 / 模块导入失败时抛出。"""


def require_software(*names):
    """检测外部可执行软件是否在 PATH 中；缺失则抛 CriticalSoftwareNotFoundError。

    :param names: 可执行文件名，如 require_software("ffmpeg", "ffprobe")
    """
    missing = [n for n in names if not shutil.which(n)]
    if missing:
        raise CriticalSoftwareNotFoundError(
            "未找到关键软件: " + ", ".join(missing))


def _disp_width(text):
    """按终端显示宽度估算：中文/全角记 2，其余记 1。"""
    w = 0
    for ch in text:
        w += 2 if ord(ch) > 0x2E7F else 1
    return w


def _center(text, width):
    pad = max(0, (width - _disp_width(text)) // 2)
    return " " * pad + text


def _qr_lines(url):
    """用 qrcode 生成半色块字符画；库缺失或失败返回 None。"""
    try:
        import qrcode
    except ImportError:
        return None
    try:
        qr = qrcode.QRCode(border=1, box_size=1,
                           error_correction=qrcode.constants.ERROR_CORRECT_M)
        qr.add_data(url)
        qr.make(fit=True)
        matrix = qr.get_matrix()
        return ["".join("██" if cell else "  " for cell in row) for row in matrix]
    except Exception:
        return None


def stop_code_for(exc):
    """根据异常实例/类型返回蓝屏停止代码。"""
    name = type(exc).__name__ if not isinstance(exc, str) else exc
    return _CODE_MAP.get(name, name.upper().replace(" ", "_"))


def render(stop_code, detail="", url=BSOD_URL, stream=None):
    """渲染一屏蓝屏报错。

    :param stop_code: 停止代码字符串，如 KEY_ERROR
    :param detail: 一行附加说明（异常简述），可空
    :param url: 二维码跳转地址
    :param stream: 输出流，默认 stderr
    """
    stream = stream or sys.stderr
    try:
        size = shutil.get_terminal_size((78, 24))
        cols, rows = size.columns, size.lines
    except Exception:
        cols, rows = 78, 24
    width = max(40, min(cols, 100))

    use_color = bool(getattr(stream, "isatty", lambda: False)())
    qr = _qr_lines(url)

    content = []
    content.append("")
    content.append("  :(")
    content.append("")
    content.append("  你的设备遇到问题，需要立即重新启动程序。")
    content.append("  我们只收集某些错误信息，然后立即为您重新启动。")
    content.append("")

    if qr:
        for row in qr:
            content.append(_center(row, width))
    else:
        content.append(_center(url, width))
    content.append("")
    content.append(f"  STOP_CODE: {stop_code}")
    if detail:
        # 简述截断到一行，避免 traceback 刷屏
        detail = str(detail).strip().splitlines()[0]
        content.append(f"  详细信息: {detail[:width - 14]}")
    content.append("")
    content.append(f"  {BSOD_HOTLINE}")

    # 整屏铺满青蓝背景：每行背景色 + 空格补齐到行宽，避免露出终端默认底色
    def _fill(line):
        if not use_color:
            return line
        pad = max(0, width - _disp_width(line))
        return _ANSI_BLUE + line + " " * pad + _ANSI_RESET

    lines = [_fill(l) for l in content]
    while len(lines) < rows:
        lines.append(_fill(""))

    # 清屏后输出
    if use_color:
        stream.write("\033[2J\033[H")
    stream.write("\n".join(lines) + "\n")
    stream.flush()


def _excepthook(exc_type, exc_value, _tb):
    # 中断(Ctrl+C)保留默认行为
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, _tb)
        return
    # 正常退出(退出码 0 / None)走默认；非零退出（含 argparse 缺参 code=2、自检退出）走蓝屏
    if issubclass(exc_type, SystemExit):
        code = getattr(exc_value, "code", 0)
        if code in (0, None) or code is True:
            sys.__excepthook__(exc_type, exc_value, _tb)
            return
        detail = "" if code is True else str(code)
        render("ARGUMENT_REQUIRED" if code == 2 else "RUNTIME_EXIT", detail=detail)
        return
    render(stop_code_for(exc_value), detail=exc_value)


def install():
    """注册全局未捕获异常钩子：未处理异常走蓝屏界面，不再打印 traceback。"""
    sys.excepthook = _excepthook


def guard(fn):
    """包裹入口主函数。

    CPython 不会对 SystemExit 调用 excepthook，argparse 缺参 / raise SystemExit
    这类退出会绕过蓝屏；这里在主函数外层捕获 SystemExit：退出码 0 走正常退出，
    非零退出码渲染蓝屏后再以原退出码退出。普通异常继续向上抛，由 excepthook 处理。
    """
    try:
        fn()
    except SystemExit as e:
        code = getattr(e, "code", 0)
        if code in (0, None) or code is True:
            sys.exit(code)
        render("ARGUMENT_REQUIRED" if code == 2 else "RUNTIME_EXIT",
               detail="" if code is True else str(code))
        sys.exit(code)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    # 自检：模拟一次缺值报错
    install()
    _demo = {"a": 1}
    print(_demo["missing_key"])  # 触发 KeyError → 蓝屏
