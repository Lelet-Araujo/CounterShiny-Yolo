"""Captura pixels visíveis de um monitor ou da área cliente de uma janela."""

def windows():
    try:
        import win32gui
    except ImportError:
        return []
    found = []
    def visit(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and not win32gui.IsIconic(hwnd):
            title = win32gui.GetWindowText(hwnd).strip()
            if title:
                found.append((title, hwnd))
    win32gui.EnumWindows(visit, None)
    return sorted(found, key=lambda item: item[0].lower())


def monitors():
    import mss
    with mss.mss() as screen:
        return [dict(m) for m in screen.monitors[1:]]


def region_for_window(hwnd):
    import win32gui
    if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
        raise RuntimeError('A janela foi fechada ou minimizada.')
    left, top = win32gui.ClientToScreen(hwnd, (0, 0))
    _, _, width, height = win32gui.GetClientRect(hwnd)
    if width < 8 or height < 8:
        raise RuntimeError('A janela não possui área visível.')
    return dict(left=left, top=top, width=width, height=height)


def grab(screen, source):
    import numpy as np
    kind, value = source
    region = region_for_window(value) if kind == 'window' else value
    return np.asarray(screen.grab(region))[:, :, :3].copy()


def enable_dpi():
    import sys
    if sys.platform == 'win32':
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass
