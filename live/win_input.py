"""
Low-level Win32 SendInput relative mouse movement and left-click helper.
Works with CS2 Raw Input (`m_rawinput 1`).
"""

import ctypes
import sys

if sys.platform != "win32":
    # Allow importing on macOS/Linux for dry-run / syntax checks
    def move_relative(dx: int, dy: int) -> None:
        pass

    def set_left_button(down: bool) -> None:
        pass
else:
    PUL = ctypes.POINTER(ctypes.c_ulong)

    class MouseInput(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_ulong),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", PUL),
        ]

    class InputUnion(ctypes.Union):
        _fields_ = [("mi", MouseInput)]

    class Input(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("ii", InputUnion)]

    INPUT_MOUSE = 0
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004

    _send_input = ctypes.windll.user32.SendInput

    def move_relative(dx: int, dy: int) -> None:
        if dx == 0 and dy == 0:
            return
        extra = ctypes.c_ulong(0)
        ii = InputUnion(mi=MouseInput(int(dx), int(dy), 0, MOUSEEVENTF_MOVE, 0, ctypes.pointer(extra)))
        inp = Input(INPUT_MOUSE, ii)
        _send_input(1, ctypes.pointer(inp), ctypes.sizeof(inp))

    def set_left_button(down: bool) -> None:
        extra = ctypes.c_ulong(0)
        flag = MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP
        ii = InputUnion(mi=MouseInput(0, 0, 0, flag, 0, ctypes.pointer(extra)))
        inp = Input(INPUT_MOUSE, ii)
        _send_input(1, ctypes.pointer(inp), ctypes.sizeof(inp))
