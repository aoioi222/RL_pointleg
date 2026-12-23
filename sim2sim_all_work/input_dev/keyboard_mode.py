"""Route point-foot controls before the MuJoCo viewer receives them."""

from queue import SimpleQueue
import sys


MOTION_KEYS = {"up", "down", "left", "right", "q", "e"}
CONTROL_KEYS = MOTION_KEYS | {"z", "r", "p", "j", "space"}
CTRL_KEYS = {"ctrl", "ctrl_l", "ctrl_r"}


def windows_key(vk):
    if 0x30 <= vk <= 0x39:
        return str(vk - 0x30)
    if 0x60 <= vk <= 0x69:
        return str(vk - 0x60)
    if 0x41 <= vk <= 0x5A:
        return chr(vk).lower()
    return {
        0x1B: "esc", 0x20: "space", 0x25: "left", 0x26: "up",
        0x27: "right", 0x28: "down", 0x74: "f5", 0xBD: "-", 0x6D: "-",
        0x11: "ctrl", 0xA2: "ctrl_l", 0xA3: "ctrl_r",
    }.get(vk)


class KeyboardMode:
    def __init__(self, multi_policy, spawn_slots):
        self.enabled = False
        self.events = SimpleQueue()
        self.multi_policy = multi_policy
        self.spawn_slots = set(spawn_slots)
        self.pressed = set()
        self.captured = set()

    def route(self, key, pressed, focused=True):
        """Return whether the event belongs to Sim2Sim and queue its action."""
        if key is None:
            return False
        if not pressed:
            self.pressed.discard(key)
            captured = key in self.captured
            self.captured.discard(key)
            return focused and captured

        repeated = key in self.pressed
        self.pressed.add(key)
        if not focused:
            return False
        if repeated and key not in self.captured:
            return False
        if key == "esc":
            if not repeated:
                self.enabled = not self.enabled
                self.events.put(("mode", self.enabled))
                self.captured.add(key)
            return True
        if repeated and not self.enabled:
            return True
        if not self.enabled:
            return False

        if self.pressed & CTRL_KEYS:
            action = ("spawn", key) if key in self.spawn_slots else None
        elif self.multi_policy and key in {"1", "2", "3", "4", "5", "6"}:
            action = ("policy", key)
        elif key in CONTROL_KEYS:
            action = ("control", key)
        else:
            action = None

        if repeated and key in self.captured:
            if action is not None and action[0] == "control" and key in MOTION_KEYS:
                self.events.put(action)
            return True
        if action is None:
            return False
        self.captured.add(key)
        self.events.put(action)
        return True

    def listener(self):
        from pynput import keyboard

        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            import os

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            current_pid = os.getpid()

            def filter_event(msg, data):
                key = windows_key(data.vkCode)
                if key is not None and msg in (0x100, 0x101, 0x104, 0x105):
                    foreground_pid = wintypes.DWORD()
                    hwnd = user32.GetForegroundWindow()
                    if hwnd:
                        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(foreground_pid))
                    focused = foreground_pid.value == current_pid
                    pressed = msg in (0x100, 0x104)
                    # System key presses (Alt shortcuts) must pass to Windows.
                    if self.route(key, pressed, focused and msg in (0x100, 0x101)):
                        listener.suppress_event()
                return False

            listener = keyboard.Listener(win32_event_filter=filter_event)
            return listener

        # Retain the keyboard controls on platforms without Win32 event filtering.
        def token(key):
            name = getattr(key, "name", None)
            char = getattr(key, "char", None)
            return name or (char.lower() if char else None)

        print("Keyboard mode: native shortcut suppression is available on Windows only.")
        return keyboard.Listener(
            on_press=lambda key: self.route(token(key), True) or None,
            on_release=lambda key: self.route(token(key), False) or None,
        )
