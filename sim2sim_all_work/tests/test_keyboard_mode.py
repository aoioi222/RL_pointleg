import unittest
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

from sim2sim_all_work.input_dev.keyboard_mode import KeyboardMode, windows_key


class KeyboardModeTests(unittest.TestCase):
    def setUp(self):
        self.mode = KeyboardMode(True, {"1", "4", "f5", "-"})

    def tap(self, key, focused=True):
        result = self.mode.route(key, True, focused)
        self.assertEqual(self.mode.route(key, False, focused), result)
        return result

    def test_escape_cycles_and_is_debounced(self):
        self.assertFalse(self.tap("j"))
        self.assertTrue(self.mode.route("esc", True))
        self.assertTrue(self.mode.route("esc", True))
        self.assertTrue(self.mode.route("esc", False))
        self.assertEqual(self.mode.events.get_nowait(), ("mode", True))
        self.assertTrue(self.mode.events.empty())
        self.assertTrue(self.tap("j"))
        self.assertEqual(self.mode.events.get_nowait(), ("control", "j"))
        self.assertTrue(self.tap("esc"))
        self.assertEqual(self.mode.events.get_nowait(), ("mode", False))
        self.assertFalse(self.tap("j"))
        self.assertTrue(self.tap("esc"))
        self.assertEqual(self.mode.events.get_nowait(), ("mode", True))

    def test_controls_and_native_shortcuts(self):
        self.tap("esc")
        self.mode.events.get_nowait()
        for key in ("up", "down", "left", "right", "q", "e", "z", "r", "p", "j", "space"):
            self.assertTrue(self.tap(key))
            self.assertEqual(self.mode.events.get_nowait(), ("control", key))
        for key in "123456":
            self.assertTrue(self.tap(key))
            self.assertEqual(self.mode.events.get_nowait(), ("policy", key))
        self.assertFalse(self.mode.route("ctrl_l", True))
        for key in ("4", "f5", "-"):
            self.assertTrue(self.tap(key))
            self.assertEqual(self.mode.events.get_nowait(), ("spawn", key))
        self.assertFalse(self.mode.route("ctrl_l", False))
        self.assertFalse(self.tap("f1"))
        self.assertFalse(self.tap("g"))
        self.assertTrue(self.mode.events.empty())

    def test_repeats_focus_and_release_ownership(self):
        self.assertFalse(self.tap("esc", focused=False))
        self.assertFalse(self.mode.enabled)
        self.tap("esc")
        self.mode.events.get_nowait()
        self.assertFalse(self.tap("j", focused=False))
        self.assertTrue(self.mode.events.empty())
        for key in ("j", "p", "space", "1"):
            self.assertTrue(self.mode.route(key, True))
            self.assertTrue(self.mode.route(key, True))
            self.assertTrue(self.mode.route(key, False))
            self.mode.events.get_nowait()
            self.assertTrue(self.mode.events.empty())
        self.assertTrue(self.mode.route("up", True))
        self.assertTrue(self.mode.route("up", True))
        self.assertEqual(self.mode.events.get_nowait(), ("control", "up"))
        self.assertEqual(self.mode.events.get_nowait(), ("control", "up"))
        self.tap("esc")
        self.assertEqual(self.mode.events.get_nowait(), ("mode", False))
        self.assertTrue(self.mode.route("up", True))
        self.assertTrue(self.mode.route("up", False))
        self.assertFalse(self.tap("up"))
        self.assertTrue(self.mode.events.empty())

    def test_windows_virtual_keys(self):
        self.assertEqual(windows_key(0x1B), "esc")
        self.assertEqual(windows_key(0x4A), "j")
        self.assertEqual(windows_key(0x34), "4")
        self.assertEqual(windows_key(0x64), "4")
        self.assertEqual(windows_key(0x74), "f5")
        self.assertEqual(windows_key(0xA2), "ctrl_l")
        self.assertEqual(windows_key(0x20), "space")
        self.assertEqual(windows_key(0x26), "up")

    @unittest.skipUnless(sys.platform == "win32", "Win32 hook filter")
    def test_win32_filter_suppresses_only_own_window_controls(self):
        from pynput._util.win32 import SystemHook

        with patch("ctypes.WinDLL") as load_library:
            user32 = load_library.return_value
            foreground_pid = os.getpid()

            def window_pid(hwnd, result):
                result._obj.value = foreground_pid

            user32.GetWindowThreadProcessId.side_effect = window_pid
            listener = self.mode.listener()

            def event(message, vk):
                return listener._event_filter(message, SimpleNamespace(vkCode=vk))

            self.assertFalse(event(0x100, 0x4A))
            self.assertFalse(event(0x101, 0x4A))
            with self.assertRaises(SystemHook.SuppressException):
                event(0x100, 0x1B)
            with self.assertRaises(SystemHook.SuppressException):
                event(0x101, 0x1B)
            with self.assertRaises(SystemHook.SuppressException):
                event(0x100, 0x4A)
            with self.assertRaises(SystemHook.SuppressException):
                event(0x101, 0x4A)
            self.assertFalse(event(0x100, 0x47))
            self.assertFalse(event(0x101, 0x47))
            foreground_pid += 1
            self.assertFalse(event(0x100, 0x4A))
            self.assertFalse(event(0x101, 0x4A))
            self.assertEqual(self.mode.events.get_nowait(), ("mode", True))
            self.assertEqual(self.mode.events.get_nowait(), ("control", "j"))
            self.assertTrue(self.mode.events.empty())


if __name__ == "__main__":
    unittest.main()
