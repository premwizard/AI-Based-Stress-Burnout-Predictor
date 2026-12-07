"""Privacy enforcement utilities: key anonymization and sensitive-window detection."""

from __future__ import annotations

import ctypes
import sys
from typing import Any

from app.schemas import KeyCategory

_NAVIGATION_KEYS = frozenset(
    {"up", "down", "left", "right", "home", "end", "page_up", "page_down", "tab", "esc", "escape"}
)
_MODIFIER_KEYS = frozenset(
    {
        "shift",
        "shift_l",
        "shift_r",
        "ctrl",
        "ctrl_l",
        "ctrl_r",
        "alt",
        "alt_l",
        "alt_r",
        "alt_gr",
        "cmd",
        "cmd_l",
        "cmd_r",
        "caps_lock",
        "num_lock",
        "scroll_lock",
    }
)
_FUNCTION_KEYS = frozenset({f"f{i}" for i in range(1, 25)})


def classify_key_name(key_name: str | None) -> KeyCategory:
    """
    Map a raw key name or single character to an abstract KeyCategory.
    Raw character values are never returned or stored.
    """
    if not key_name:
        return KeyCategory.OTHER

    if key_name == " ":
        return KeyCategory.SPACE
    if key_name in {"\n", "\r"}:
        return KeyCategory.ENTER

    normalized = key_name.strip().lower()
    if len(normalized) == 1:
        if normalized.isalpha():
            return KeyCategory.ALPHA
        if normalized.isdigit():
            return KeyCategory.DIGIT
        return KeyCategory.PUNCTUATION

    # Handle pynput-style names (e.g., "Key.backspace" -> "backspace")
    if normalized.startswith("key."):
        normalized = normalized[4:]

    if normalized == "space":
        return KeyCategory.SPACE
    if normalized == "backspace":
        return KeyCategory.BACKSPACE
    if normalized == "delete":
        return KeyCategory.DELETE
    if normalized in {"enter", "return"}:
        return KeyCategory.ENTER
    if normalized in _NAVIGATION_KEYS:
        return KeyCategory.NAVIGATION
    if normalized in _MODIFIER_KEYS:
        return KeyCategory.MODIFIER
    if normalized in _FUNCTION_KEYS:
        return KeyCategory.FUNCTION

    return KeyCategory.OTHER


def classify_pynput_key(key: Any) -> tuple[KeyCategory, str]:
    """
    Classify a pynput key object into (KeyCategory, ephemeral_token_id).
    ephemeral_token_id is used only in RAM to pair press/release dwell time
    and is never persisted.
    """
    char = getattr(key, "char", None)
    vk = getattr(key, "vk", None)
    name = getattr(key, "name", None)

    if char is not None:
        category = classify_key_name(char)
    elif name is not None:
        category = classify_key_name(name)
    elif vk is not None:
        # Windows virtual key codes for A-Z (0x41-0x5A) and 0-9 (0x30-0x39)
        if 0x41 <= vk <= 0x5A:
            category = KeyCategory.ALPHA
        elif 0x30 <= vk <= 0x39:
            category = KeyCategory.DIGIT
        else:
            category = KeyCategory.OTHER
    else:
        category = KeyCategory.OTHER

    token_id = f"vk:{vk}" if vk is not None else f"name:{name or id(key)}"
    return category, token_id


def is_sensitive_window(window_title: str, keywords: tuple[str, ...]) -> bool:
    """Return True if the active window title indicates a password manager or private session."""
    if not window_title:
        return False
    lowered = window_title.lower()
    return any(kw.lower() in lowered for kw in keywords if kw)


def get_active_window_title() -> str:
    """Retrieve the foreground window title on Windows safely; returns '' elsewhere."""
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        return buffer.value
    except Exception:
        return ""
