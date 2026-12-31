"""Run Local Shorts in a standalone Windows browser app window."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

if getattr(sys, 'frozen', False):
    executable_dir = Path(sys.executable).resolve().parent
    ROOT = next((parent for parent in (executable_dir, *executable_dir.parents)
                 if (parent / 'main.py').is_file() and (parent / 'static' / 'index.html').is_file()),
                executable_dir)
else:
    ROOT = Path(__file__).resolve().parent

HOST = '127.0.0.1'
PORT = 8000
URL = f'http://{HOST}:{PORT}/'
WINDOW_TITLE = 'Local Shorts'


def browser_executable() -> Path:
    """Find Edge or Chrome, both of which support Windows app-window mode."""
    roots = [
        Path(os.environ.get('PROGRAMFILES(X86)', 'C:/Program Files (x86)')),
        Path(os.environ.get('PROGRAMFILES', 'C:/Program Files')),
        Path(os.environ.get('LOCALAPPDATA', '')),
    ]
    candidates = [
        root / 'Microsoft/Edge/Application/msedge.exe' for root in roots
    ] + [
        root / 'Google/Chrome/Application/chrome.exe' for root in roots
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for name in ('msedge.exe', 'chrome.exe'):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise RuntimeError('Microsoft Edge or Google Chrome is required to open the desktop app.')


def page_is_local_shorts() -> bool:
    try:
        with urlopen(URL, timeout=1.0) as response:
            return response.status == 200 and b'<title>Local Shorts</title>' in response.read(16_384)
    except (OSError, URLError):
        return False


def app_window_is_open() -> bool:
    """Check for the standalone window so its local server can stop on close."""
    if os.name != 'nt':
        return False

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    found = False
    enum_callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.EnumWindows.argtypes = [enum_callback_type, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL

    def inspect_window(hwnd, _parameter):
        nonlocal found
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                title = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, title, length + 1)
                if WINDOW_TITLE in title.value:
                    found = True
                    return False
        return True

    user32.EnumWindows(enum_callback_type(inspect_window), 0)
    return found


def wait_for_server(process: subprocess.Popen | None, log_path: Path) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if page_is_local_shorts():
            return
        if process is not None and process.poll() is not None:
            detail = ''
            if log_path.is_file():
                detail = log_path.read_text(encoding='utf-8', errors='replace')[-3000:]
            raise RuntimeError(f'The local server exited before it was ready.\n{detail}'.rstrip())
        time.sleep(0.25)
    raise RuntimeError(f'The local server did not respond at {URL} within 30 seconds.')


def stop_server(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def project_python() -> str:
    if getattr(sys, 'frozen', False):
        python = ROOT / '.venv' / 'Scripts' / 'python.exe'
        if not python.is_file():
            raise RuntimeError(f'Project Python environment is missing: {python}. Run setup.ps1 first.')
        return str(python)
    return sys.executable


def main() -> int:
    if os.name != 'nt':
        print('The standalone desktop launcher is for Windows.', file=sys.stderr)
        return 1

    browser = browser_executable()
    existing_server = page_is_local_shorts()
    process = None
    log_path = ROOT / 'outputs' / 'desktop_app.log'
    log_stream = None
    try:
        if not existing_server:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_stream = log_path.open('a', encoding='utf-8')
            process = subprocess.Popen(
                [project_python(), '-m', 'uvicorn', 'main:app', '--host', HOST,
                 '--port', str(PORT), '--workers', '1', '--no-access-log'],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log_stream,
                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        wait_for_server(process, log_path)

        profile = ROOT / 'outputs' / '.desktop_edge_profile'
        browser_process = subprocess.Popen(
            [str(browser), f'--app={URL}', f'--user-data-dir={profile}', '--no-first-run'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        print('Local Shorts is opening in its own desktop window. Close that window to exit.')

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not app_window_is_open():
            if browser_process.poll() is not None and not app_window_is_open():
                raise RuntimeError('The browser closed before the Local Shorts app window appeared.')
            time.sleep(0.25)
        if not app_window_is_open():
            raise RuntimeError('The Local Shorts app window did not appear within 30 seconds.')

        while app_window_is_open():
            time.sleep(0.5)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        message = f'[DESKTOP] ERROR: {exc}'
        print(message, file=sys.stderr)
        if getattr(sys, 'frozen', False):
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open('a', encoding='utf-8') as log:
                    log.write(message + '\n')
            except OSError:
                pass
        return 1
    finally:
        if log_stream is not None:
            log_stream.close()
        stop_server(process)


if __name__ == '__main__':
    raise SystemExit(main())
