"""desktop_app.py: what the launcher looks for on the page, how it waits for the server and how it stops it."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import desktop_app  # noqa: E402

PAGE = ROOT / 'static' / 'index.html'


class Answer:
    """What urlopen gives back, as far as the launcher reads it."""

    def __init__(self, body: bytes, status: int = 200):
        self.body, self.status = body, status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, count: int) -> bytes:
        return self.body[:count]


class PageTests(unittest.TestCase):
    """The launcher knows the website by its title, and its window by the title the page gives itself."""

    def test_the_real_page_is_known_as_local_shorts(self):
        with patch.object(desktop_app, 'urlopen', return_value=Answer(PAGE.read_bytes())):
            self.assertTrue(desktop_app.page_is_local_shorts())

    def test_another_program_on_the_same_port_is_not(self):
        with patch.object(desktop_app, 'urlopen', return_value=Answer(b'<html><title>Another app</title></html>')):
            self.assertFalse(desktop_app.page_is_local_shorts())
        with patch.object(desktop_app, 'urlopen', return_value=Answer(PAGE.read_bytes(), status=500)):
            self.assertFalse(desktop_app.page_is_local_shorts())

    def test_nothing_on_the_port_is_not(self):
        with patch.object(desktop_app, 'urlopen', side_effect=ConnectionRefusedError()):
            self.assertFalse(desktop_app.page_is_local_shorts())

    def test_every_title_the_page_gives_itself_names_the_window(self):
        titles = re.findall(r'document\.title = `([^`]*)`', PAGE.read_text(encoding='utf-8'))
        made = re.search(r'function pageTitle\(\) \{ return `([^`]*)`', PAGE.read_text(encoding='utf-8'))
        self.assertTrue(titles)
        self.assertIsNotNone(made)
        for title in [*titles, made.group(1)]:
            self.assertIn(desktop_app.WINDOW_TITLE, title)

    def test_it_only_opens_this_computer(self):
        self.assertEqual(desktop_app.HOST, '127.0.0.1')
        self.assertEqual(desktop_app.URL, 'http://127.0.0.1:8000/')


class WaitTests(unittest.TestCase):
    def test_a_server_that_answers_is_waited_for(self):
        process = MagicMock()
        process.poll.return_value = None
        with patch.object(desktop_app, 'page_is_local_shorts', side_effect=[False, False, True]) as asked, \
                patch.object(desktop_app.time, 'sleep'):
            desktop_app.wait_for_server(process, Path('no-such.log'))
        self.assertEqual(asked.call_count, 3)

    def test_a_server_that_ended_says_why(self):
        process = MagicMock()
        process.poll.return_value = 1
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'desktop_app.log'
            log.write_text('x' * 5000 + '\nERROR: address already in use\n', encoding='utf-8')
            with patch.object(desktop_app, 'page_is_local_shorts', return_value=False), \
                    patch.object(desktop_app.time, 'sleep'), self.assertRaises(RuntimeError) as failed:
                desktop_app.wait_for_server(process, log)
        words = str(failed.exception)
        self.assertIn('exited before it was ready', words)
        self.assertIn('address already in use', words)
        self.assertLess(len(words), 3200)                       # the end of the log, not all of it

    def test_a_server_that_never_answers_is_given_up_after_thirty_seconds(self):
        clock = iter([0.0, 10.0, 20.0, 31.0])
        with patch.object(desktop_app, 'page_is_local_shorts', return_value=False), \
                patch.object(desktop_app.time, 'sleep'), \
                patch.object(desktop_app.time, 'monotonic', side_effect=lambda: next(clock)), \
                self.assertRaises(RuntimeError) as failed:
            desktop_app.wait_for_server(None, Path('no-such.log'))
        self.assertIn('within 30 seconds', str(failed.exception))


class StopTests(unittest.TestCase):
    def test_a_server_that_was_never_started_or_has_ended_is_left(self):
        desktop_app.stop_server(None)
        ended = MagicMock()
        ended.poll.return_value = 0
        desktop_app.stop_server(ended)
        ended.terminate.assert_not_called()

    def test_a_running_server_is_asked_to_end(self):
        process = MagicMock()
        process.poll.return_value = None
        desktop_app.stop_server(process)
        process.terminate.assert_called_once_with()
        process.kill.assert_not_called()

    def test_a_server_that_does_not_end_is_ended(self):
        process = MagicMock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired('uvicorn', 10), 0]
        desktop_app.stop_server(process)
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)


class BrowserTests(unittest.TestCase):
    def folders(self, folder: Path):
        return patch.dict(desktop_app.os.environ, {'PROGRAMFILES(X86)': str(folder / 'x86'), 'PROGRAMFILES': str(folder / 'files'),
                                                   'LOCALAPPDATA': str(folder / 'local')})

    def test_edge_is_taken_before_chrome(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            edge = folder / 'files' / 'Microsoft/Edge/Application/msedge.exe'
            chrome = folder / 'x86' / 'Google/Chrome/Application/chrome.exe'
            for browser in (edge, chrome):
                browser.parent.mkdir(parents=True)
                browser.write_bytes(b'')
            with self.folders(folder):
                self.assertEqual(desktop_app.browser_executable(), edge)
            edge.unlink()
            with self.folders(folder):
                self.assertEqual(desktop_app.browser_executable(), chrome)

    def test_a_browser_on_the_path_will_do(self):
        with tempfile.TemporaryDirectory() as name, self.folders(Path(name)), \
                patch.object(desktop_app.shutil, 'which', side_effect=lambda exe: 'C:/somewhere/chrome.exe' if exe == 'chrome.exe' else None):
            self.assertEqual(desktop_app.browser_executable(), Path('C:/somewhere/chrome.exe'))

    def test_no_browser_is_said_plainly(self):
        with tempfile.TemporaryDirectory() as name, self.folders(Path(name)), \
                patch.object(desktop_app.shutil, 'which', return_value=None), self.assertRaises(RuntimeError) as failed:
            desktop_app.browser_executable()
        self.assertIn('Edge or Google Chrome is required', str(failed.exception))


class PythonTests(unittest.TestCase):
    def test_from_the_source_it_is_the_python_that_runs_it(self):
        self.assertEqual(desktop_app.project_python(), sys.executable)

    def test_the_built_app_uses_the_projects_python_and_says_when_it_is_missing(self):
        with tempfile.TemporaryDirectory() as name, patch.object(desktop_app, 'ROOT', Path(name)), \
                patch.object(desktop_app.sys, 'frozen', True, create=True):
            with self.assertRaises(RuntimeError) as failed:
                desktop_app.project_python()
            self.assertIn('Run setup.ps1 first', str(failed.exception))
            python = Path(name) / '.venv' / 'Scripts' / 'python.exe'
            python.parent.mkdir(parents=True)
            python.write_bytes(b'')
            self.assertEqual(desktop_app.project_python(), str(python))


if __name__ == '__main__':
    unittest.main()
