"""The test modules import each other by bare name (from test_autopilot import ...), as `unittest discover -s tests`
runs them. This lets `import tests.test_thumbs` (and a discover from the project root) find them too."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
