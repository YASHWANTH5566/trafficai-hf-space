"""Ensures `backend/` is on sys.path so `import app...` works regardless of
which directory pytest is invoked from."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
