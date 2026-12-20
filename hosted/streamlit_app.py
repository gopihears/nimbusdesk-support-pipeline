"""Entry point for Streamlit Community Cloud.

Runs the same app.py, with the saved knowledge base in submission/ preset in Session Setup (section 4), so a
visitor can load it in memory and ask questions without the PDF pack or any key. Its own requirements.txt
(next to this file) installs CPU-only torch; Colab keeps using the root requirements.txt.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("NIMBUS_KB_DIR", str(ROOT / "submission"))
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
