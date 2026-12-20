#!/usr/bin/env python3
"""Extract the inline <script> of ui/index.html and run `node --check` on it.

Run: python -I tools/misti/tests/check_page_js.py   (needs node on PATH)
Written by an AI agent (Claude).
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

page = (Path(__file__).resolve().parent.parent / "ui" / "index.html").read_text(encoding="utf-8")
scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
if not scripts:
    sys.exit("no inline script found")
node = shutil.which("node")
if not node:
    sys.exit("node not found")
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "page.js"
    p.write_text("\n".join(scripts), encoding="utf-8")
    r = subprocess.run([node, "--check", str(p)], capture_output=True, text=True)
    print(r.stdout + r.stderr, end="")
    print("page JS syntax: " + ("OK" if r.returncode == 0 else "FAIL"))
    sys.exit(r.returncode)
