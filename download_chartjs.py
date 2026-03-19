"""
download_chartjs.py — Download Chart.js for offline HTML reports.

Run once before first use:
    python download_chartjs.py
"""
import urllib.request
from pathlib import Path

URL = "https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"
OUT = Path("_chartjs_cached.js")

if OUT.exists():
    print(f"Already cached: {OUT} ({OUT.stat().st_size:,} bytes)")
else:
    print(f"Downloading Chart.js from {URL} ...")
    urllib.request.urlretrieve(URL, str(OUT))
    print(f"Saved: {OUT} ({OUT.stat().st_size:,} bytes)")
