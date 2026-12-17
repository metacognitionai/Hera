#!/usr/bin/env python3
"""HERA navigation preparation, offline evaluation and trajectory review."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from evaluation_benchmarks.navigation_benchmark.cli import main
if __name__=="__main__":main()
