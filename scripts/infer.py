"""python scripts/infer.py --help"""
import sys

from sa_moe.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main(["infer", *sys.argv[1:]]))
