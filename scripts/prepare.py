"""python scripts/prepare.py --help"""
import sys

from sa_moe.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main(["prepare", *sys.argv[1:]]))
