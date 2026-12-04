"""python scripts/train_expert.py --help"""
import sys

from sa_moe.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main(["train-expert", *sys.argv[1:]]))
