"""python scripts/build_external_pool.py {fetch,build,verify} --help (docs/external_pool.md)"""
import sys

from sa_moe.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main(["external-pool", *sys.argv[1:]]))
