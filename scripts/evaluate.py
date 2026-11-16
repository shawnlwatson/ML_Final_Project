#!/usr/bin/env python3
"""Evaluate a trusted local checkpoint using an explicitly selected config."""
import sys
from experiment import main

if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit('Usage: python scripts/evaluate.py CONFIG CHECKPOINT [--set KEY=VALUE ...]')
    sys.argv = [sys.argv[0], sys.argv[1], '--evaluate', sys.argv[2], *sys.argv[3:]]
    main()
