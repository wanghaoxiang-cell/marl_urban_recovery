from __future__ import annotations

import os, sys

# allow running from anywhere
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.main_train import main

if __name__ == "__main__":
    main()
