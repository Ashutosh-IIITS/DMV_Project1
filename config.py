"""Project-wide settings. CHANGE ROLL_NO to your University Roll Number."""
import os
ROLL_NO = 12413043   # Ashutosh Maurya, University Roll No (used as random seed)
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
REAL_DIR = os.path.join(DATA_DIR, "real")
OUT_DIR = os.path.join(ROOT, "outputs")
