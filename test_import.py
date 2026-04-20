#!/usr/bin/env python3
"""Quick test to verify package structure."""

import sys
from pathlib import Path

# Add project root to path
proj_root = Path(__file__).parent
sys.path.insert(0, str(proj_root))

try:
    import courtroom
    print("✓ courtroom package imported successfully")
    print(f"  Location: {courtroom.__file__}")
except Exception as e:
    print(f"✗ Failed to import courtroom: {e}")
    sys.exit(1)

try:
    from courtroom.config import Config
    print("✓ courtroom.config imported successfully")
except Exception as e:
    print(f"✗ Failed to import courtroom.config: {e}")
    sys.exit(1)

try:
    from courtroom.data.case_db import CaseDatabase
    print("✓ courtroom.data.case_db imported successfully")
except Exception as e:
    print(f"✗ Failed to import courtroom.data.case_db: {e}")
    sys.exit(1)

try:
    from courtroom.env.courtroom_env import CourtRoomEnv
    print("✓ courtroom.env.courtroom_env imported successfully")
except Exception as e:
    print(f"✗ Failed to import courtroom.env.courtroom_env: {e}")
    sys.exit(1)

print("\n✓ All imports successful!")
