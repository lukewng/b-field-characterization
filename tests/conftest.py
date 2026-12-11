import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def rig_config():
    from coldions.config import load_config
    return load_config(ROOT / "examples" / "rig.toml")
