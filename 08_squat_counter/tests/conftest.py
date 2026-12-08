"""단계 폴더 안의 모듈(angle, squat_counter 등)을 테스트에서 import할 수 있게 경로를 추가한다."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
