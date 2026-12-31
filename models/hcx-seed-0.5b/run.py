"""이 폴더의 모델로 점검 -> 스모크 -> 학습 -> 평가. 단계 설명은 src/pipeline.py 참고."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from pipeline import main  # noqa: E402

if __name__ == "__main__":
    main(HERE / "config.yaml")
