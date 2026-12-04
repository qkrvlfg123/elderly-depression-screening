"""README 수치 대조 테스트의 역방향 시험.

테스트가 8개 통과한다는 사실만으로는 그 테스트가 무언가를 실제로 막고 있는지 알 수 없다.
이 스크립트는 저장소를 임시 폴더로 복사해 README 나 결과 파일의 값을 한 곳씩 일부러
어긋나게 바꾸고, `tests/test_readme_numbers.py` 를 그대로 돌려 **FAIL 로 보고되는지** 확인한다.
보고되지 않는 변경은 테스트가 덮지 못하는 범위이므로 표에 "덮이지 않음" 으로 남긴다.

원본 파일은 바꾸지 않는다. 각 사례는 임시 폴더에서만 적용된다.

    python tests/selftest_readme_numbers.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (사례 번호, 설명, 바꿀 파일, 찾을 문자열, 바꿀 문자열)
CASES = [
    ("M01", "README 의 평가 화자 수를 바꿈", "README.md", "평가 화자 1,164명", "평가 화자 1,264명"),
    ("M02", "README 상단 핵심 결과의 AUROC 를 올림", "README.md", "앙상블 AUROC 0.661", "앙상블 AUROC 0.761"),
    ("M03", "README 의 앞 800자 AUROC 를 바꿈", "README.md", "앞 800자) 0.604", "앞 800자) 0.654"),
    ("M04", "README 의 위험군 비율을 바꿈", "README.md", "위험군 23.3%", "위험군 33.3%"),
    ("M05", "README 의 배포 등급 재현율을 올림", "README.md", "재현율 0.26", "재현율 0.46"),
    ("M06", "README 의 표시 비율을 바꿈", "README.md", "15.6%에 표시", "25.6%에 표시"),
    ("M07", "결과 파일의 앙상블 AUROC 를 낮춤", "results/report_stats.json", '"auroc": 0.6613', '"auroc": 0.5613'),
    ("M08", "결과 파일의 평가 화자 수를 바꿈", "results/report_stats.json", '"n_test": 1164', '"n_test": 1200'),
    ("M09", "결과 파일의 순열검정 p 를 유의하지 않게 바꿈", "results/report_stats.json",
     '"p_value": 0.0004997501249375312', '"p_value": 0.4'),
    ("M10", "서빙 결과의 상담 권유 재현율을 올림", "results/final_serving.json",
     '"recall": 0.2596899224806202', '"recall": 0.5596899224806202'),
]


def run_case(desc: str, rel: str, old: str, new: str) -> tuple[bool, str]:
    """임시 폴더에서 한 곳만 바꾸고 테스트를 돌려, FAIL 로 보고되는지 돌려준다."""
    tmp = Path(tempfile.mkdtemp(prefix="eds_selftest_"))
    try:
        (tmp / "tests").mkdir()
        shutil.copy(ROOT / "README.md", tmp / "README.md")
        shutil.copy(ROOT / "tests" / "test_readme_numbers.py", tmp / "tests" / "test_readme_numbers.py")
        shutil.copytree(ROOT / "results", tmp / "results")
        target = tmp / rel
        text = target.read_text(encoding="utf-8")
        if old not in text:
            return False, f"바꿀 문자열을 찾지 못했다: {old!r}"
        target.write_text(text.replace(old, new, 1), encoding="utf-8")
        proc = subprocess.run([sys.executable, str(tmp / "tests" / "test_readme_numbers.py")],
                              cwd=str(tmp), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        caught = proc.returncode != 0 and "FAIL" in (proc.stdout or "")
        first = next((ln for ln in (proc.stdout or "").splitlines() if ln.startswith("FAIL")), "")
        return caught, first[:80]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    rows = []
    for cid, desc, rel, old, new in CASES:
        caught, detail = run_case(desc, rel, old, new)
        rows.append((cid, desc, caught, detail))
    width = max(len(d) for _, d, *_ in rows)
    print("README 수치 대조 테스트의 역방향 시험\n")
    print(f"{'ID':5s} {'바꾼 내용':{width}s} 결과")
    for cid, desc, caught, detail in rows:
        print(f"{cid:5s} {desc:{width}s} {'잡힘' if caught else '덮이지 않음'}  {detail}")
    bad = [r[0] for r in rows if not r[2]]
    print(f"\n{len(rows)}개 중 {len(rows) - len(bad)}개를 테스트가 잡아냈다. "
          + (f"덮이지 않은 사례 {len(bad)}개: " + ", ".join(bad) if bad else "덮이지 않은 사례 없음."))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
