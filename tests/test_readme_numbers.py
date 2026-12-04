"""README 의 핵심 수치가 results/ 의 결과 파일에서 그대로 재현되는지 확인한다.

README 를 고치면서 수치만 옮겨 적다가 결과 파일과 어긋나는 일을 막는 것이 목적이다.
표준 라이브러리만 쓰므로 추가 설치 없이 실행할 수 있다.

    python tests/test_readme_numbers.py     # 단독 실행
    python -m pytest tests                  # pytest 가 있으면
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _json(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


STATS = _json("report_stats.json")
SERVING = _json("final_serving.json")
TEST_SET = STATS["same_test_speakers"]
ENSEMBLE_FULL = TEST_SET["4모델 앙상블 (전체 텍스트)"]
ENSEMBLE_800 = TEST_SET["4모델 앙상블 (앞 800자)"]


def _find(pattern: str) -> re.Match:
    m = re.search(pattern, README)
    assert m is not None, f"README 에서 다음 패턴을 찾지 못했다: {pattern}"
    return m


def test_data_scale_matches_results():
    """데이터 규모(화자 5,819명 · 위험군 비율)가 데이터 점검 결과와 같아야 한다."""
    assert STATS["data_check"]["n_speakers"] == 5819, STATS["data_check"]["n_speakers"]
    assert "5,819명" in README
    rate = STATS["data_check"]["positive_rate"]
    assert round(rate * 100, 1) == 23.3, rate
    assert "위험군 23.3%" in README


def test_eval_set_size_matches_results():
    """평가 화자 수와 위험군 수가 결과 파일과 같아야 한다."""
    assert TEST_SET["n_test"] == 1164, TEST_SET["n_test"]
    assert TEST_SET["n_test_positive"] == 258, TEST_SET["n_test_positive"]
    # 평가 화자 수는 README 여러 곳에 나온다. 한 곳만 보면 다른 곳이 어긋나도 지나가므로 전부 모아서 본다.
    mentions = set(re.findall(r"평가 화자 ([\d,]+)명", README))
    assert mentions == {"1,164"}, mentions
    assert "평가 화자 1,164명, 위험군 258명" in README
    assert SERVING["n_test"] == TEST_SET["n_test"], "두 결과 파일의 평가 화자 수가 어긋난다"


def test_readme_headline_auroc_matches_results():
    """상단 핵심 결과 줄의 AUROC 가 결과 파일과 같고, 표기한 신뢰구간이 그 값을 감싸야 한다.

    신뢰구간 경계의 소수 셋째 자리는 결과 파일과 어긋나는 지점이 있어(문서 표기 기준 미정)
    경계값 일치까지는 검사하지 않는다. 감싸는지와 폭이 결과 파일과 가까운지만 본다.
    """
    m = _find(r"앙상블 AUROC (\d\.\d{3}) \(95% CI (\d\.\d{3})[–-](\d\.\d{3})\)")
    auroc, lo, hi = (float(x) for x in m.groups())
    assert round(ENSEMBLE_FULL["auroc"], 3) == auroc, (ENSEMBLE_FULL["auroc"], auroc)
    assert lo < auroc < hi, (lo, auroc, hi)
    src_lo, src_hi = ENSEMBLE_FULL["ci95"]
    assert abs(src_lo - lo) <= 0.003 and abs(src_hi - hi) <= 0.003, ((src_lo, src_hi), (lo, hi))


def test_readme_headline_short_input_auroc_matches_results():
    """앞 800자 AUROC 가 결과 파일과 같고, 전체 텍스트보다 낮아야 한다."""
    m = _find(r"앞 800자\) (\d\.\d{3}) \((\d\.\d{3})[–-](\d\.\d{3})\)")
    auroc, lo, hi = (float(x) for x in m.groups())
    assert round(ENSEMBLE_800["auroc"], 3) == auroc, (ENSEMBLE_800["auroc"], auroc)
    assert lo < auroc < hi, (lo, auroc, hi)
    assert ENSEMBLE_800["auroc"] < ENSEMBLE_FULL["auroc"], "입력이 짧을 때 더 낮다는 서술과 어긋난다"


def test_readme_core_number_table_matches_results():
    """핵심 수치 표의 배포 앙상블 두 줄이 결과 파일과 같아야 한다."""
    rows = re.findall(r"\| 배포 4모델 앙상블, (전체 텍스트|앞 800자) \| \*\*(\d\.\d{3})\*\* \(95% CI |"
                      r"\| 배포 4모델 앙상블, (전체 텍스트|앞 800자) \| \*\*(\d\.\d{3})\*\* \(", README)
    found = {(r[0] or r[2]): float(r[1] or r[3]) for r in rows}
    assert set(found) == {"전체 텍스트", "앞 800자"}, found
    assert found["전체 텍스트"] == round(ENSEMBLE_FULL["auroc"], 3), found
    assert found["앞 800자"] == round(ENSEMBLE_800["auroc"], 3), found


def test_permutation_test_supports_readme_claim():
    """README 의 "순열검정 p < 0.001" 주장이 결과 파일의 p 값과 맞아야 한다."""
    p = STATS["same_test_speakers"]["permutation_test_ensemble"]["p_value"]
    assert p < 0.001, p
    assert "p < 0.001" in README


def test_deployed_grade_metrics_match_serving_result():
    """배포 등급 "상담 권유" 의 재현율·표시 비율이 서빙 결과와 같아야 한다."""
    refer = SERVING["inputs"]["full"]["PHQ2>=2"]["refer"]
    assert round(refer["recall"], 2) == 0.26, refer["recall"]
    assert round(refer["flagged_rate"] * 100, 1) == 15.6, refer["flagged_rate"]
    # 재현율 표기도 결과 표와 판정 표 두 곳에 나온다. 둘 다 서빙 결과와 같아야 한다.
    mentions = (re.findall(r"재현율 (\d\.\d+) · 정밀도", README)
                + re.findall(r"상담 권유 재현율 (\d\.\d+)", README))
    assert len(mentions) >= 2, f"README 에서 상담 권유 재현율 표기를 2곳 찾지 못했다 ({mentions})"
    for value in mentions:
        assert float(value) == round(refer["recall"], 2), (value, refer["recall"])
    assert "15.6%에 표시" in README


def test_demographics_only_baseline_is_weaker_than_text_model():
    """인구학 변수만 쓴 모델이 텍스트 앙상블보다 낮아야 한다(README 결론 1의 근거)."""
    demo = TEST_SET["인구학 변수"]["auroc"]
    assert demo < ENSEMBLE_FULL["auroc"], (demo, ENSEMBLE_FULL["auroc"])
    assert round(demo, 3) == 0.564, demo
    assert "0.564" in README


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
