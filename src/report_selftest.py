"""`src/check_report_numbers.py` 의 역방향 시험.

실행:  python src/report_selftest.py      (데이터·모델 가중치·네트워크 불필요)

대조 도구가 "전부 일치"를 출력한다는 사실만으로는 그 도구가 무엇을 실제로 막고 있는지
알 수 없습니다. 이 스크립트는 저장소 파일을 임시 폴더로 복사해 한 곳씩 일부러 어긋나게
바꾸고, 대조 도구를 그대로 돌려 어긋남이 보고되는지 확인합니다.

보고되지 않는 변경은 대조가 덮지 못하는 범위이므로 근거와 함께 표에 남깁니다.
원본 파일은 바꾸지 않습니다. 각 사례는 임시 폴더에서만 적용됩니다.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


# ── 바꾸는 방법 ──────────────────────────────────────────────────────

def patch(tmp, rel, old, new):
    path = Path(tmp) / rel
    src = path.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"{rel}: 바꿀 대상이 1개가 아닙니다 ({src.count(old)}개)"
    path.write_text(src.replace(old, new), encoding="utf-8", newline="")


def edit_json(tmp, rel, fn):
    path = Path(tmp) / rel
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="")


def m_readme_headline(tmp):
    """핵심 결과의 AUROC 를 0.661 에서 0.681 로 바꿉니다."""
    patch(tmp, "README.md", "앙상블 AUROC 0.661 (95% CI 0.625–0.697)",
          "앙상블 AUROC 0.681 (95% CI 0.625–0.697)")


def m_readme_800(tmp):
    """핵심 수치 표의 앞 800자 신뢰구간 하한을 0.564 에서 0.524 로 바꿉니다(같은 값이 두 곳에 있어 한 곳만)."""
    patch(tmp, "README.md",
          "| 배포 4모델 앙상블, 앞 800자 | **0.604** (0.564–0.644) |",
          "| 배포 4모델 앙상블, 앞 800자 | **0.604** (0.524–0.644) |")


def m_readme_refer(tmp):
    """상담 권유 등급의 정밀도를 0.37 에서 0.47 로 바꿉니다."""
    patch(tmp, "README.md", "재현율 0.26 · 정밀도 0.37 · 특이도 0.87",
          "재현율 0.26 · 정밀도 0.47 · 특이도 0.87")


def m_readme_flagged(tmp):
    """상담 권유 표시율을 15.6% 에서 12.6% 로 바꿉니다."""
    patch(tmp, "README.md", "전체의 15.6%에 표시", "전체의 12.6%에 표시")


def m_readme_cutoff3(tmp):
    """3점 기준 AUROC 를 0.668 에서 0.688 로 바꿉니다."""
    patch(tmp, "README.md", "2점 기준 0.661, 3점 기준 0.668", "2점 기준 0.661, 3점 기준 0.688")


def m_readme_tfidf_diff(tmp):
    """앙상블과 TF-IDF 의 차이를 +0.016 에서 +0.026 으로 바꿉니다."""
    patch(tmp, "README.md", "앙상블과의 차이 +0.016", "앙상블과의 차이 +0.026")


def m_readme_speakers(tmp):
    """전체 화자 수를 5,819명 에서 5,800명 으로 바꿉니다(여러 곳 중 한 곳)."""
    patch(tmp, "README.md", "구술 데이터 5,819명을 화자 단위로 통합",
          "구술 데이터 5,800명을 화자 단위로 통합")


def m_readme_member(tmp):
    """최종 4모델 표의 배포 가중치 AUROC 한 칸을 바꿉니다."""
    patch(tmp, "README.md", "| KLUE-RoBERTa_888 | 0.646 | 0.587 | 다른 사전학습 방식 |",
          "| KLUE-RoBERTa_888 | 0.646 | 0.617 | 다른 사전학습 방식 |")


def m_serving_recall(tmp):
    """서빙 결과의 재현율을 혼동행렬과 어긋나게 바꿉니다."""
    def fix(d):
        d["inputs"]["full"]["PHQ2>=2"]["refer"]["recall"] = 0.35
    edit_json(tmp, "results/final_serving.json", fix)


def m_serving_confusion(tmp):
    """혼동행렬의 한 칸을 바꿔 합이 평가 화자 수와 어긋나게 합니다."""
    def fix(d):
        d["inputs"]["full"]["PHQ2>=2"]["refer"]["tn"] = 700
    edit_json(tmp, "results/final_serving.json", fix)


def m_serving_auroc(tmp):
    """서빙 AUROC 를 바꿔 다른 두 결과 파일과 어긋나게 합니다."""
    def fix(d):
        d["inputs"]["full"]["PHQ2>=2"]["auroc"] = 0.70
    edit_json(tmp, "results/final_serving.json", fix)


def m_serving_grade_rate(tmp):
    """등급 비율 합이 1 이 되지 않게 합니다."""
    def fix(d):
        d["inputs"]["full"]["PHQ2>=2"]["grade_rate"]["green"] = 0.60
    edit_json(tmp, "results/final_serving.json", fix)


def m_stats_positive(tmp):
    """위험군 수를 바꿔 양성률·점수 분포와 어긋나게 합니다."""
    def fix(d):
        d["data_check"]["n_positive"] = 1300
    edit_json(tmp, "results/report_stats.json", fix)


def m_stats_threshold_table(tmp):
    """임계값 표의 재현율 단조성을 깹니다."""
    def fix(d):
        rows = d["thresholds"]["raw_threshold_table"]
        rows[1]["recall"], rows[1]["tp"], rows[1]["fn"] = rows[0]["recall"] + 0.01, rows[0]["tp"] + 3, rows[0]["fn"] - 3
    edit_json(tmp, "results/report_stats.json", fix)


def m_stats_brier(tmp):
    """기준선 Brier 를 p(1-p) 가 아닌 값으로 바꿉니다."""
    def fix(d):
        d["calibration"]["brier_constant_base_rate"] = 0.25
    edit_json(tmp, "results/report_stats.json", fix)


def m_stats_subgroup_n(tmp):
    """소집단 인원을 바꿔 전체 평가 화자 수와 어긋나게 합니다."""
    def fix(d):
        for k in d["subgroups"]:
            if k.startswith("성별:"):
                d["subgroups"][k]["n"] += 10
                break
    edit_json(tmp, "results/report_stats.json", fix)


def m_stats_permutation(tmp):
    """순열검정 p 를 순열 횟수로 도달할 수 없는 값으로 바꿉니다."""
    def fix(d):
        perm = d["same_test_speakers"]["permutation_test_ensemble"]
        key = "p_value" if "p_value" in perm else "p"
        perm[key] = 1e-6
    edit_json(tmp, "results/report_stats.json", fix)


def m_baseline_split(tmp):
    """baseline_cv.json 의 평가 화자 수를 바꿔 다른 파일과 어긋나게 합니다."""
    def fix(d):
        d["same_test_speakers"]["n_test"] = 1100
    edit_json(tmp, "results/baseline_cv.json", fix)


def m_baseline_diff(tmp):
    """앙상블 - TF-IDF 차이를 두 AUROC 의 차와 어긋나게 바꿉니다."""
    def fix(d):
        d["same_test_speakers"]["final_minus_tfidf"]["diff"] = 0.05
    edit_json(tmp, "results/baseline_cv.json", fix)


def m_repro_members(tmp):
    """배포 앙상블 구성원 하나의 이름을 바꿔 재학습 기록과 어긋나게 합니다."""
    def fix(d):
        d["ensemble"]["members"][0] = "KoBigBird_9999_f"
    edit_json(tmp, "results/final_serving.json", fix)


def m_cv_fold_mean(tmp):
    """교차검증 폴드별 값을 바꿉니다(평균과 어긋나게)."""
    def fix(d):
        d["cross_validation"]["tfidf"]["per_fold"][0] = 0.40
    edit_json(tmp, "results/baseline_cv.json", fix)


def m_tfidf_ngrams(tmp):
    """TF-IDF 상위 n-gram 목록의 한 항목을 바꿉니다."""
    def fix(d):
        d["tfidf_top_ngrams"]["toward_risk"][0] = "바꾼항목"
    edit_json(tmp, "results/report_stats.json", fix)


# (ID, 바꾼 내용, 적용 함수, 기대)
CASES = [
    ("E01", "README 핵심 결과의 AUROC", m_readme_headline, "잡힘"),
    ("E02", "README 앞 800자 신뢰구간 하한", m_readme_800, "잡힘"),
    ("E03", "README 상담 권유 정밀도", m_readme_refer, "잡힘"),
    ("E04", "README 상담 권유 표시율", m_readme_flagged, "잡힘"),
    ("E05", "README 3점 기준 AUROC", m_readme_cutoff3, "잡힘"),
    ("E06", "README 앙상블-TF-IDF 차이", m_readme_tfidf_diff, "잡힘"),
    ("E07", "README 전체 화자 수(한 곳만)", m_readme_speakers, "잡힘"),
    ("E08", "README 4모델 표의 한 칸", m_readme_member, "잡힘"),
    ("E09", "서빙 재현율을 혼동행렬과 어긋나게", m_serving_recall, "잡힘"),
    ("E10", "혼동행렬 한 칸", m_serving_confusion, "잡힘"),
    ("E11", "서빙 AUROC(파일 간 교차)", m_serving_auroc, "잡힘"),
    ("E12", "등급 비율 합", m_serving_grade_rate, "잡힘"),
    ("E13", "위험군 수", m_stats_positive, "잡힘"),
    ("E14", "임계값 표의 재현율 단조성", m_stats_threshold_table, "잡힘"),
    ("E15", "기준선 Brier", m_stats_brier, "잡힘"),
    ("E16", "소집단 인원", m_stats_subgroup_n, "잡힘"),
    ("E17", "순열검정 p 를 도달 불가 값으로", m_stats_permutation, "잡힘"),
    ("E18", "baseline_cv 의 평가 화자 수", m_baseline_split, "잡힘"),
    ("E19", "앙상블-TF-IDF 차이(결과 파일)", m_baseline_diff, "잡힘"),
    ("E20", "배포 앙상블 구성원 이름", m_repro_members, "잡힘"),
    ("E21", "교차검증 폴드별 값", m_cv_fold_mean, "잡힘"),
    ("E22", "TF-IDF 상위 n-gram 목록", m_tfidf_ngrams, "덮이지 않음"),
]

# 기대를 "덮이지 않음" 으로 둔 사례의 근거.
#
# (E21 은 처음 "덮이지 않음" 이었습니다. 교차검증 폴드별 값을 아무도 보지 않는 것이 이 시험에서
#  드러나, 평균·표준편차를 폴드에서 다시 계산하는 검사를 대조 도구에 넣어 메웠습니다.)
#
# E22 (TF-IDF 상위 n-gram) - 숫자가 아닌 목록.
#   어떤 글자 조합이 위험·정상 쪽으로 기울었는지의 목록입니다. 재계산에는 원본 텍스트가
#   필요하고, README 는 일부만 예로 싣습니다. 목록을 README 와 글자 단위로 맞춰 보는 검사를
#   넣으면 덮이지만, 예시 선별이 바뀔 때마다 검사가 깨집니다.


# ── 실행 ────────────────────────────────────────────────────────────

def repo_files():
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others",
                        "--exclude-standard"], capture_output=True, text=True, encoding="utf-8")
    if r.returncode == 0 and r.stdout.strip():
        return [f for f in r.stdout.splitlines() if f.strip()]
    skip = {".git", "__pycache__", ".venv"}
    out = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            out.append(os.path.relpath(os.path.join(base, f), ROOT).replace("\\", "/"))
    return out


def make_copy(files):
    tmp = tempfile.mkdtemp(prefix="elderly_selftest_")
    for rel in files:
        src = ROOT / rel
        if not src.is_file():
            continue
        dst = Path(tmp) / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return tmp


def run_check(tmp):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, str(Path(tmp) / "src" / "check_report_numbers.py")],
                       cwd=tmp, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600)
    return r.returncode, r.stdout + r.stderr


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = repo_files()
    base = make_copy(files)
    try:
        rc, out = run_check(base)
        if rc != 0:
            print("바꾸지 않은 상태에서 이미 어긋남이 보고된다:")
            print(out[-1500:])
            return 1
    finally:
        shutil.rmtree(base, ignore_errors=True)

    rows = []
    for cid, desc, mutate, expect in CASES:
        tmp = make_copy(files)
        try:
            mutate(tmp)
            rc, out = run_check(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        first = next((ln.strip(" -") for ln in out.splitlines() if ln.startswith("  - ")), "")
        rows.append((cid, desc, expect, "잡힘" if rc else "덮이지 않음", first[:54] or "-"))

    width = max(len(d) for _, d, *_ in rows)
    print("대조 도구 역방향 시험: 일부러 어긋나게 바꿨을 때의 결과\n")
    print(f"{'ID':4s} {'바꾼 내용':{width}s} {'기대':10s} {'관측':10s} 첫 보고 내용")
    for cid, desc, expect, got, first in rows:
        print(f"{cid:4s} {desc:{width}s} {expect:10s} {got:10s} {first}")

    wrong = [r for r in rows if r[2] != r[3]]
    caught = sum(1 for r in rows if r[3] == "잡힘")
    print(f"\n{len(rows)}개 중 {caught}개를 대조가 잡아냈습니다. 기대와 다른 사례 {len(wrong)}개.")
    for cid, desc, expect, got, _ in wrong:
        print(f"  - {cid} {desc}: 기대 {expect}, 관측 {got}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
