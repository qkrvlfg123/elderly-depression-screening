"""재실행 일치 확인 — 같은 입력으로 두 번 돌려 같은 결과가 나오는지 봅니다.

실행
    python src/repro_check.py                                  # 데이터 없이 되는 범위만
    python src/repro_check.py --csv speakers.csv               # 통계·그림 단계 전체를 두 번
    python src/repro_check.py --csv speakers.csv --write-report

왜 두 번 돌리는지
    seed 를 박는 것이 목적이 아니라 "같은 입력에 같은 결과"가 목적입니다. seed 가 박혀
    있어도 사전 순회 순서나 경로가 결과에 섞이면 재실행에서 값이 흔들립니다. 그래서
    두 번째 실행은 조건을 하나 바꿉니다. PYTHONHASHSEED 를 다른 값으로 두고 출력
    폴더 경로도 다르게 합니다.

비교 범위
    --csv 를 준 경우
      06_report_figures.py 를 두 번 돌려 report_stats.json 전체를 비교합니다.
      부트스트랩 2,000회·순열검정 2,000회·하위집단·보정곡선·모델 간 일치도가 모두 들어 있습니다.
      커밋된 results/report_stats.json 과도 맞춰 봅니다.
    --csv 가 없는 경우
      check_report_numbers.py 를 두 조건으로 돌려 판정과 출력이 같은지 봅니다.

덮지 못하는 범위
    4모델 학습(02)은 GPU 로 모델당 1~7시간이고 가중치를 저장소에 올리지 않아 이 비교에
    넣지 않습니다. 학습 당시 torch·transformers 버전 기록도 남아 있지 않습니다. 그림(PNG)은
    생성 시각이 바이트에 섞여 재실행마다 달라지므로 비교하지 않습니다.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, cwd, hashseed):
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(hashseed)
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"
    p = subprocess.run([sys.executable, *cmd], cwd=str(cwd), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout, p.stderr


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def compare(a, b, label, bad):
    fa, fb = flatten(a), flatten(b)
    keys = sorted(set(fa) | set(fb))
    wrong = [k for k in keys if fa.get(k, "<없음>") != fb.get(k, "<없음>")]
    if wrong:
        bad.append(f"{label}: {len(wrong)}/{len(keys)}개 항목이 다름")
        for k in wrong[:20]:
            bad.append(f"    {k}: {fa.get(k, '<없음>')} vs {fb.get(k, '<없음>')}")
    return len(keys), wrong


def versions():
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "matplotlib"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "(없음)"
    return out


def without_data(bad, report):
    outs = []
    for hashseed in ("0", "12345"):
        d = Path(tempfile.mkdtemp(prefix="repro_nodata_"))
        try:
            rc, so, se = run([str(ROOT / "src" / "check_report_numbers.py")], d, hashseed)
            outs.append((rc, so.strip()))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    if outs[0] != outs[1]:
        bad.append("check_report_numbers.py 의 판정이나 출력이 조건에 따라 달라짐")
        bad.append(f"    {outs[0]}\n    vs\n    {outs[1]}")
    elif outs[0][0] != 0:
        # 두 실행이 서로 같아도 검사 자체가 실패(0 아님)했다면 통과로 적으면 안 됩니다.
        bad.append(f"check_report_numbers.py 가 두 조건에서 똑같이 실패함(종료 코드 {outs[0][0]}) "
                   "- 문서 수치와 커밋된 결과가 어긋난 상태다")
    else:
        report.append("check_report_numbers.py 를 두 조건(PYTHONHASHSEED 0/12345, 서로 다른 작업 "
                      "폴더)으로 돌려 종료 코드 0 와 출력 일치")


def with_data(csv, pred_dir, bad, report):
    csv = Path(csv).resolve()
    if not csv.is_file():
        bad.append(f"화자 CSV 를 찾지 못함: {csv}")
        return False
    pred_dir = Path(pred_dir).resolve()
    if not pred_dir.is_dir():
        bad.append(f"화자별 예측 폴더를 찾지 못함: {pred_dir}")
        return False

    tmp = Path(tempfile.mkdtemp(prefix="repro_"))
    runs = {}
    try:
        for name, hashseed in (("A", "0"), ("B", "12345")):
            d = tmp / f"run{name}_{hashseed}"
            (d / "figs").mkdir(parents=True)
            out = d / "report_stats.json"
            rc, so, se = run([str(ROOT / "src" / "06_report_figures.py"),
                              "--csv", str(csv), "--pred-dir", str(pred_dir),
                              "--fig-dir", str(d / "figs"), "--out", str(out)],
                             ROOT / "src", hashseed)
            if rc != 0:
                bad.append(f"run{name} 06_report_figures.py 실패(코드 {rc})\n{se[-1200:]}")
                return False
            runs[name] = json.loads(out.read_text(encoding="utf-8"))
            print(f"  run{name} 완료 (PYTHONHASHSEED={hashseed}, 출력 {d.name})")

        n, wrong = compare(runs["A"], runs["B"], "report_stats.json", bad)
        if not wrong:
            report.append(f"06_report_figures.py 2회 실행 — report_stats.json {n}개 항목 일치 "
                          "(부트스트랩 2,000회·순열검정 2,000회·하위집단·보정곡선 포함)")

        committed = json.loads((ROOT / "results" / "report_stats.json").read_text(encoding="utf-8"))
        fa, fb = flatten(runs["A"]), flatten(committed)
        keys = sorted(set(fa) | set(fb))
        # env.* 는 결과를 만든 환경을 적어 둔 메타데이터이지 결과값이 아닙니다. 값 비교에서
        # 빼고 따로 적습니다. 넣어 두면 환경이 다를 때마다 "값이 다름"이 줄줄이 잡혀
        # 정작 봐야 할 수치 차이가 묻힙니다.
        env_c = {k[4:]: v for k, v in fb.items() if k.startswith("env.")}
        env_n = {k[4:]: v for k, v in fa.items() if k.startswith("env.")}
        if env_c or env_n:
            moved_env = sorted(k for k in set(env_c) | set(env_n) if env_c.get(k) != env_n.get(k))
            report.append("환경 기록 - 커밋본과 "
                          + ("같음" if not moved_env else
                             "다름: " + ", ".join(f"{k} {env_c.get(k, '<없음>')}→{env_n.get(k, '<없음>')}"
                                                  for k in moved_env))
                          + " (값 비교에서는 제외)")
        keys = [k for k in keys if not k.startswith("env.")]
        off = [k for k in keys if fa.get(k, "<없음>") != fb.get(k, "<없음>")]
        if off:
            # 커밋된 수치가 지금 코드에서 다시 나오지 않는 상태이므로 미달로 셉니다.
            # 먼저 의심할 것은 라이브러리 버전 차이. 버전이 바뀐 것이 원인이면
            # 그 버전에서 다시 만든 값으로 커밋본을 갱신하고 근거를 남길 것.
            bad.append(f"커밋된 results/report_stats.json 과 {len(off)}/{len(keys)}개 항목이 다름"
                       " - 커밋된 수치가 지금 코드에서 다시 나오지 않습니다"
                       f" (이번 실행 환경: {versions()})")
            for k in off[:15]:
                bad.append(f"    {k}: 커밋 {fb.get(k, '<없음>')} / 이번 {fa.get(k, '<없음>')}")
        else:
            report.append(f"커밋된 results/report_stats.json 과 {len(keys)}개 항목 전부 일치")
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="화자 단위 CSV(저장소에 없음)")
    ap.add_argument("--pred-dir", default=str(ROOT / "results" / "preds"),
                    help="화자별 예측 폴더(저장소에 없음)")
    ap.add_argument("--write-report", action="store_true", help="results/repro_report.md 를 갱신")
    ap.add_argument("--selftest", action="store_true",
                    help="이 검사 자체의 역방향 시험 - 일부러 고장 내고 미달이 뜨는지 봅니다")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    bad, report = [], []
    print("=== 재실행 일치 확인 ===")
    v = versions()
    print("환경: " + " · ".join(f"{k} {x}" for k, x in v.items()))

    print("\n[데이터 없이 되는 범위]")
    without_data(bad, report)

    if args.csv:
        print("\n[화자 CSV 와 예측으로 통계 단계를 두 번]")
        with_data(args.csv, args.pred_dir, bad, report)
    else:
        report.append("화자 CSV 를 주지 않아 통계 단계 재실행은 건너뜀")

    print("\n=== 결과 ===")
    for line in report:
        print("  " + line)
    if bad:
        print("\n=== 어긋난 항목 ===")
        for line in bad:
            print("  " + line)
        print(f"\n재실행 일치 실패 — {len(bad)}건")
    else:
        print("\n재실행 일치 확인됨")

    if args.write_report:
        from datetime import date
        md = ROOT / "results" / "repro_report.md"
        lines = [
            "# 재실행 일치 확인 결과", "",
            f"확인 날짜 {date.today().isoformat()}. 생성 도구 `src/repro_check.py`.", "",
            "같은 입력으로 두 번 실행해 산출을 비교한 기록입니다. 두 번째 실행은 조건을 하나 "
            "바꿔, `PYTHONHASHSEED` 를 다른 값으로 두고 출력 폴더 경로도 다르게 둡니다.", "",
            "## 환경", "", "| 항목 | 값 |", "| --- | --- |",
            *[f"| {k} | {x} |" for k, x in v.items()], "",
            "## 비교 결과", "", *[f"- {line}" for line in report], "",
        ]
        if bad:
            lines += ["## 어긋난 항목", "", *[f"- {line}" for line in bad], ""]
        lines += [
            "## 덮지 못한 범위", "",
            "- 4모델 학습(`02_train_final.py`)은 GPU 로 모델당 1~7시간이고 가중치를 저장소에 "
            "올리지 않아 비교 대상이 아닙니다. 학습 당시 torch·transformers 버전 기록도 남아 있지 않습니다.",
            "- 문장 분리(`01_preprocess_kssds.py`)는 KSSDS 가 별도 환경을 요구해 넣지 않습니다.",
            "- 그림 파일(PNG)은 생성 시각이 바이트에 섞여 재실행마다 달라지므로 비교하지 않습니다.",
            "",
        ]
        md.write_text("\n".join(lines), encoding="utf-8")
        print(f"\n기록: {md}")

    return 1 if bad else 0



# ---------------------------------------------------------------- 이 검사의 역방향 시험

SELFTEST_CHECKER = "src/check_report_numbers.py"   # without_data 가 두 조건으로 돌리는 대조 도구
SELFTEST_SELF = "src/repro_check.py"     # 이 파일의 저장소 안 경로


def _selftest_copy(dst):
    """git 이 추적하는 파일만 복사합니다. 데이터·가상환경·.git 은 빠집니다."""
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"],
                         capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        raise RuntimeError("git ls-files 실패 - 저장소 안에서 실행해야 합니다")
    for rel in [r for r in out.stdout.split(chr(0)) if r]:
        src, tgt = ROOT / rel, dst / rel
        if not src.is_file():
            continue
        tgt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, tgt)


def selftest():
    """일부러 고장 내고 이 검사가 미달을 내는지 봅니다.

    왜 필요한지
        재실행 일치 확인이 "통과" 라고 적는 것만 봐서는 그 판정이 실제로 작동하는지
        알 수 없습니다. 2026-12-06 에 대조 도구가 두 번 똑같이 실패해도 "종료 코드 1 과
        출력 일치" 가 통과 항목으로 적히고 전체 판정이 통과(0)로 끝나는 구멍이 있었습니다.
        실패를 두 번 똑같이 재현했다는 이유로 통과가 되는 셈이었습니다.

    대조(변조하지 않은 상태가 통과하는지)
        이 스크립트를 변조 없이 돌리는 것이 곧 대조이고, CI 가 그 실행을 이미 합니다.
        그래서 여기서는 변조한 쪽만 돌립니다. 둘을 같이 봐야 "변조를 잡습니다" 가 성립합니다.
    """
    cases = [
        ("S01 대조 도구가 0 이 아닌 코드로 끝남",
         ["raise SystemExit(3)"],
         "두 조건에서 똑같이 실패함"),
        ("S02 대조 도구의 출력이 조건에 따라 달라짐",
         ["import os as _o",
          "print('HASHSEED', _o.environ.get('PYTHONHASHSEED'))",
          "raise SystemExit(0)"],
         "조건에 따라 달라짐"),
    ]
    results = []
    for name, inject, expect in cases:
        d = Path(tempfile.mkdtemp(prefix="repro_selftest_"))
        try:
            _selftest_copy(d)
            target = d / SELFTEST_CHECKER
            if not target.is_file():
                results.append((name, False, f"대조 도구를 찾지 못함: {SELFTEST_CHECKER}"))
                continue
            # 대조 도구를 짧은 대체본으로 통째로 바꿉니다. 앞에 끼우는 방식은 쓰지 않습니다 -
            # 대상 파일에 from __future__ 가 있으면 "맨 앞에 와야 한다" 는 SyntaxError 가
            # 나고, 그러면 의도한 분기가 아니라 '종료 코드 0 아님' 분기로 떨어진다
            # (marswalk/pipeline_selftest.py 20행에서 실제로 그렇게 됐습니다). 여기서 보는 것은
            # 대조 도구의 내용이 아니라 종료 코드와 출력이므로 대체본으로 충분합니다.
            target.write_text(chr(10).join(inject) + chr(10), encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = "0"
            p = subprocess.run([sys.executable, str(d / SELFTEST_SELF)], cwd=str(d), env=env,
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace")
            said = expect in (p.stdout + p.stderr)
            ok = p.returncode != 0 and said
            why = f"종료 코드 {p.returncode}"
            if not said:
                why += f', 기대 문구 "{expect}" 가 출력에 없음'
            results.append((name, ok, why))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    print("=== 재실행 일치 검사의 역방향 시험 ===")
    print("변조한 사본에서 미달(종료 코드 0 아님)이 떠야 통과입니다.")
    print("")
    for name, ok, why in results:
        mark = "잡아냄" if ok else "놓침"
        print(f"  [{mark}] {name} - {why}")
    n = sum(1 for _, ok, _ in results if ok)
    print("")
    print(f"{n} / {len(results)} 통과")
    return 0 if n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
