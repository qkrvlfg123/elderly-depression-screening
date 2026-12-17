"""README 에 적힌 숫자가 저장된 결과 JSON 과 맞는지, 결과 JSON 끼리 앞뒤가 맞는지 대조.

실행:  python src/check_report_numbers.py      (데이터·모델 가중치·네트워크 불필요)

학습·평가 스크립트(`src/0*.py`)는 AI-Hub 원본과 모델 가중치가 있어야 돌아가고, 둘 다
저장소에 넣지 않습니다. 그래서 데이터 없이 확인할 수 있는 것만 여기서 봅니다.

검사 묶음
1. 내부 재계산   제외 전후 화자 수, 양성률, 점수 분포 합, 혼동행렬에서 재현율·정밀도·
                 특이도·표시율, 등급 비율 합, 임계값 표의 단조성, Brier 기준선,
                 신뢰구간이 점추정을 감싸는지, 순열검정 p 가 도달 가능한 값인지
2. 파일 간 교차   앙상블·TF-IDF·인구학 모델의 AUROC 가 세 결과 파일에서 같은지
3. 문서 대조     README 본문과 핵심 수치 표, 최종 4모델 표의 숫자

항목 수는 320 개입니다(2026-12-07 확인). 검사를 더하면 이 숫자도 README 부록 B 와 CI 단계 이름에서 함께 고칩니다.

부트스트랩 신뢰구간은 파일마다 난수를 따로 뽑아 몬테카를로 오차가 남습니다(관측 최대 차이
0.003). 파일 간 비교는 점추정 0.002, 신뢰구간 0.01 폭 안에서 같다고 봅니다.

종료 코드 0 이면 전부 일치, 1 이면 어긋난 항목을 출력합니다.
"""
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"

bad = []
checks = 0
PT_TOL = 0.002      # 파일 간 점추정 비교
CI_TOL = 0.01       # 파일 간 신뢰구간 비교


def ok(cond, msg):
    global checks
    checks += 1
    if not cond:
        bad.append(msg)


def num(text):
    """숫자 또는 '1,164' '15.6%' 같은 표기에서 값을 꺼냅니다. 지수 표기(1e-06)도 그대로 읽습니다."""
    s = str(text)
    try:
        return float(s)
    except ValueError:
        return float(re.sub(r"[^0-9.\-]", "", s.replace(",", "")))


def near(a, b, tol):
    return abs(num(a) - num(b)) <= tol


def load(rel):
    with open(ROOT / rel, encoding="utf-8") as fh:
        return json.load(fh)


def check_ci(label, point, ci):
    lo, hi = ci
    ok(num(lo) <= num(point) <= num(hi),
       f"{label}: 신뢰구간 {lo}~{hi} 이 점추정 {point} 을 감싸지 않습니다")


def check_confusion(label, block, n_total, n_pos):
    """혼동행렬 네 칸에서 재현율·정밀도·특이도·표시율을 다시 계산합니다."""
    tp, fp, fn, tn = (block[k] for k in ("tp", "fp", "fn", "tn"))
    ok(tp + fn == n_pos, f"{label}: 위험군 {tp}+{fn} != {n_pos}")
    ok(tp + fp + fn + tn == n_total, f"{label}: 합 {tp + fp + fn + tn} != 평가 화자 {n_total}")
    ok(near(block["recall"], tp / (tp + fn), 0.002), f"{label}: 재현율 {block['recall']} != {tp}/{tp + fn}")
    if tp + fp:
        ok(near(block["precision"], tp / (tp + fp), 0.002),
           f"{label}: 정밀도 {block['precision']} != {tp}/{tp + fp}")
    ok(near(block["specificity"], tn / (tn + fp), 0.002),
       f"{label}: 특이도 {block['specificity']} != {tn}/{tn + fp}")
    ok(near(block["flagged_rate"], (tp + fp) / n_total, 0.002),
       f"{label}: 표시율 {block['flagged_rate']} != {tp + fp}/{n_total}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")

    stats = load("results/report_stats.json")
    serving = load("results/final_serving.json")
    base = load("results/baseline_cv.json")
    repro = load("results/repro_final4.json")

    dc = stats["data_check"]
    sts = stats["same_test_speakers"]
    n_test, n_pos = serving["n_test"], sts["n_test_positive"]

    # ── 1. 내부 재계산 ───────────────────────────────────────────────
    ok(dc["n_rows_before_exclusion"] - dc["n_excluded_label_mismatch"] == dc["n_speakers"],
       f"화자 수: {dc['n_rows_before_exclusion']} - {dc['n_excluded_label_mismatch']} != {dc['n_speakers']}")
    ok(near(dc["positive_rate"], dc["n_positive"] / dc["n_speakers"], 0.0005),
       f"양성률 {dc['positive_rate']} != {dc['n_positive']}/{dc['n_speakers']}")
    counts = {int(k): v for k, v in dc["phq2_counts"].items()}
    ok(sum(counts.values()) == dc["n_speakers"],
       f"점수 분포 합 {sum(counts.values())} != 화자 수 {dc['n_speakers']}")
    ok(sum(v for k, v in counts.items() if k >= 2) == dc["n_positive"],
       "2점 이상 인원이 위험군 수와 다릅니다")
    for i, cut in enumerate((1, 2, 3)):
        share = sum(v for k, v in counts.items() if k >= cut) / dc["n_speakers"]
        ok(near(dc["share_ge1_ge2_ge3"][i], share, 0.0015),
           f"{cut}점 이상 비율 {dc['share_ge1_ge2_ge3'][i]} != 재계산 {share:.4f}")
    ok(sum(dc["sex_counts"].values()) == dc["n_speakers"], "성별 인원 합이 화자 수와 다릅니다")
    ok(near(dc["chars_mean"], dc["chars_total"] / dc["n_speakers"], 1.0),
       f"평균 글자 수 {dc['chars_mean']} != 총합/화자 수")
    ok(dc["duplicate_speaker_id"] == 0 and dc["duplicate_text"] == 0, "중복 화자·중복 텍스트가 있습니다")
    ok(sts["n_train"] + sts["n_test"] == dc["n_speakers"],
       f"분할 합 {sts['n_train']}+{sts['n_test']} != 화자 수 {dc['n_speakers']}")
    ok(sum(v["n"] for v in stats["label_vs_covariates"]["성별"]["groups"].values()) == dc["n_speakers"],
       "성별 소집단 인원 합이 화자 수와 다릅니다")
    ok(sum(v["n"] for v in stats["label_vs_covariates"]["나이"]["groups"].values()) == dc["n_speakers"],
       "나이 소집단 인원 합이 화자 수와 다릅니다")

    pos_by_label = {"PHQ2>=2": n_pos, "PHQ2>=3": None}
    for inp, block in serving["inputs"].items():
        for label in ("PHQ2>=2", "PHQ2>=3"):
            b = block[label]
            check_ci(f"서빙 {inp}자 {label} AUROC", b["auroc"], b["auroc_ci"])
            g = b["grade_rate"]
            ok(near(sum(g.values()), 1.0, 0.002), f"서빙 {inp} {label}: 등급 비율 합 {sum(g.values())} != 1")
            want_pos = pos_by_label[label] or (b["refer"]["tp"] + b["refer"]["fn"])
            for grade in ("refer", "watch"):
                check_confusion(f"서빙 {inp}자 {label} {grade}", b[grade], n_test, want_pos)
                for k, ci in b[grade]["ci"].items():
                    check_ci(f"서빙 {inp}자 {label} {grade} {k}", b[grade][k], ci)
            ok(num(b["watch"]["flagged_rate"]) >= num(b["refer"]["flagged_rate"]),
               f"서빙 {inp}자 {label}: 관찰 표시율이 상담 표시율보다 낮습니다")

    prev = None
    for row in stats["thresholds"]["raw_threshold_table"]:
        check_confusion(f"임계값 {row['threshold']}", row, n_test, n_pos)
        if prev is not None:
            ok(num(row["recall"]) <= num(prev["recall"]) + 1e-9,
               f"임계값 {row['threshold']}: 재현율이 앞 임계값보다 높습니다")
            ok(num(row["specificity"]) >= num(prev["specificity"]) - 1e-9,
               f"임계값 {row['threshold']}: 특이도가 앞 임계값보다 낮습니다")
        prev = row

    cal = stats["calibration"]
    ok(cal["bins_mean_score"] == sorted(cal["bins_mean_score"]), "보정 구간의 평균 점수가 단조 증가가 아닙니다")
    ok(near(cal["brier_constant_base_rate"], cal["observed_rate"] * (1 - cal["observed_rate"]), 0.002),
       f"기준선 Brier {cal['brier_constant_base_rate']} != p(1-p) "
       f"{cal['observed_rate'] * (1 - cal['observed_rate']):.4f}")

    for name, sub in stats["subgroups"].items():
        check_ci(f"소집단 {name} AUROC", sub["auroc"], sub["ci95"])
        check_ci(f"소집단 {name} 800자 AUROC", sub["auroc_800"], sub["ci95_800"])
    for prefix in ("성별", "교육"):
        part = [v for k, v in stats["subgroups"].items() if k.startswith(prefix + ":")]
        if len(part) >= 2:
            ok(sum(v["n"] for v in part) == n_test,
               f"{prefix} 소집단 인원 합 {sum(v['n'] for v in part)} != 평가 화자 {n_test}")
            ok(sum(v["n_positive"] for v in part) == n_pos,
               f"{prefix} 소집단 위험군 합이 전체 위험군과 다릅니다")

    perm = sts["permutation_test_ensemble"]
    floor = 1 / (stats["n_perm"] + 1)
    p_val = perm.get("p_value", perm.get("p"))
    ok(num(p_val) >= floor - 1e-9,
       f"순열검정 p {p_val} 가 도달 가능한 최소값 {floor:.5f} 보다 작습니다")

    # 5겹 교차검증: 폴드별 값에서 평균·표준편차를 다시 계산합니다.
    # 역방향 시험(src/report_selftest.py E21)에서 이 블록을 아무도 보지 않는 것이 드러나 추가했습니다.
    for name, cv in base["cross_validation"].items():
        if not isinstance(cv, dict) or "per_fold" not in cv:
            continue
        folds = cv["per_fold"]
        ok(len(folds) == base["cross_validation"]["folds"] if isinstance(
            base["cross_validation"].get("folds"), int) else True,
           f"{name}: 폴드 수 {len(folds)} 가 선언된 수와 다릅니다")
        mean = sum(folds) / len(folds)
        var = sum((x - mean) ** 2 for x in folds) / len(folds)
        ok(near(cv["mean"], mean, 0.0015), f"{name}: 교차검증 평균 {cv['mean']} != 재계산 {mean:.4f}")
        ok(near(cv["std"], var ** 0.5, 0.0015),
           f"{name}: 교차검증 표준편차 {cv['std']} != 재계산 {var ** 0.5:.4f}")
        if "out_of_fold" in cv:
            check_ci(f"{name} out-of-fold AUROC", cv["out_of_fold"]["auroc"], cv["out_of_fold"]["ci95"])

    agr = stats["member_agreement_retrained_ep5"]
    m = agr["spearman"]
    ok(all(near(m[i][i], 1.0, 1e-9) for i in range(len(m))), "상관 행렬의 대각이 1 이 아닙니다")
    ok(all(near(m[i][j], m[j][i], 1e-9) for i in range(len(m)) for j in range(len(m))),
       "상관 행렬이 대칭이 아닙니다")
    ok(agr["n"] == n_test, f"모델 일치도의 화자 수 {agr['n']} != 평가 화자 {n_test}")

    for name, per_epoch in repro["per_epoch_test_auroc"].items():
        ok(repro["fixed_last"]["epochs"][name] == len(per_epoch),
           f"{name}: 고정 epoch 수 {repro['fixed_last']['epochs'][name]} != 기록된 epoch 수 {len(per_epoch)}")
    check_ci("재학습 epoch 5 고정 AUROC", repro["fixed_last"]["auroc"], repro["fixed_last"]["auroc_ci"])
    check_confusion("재학습 epoch 5 임계값 0.5", repro["fixed_last"]["at_0.5"], n_test, n_pos)

    # ── 2. 파일 간 교차 ─────────────────────────────────────────────
    full = serving["inputs"]["full"]["PHQ2>=2"]
    trunc = serving["inputs"]["800"]["PHQ2>=2"]
    pairs = [
        ("앙상블(전체 텍스트)", full["auroc"], sts["4모델 앙상블 (전체 텍스트)"]["auroc"]),
        ("앙상블(전체 텍스트)/baseline_cv", full["auroc"], base["same_test_speakers"]["final_ensemble"]["auroc"]),
        ("앙상블(앞 800자)", trunc["auroc"], sts["4모델 앙상블 (앞 800자)"]["auroc"]),
        ("인구학 모델", sts["인구학 변수"]["auroc"], base["same_test_speakers"]["baseline_demographics"]["auroc"]),
        ("TF-IDF 모델", sts["TF-IDF + 로지스틱"]["auroc"], base["same_test_speakers"]["baseline_tfidf"]["auroc"]),
        ("전체 소집단 AUROC", full["auroc"], stats["subgroups"]["전체"]["auroc"]),
    ]
    for label, a, b in pairs:
        ok(near(a, b, PT_TOL), f"{label}: 파일 간 점추정 차이 {abs(num(a) - num(b)):.4f} > {PT_TOL}")
    for i, side in enumerate(("하한", "상한")):
        ok(near(full["auroc_ci"][i], sts["4모델 앙상블 (전체 텍스트)"]["ci95"][i], CI_TOL),
           f"앙상블 신뢰구간 {side}: 파일 간 차이가 {CI_TOL} 를 넘습니다")
        ok(near(full["auroc_ci"][i], base["same_test_speakers"]["final_ensemble"]["ci95"][i], CI_TOL),
           f"앙상블 신뢰구간 {side}(baseline_cv): 파일 간 차이가 {CI_TOL} 를 넘습니다")
    ok(base["same_test_speakers"]["n_test"] == n_test
       and base["same_test_speakers"]["n_test_positive"] == n_pos,
       "baseline_cv.json 의 평가 화자 구성이 report_stats.json 과 다릅니다")
    ok(base["n_speakers"] == dc["n_speakers"], "baseline_cv.json 의 화자 수가 다릅니다")
    diff = base["same_test_speakers"]["final_minus_tfidf"]["diff"]
    ok(near(diff, num(base["same_test_speakers"]["final_ensemble"]["auroc"])
            - num(base["same_test_speakers"]["baseline_tfidf"]["auroc"]), 0.0015),
       f"앙상블 - TF-IDF 차이 {diff} 가 두 AUROC 의 차와 다릅니다")
    ok(set(serving["ensemble"]["members"]) == set(repro["per_epoch_test_auroc"]),
       "배포 앙상블 구성원이 재학습 기록과 다릅니다")

    # ── 3. 문서 대조 ────────────────────────────────────────────────
    # 숫자가 "어딘가에 있는지" 가 아니라, 그 문장이 걸리는 모든 자리에서 같은지를 봅니다.
    def every(pattern, wants, tol, label):
        hits = re.findall(pattern, readme)
        ok(bool(hits), f"README 에서 {label} 문장을 찾지 못했습니다")
        for hit in hits:
            got = hit if isinstance(hit, tuple) else (hit,)
            for g, w in zip(got, wants):
                if w is None:
                    continue
                ok(near(g, w, tol), f"README {label}: {g} != 결과 {w}")

    every(r"평가 화자 ([\d,]+)명", [n_test], 0.001, "평가 화자 수")
    every(r"\(평가 화자 ([\d,]+)명, 위험군 (\d+)명\)", [n_test, n_pos], 0.001, "평가 화자 구성")
    every(r"구술 데이터 ([\d,]+)명", [dc["n_speakers"]], 0.001, "전체 화자 수")
    every(r"라벨 불일치 (\d+)명 제외", [dc["n_excluded_label_mismatch"]], 0.001, "라벨 불일치 제외")
    every(r"학습 ([\d,]+)명 · 평가 ([\d,]+)명", [sts["n_train"], n_test], 0.001, "학습·평가 분할")
    every(r"AUROC ([\d.]+) \(95% CI ([\d.]+)[–-]([\d.]+)\), 서비스 입력 분량\(앞 800자\) "
          r"([\d.]+) \(([\d.]+)[–-]([\d.]+)\)",
          [full["auroc"], full["auroc_ci"][0], full["auroc_ci"][1],
           trunc["auroc"], trunc["auroc_ci"][0], trunc["auroc_ci"][1]], 0.0015, "핵심 결과")
    every(r"전체 텍스트 \| \*{0,2}([\d.]+)\*{0,2} \(95% CI ([\d.]+)[–-]([\d.]+)\)",
          [full["auroc"], full["auroc_ci"][0], full["auroc_ci"][1]], 0.0015,
          "핵심 수치 표(전체 텍스트)")
    every(r"앞 800자 \| \*{0,2}([\d.]+)\*{0,2} \(([\d.]+)[–-]([\d.]+)\)",
          [trunc["auroc"], trunc["auroc_ci"][0], trunc["auroc_ci"][1]], 0.0015,
          "핵심 수치 표(앞 800자)")
    every(r"재학습, epoch 5 고정 \| ([\d.]+) \(([\d.]+)[–-]([\d.]+)\)",
          [repro["fixed_last"]["auroc"], repro["fixed_last"]["auroc_ci"][0],
           repro["fixed_last"]["auroc_ci"][1]], 0.0015, "핵심 수치 표(재학습)")
    every(r"TF-IDF \+ 로지스틱 회귀 \| ([\d.]+) \(([\d.]+)[–-]([\d.]+)\)",
          [base["same_test_speakers"]["baseline_tfidf"]["auroc"],
           base["same_test_speakers"]["baseline_tfidf"]["ci95"][0],
           base["same_test_speakers"]["baseline_tfidf"]["ci95"][1]], 0.0015,
          "핵심 수치 표(TF-IDF)")
    every(r"인구학 변수만 \| ([\d.]+) \(([\d.]+)[–-]([\d.]+)\)",
          [base["same_test_speakers"]["baseline_demographics"]["auroc"],
           base["same_test_speakers"]["baseline_demographics"]["ci95"][0],
           base["same_test_speakers"]["baseline_demographics"]["ci95"][1]], 0.0015,
          "핵심 수치 표(인구학)")
    every(r"앙상블과의 차이 \+([\d.]+) \(CI −([\d.]+) \\~ \+([\d.]+)\)",
          [diff, abs(num(base["same_test_speakers"]["final_minus_tfidf"]["ci95"][0])),
           base["same_test_speakers"]["final_minus_tfidf"]["ci95"][1]], 0.0015,
          "앙상블과 TF-IDF 의 차이")
    every(r"재현율 ([\d.]+) · 정밀도 ([\d.]+) · 특이도 ([\d.]+)",
          [full["refer"]["recall"], full["refer"]["precision"], full["refer"]["specificity"]],
          0.006, "상담 권유 등급 지표")
    every(r"전체의 ([\d.]+)%에 표시", [num(full["refer"]["flagged_rate"]) * 100], 0.06,
          "상담 권유 표시율")
    every(r"2점 기준 ([\d.]+), 3점 기준 ([\d.]+)",
          [full["auroc"], serving["inputs"]["full"]["PHQ2>=3"]["auroc"]], 0.0015,
          "절단점 2점·3점 AUROC")

    # 6.4 배포 등급별 결과 표. 이 표의 18개 값은 JSON 안에서만 검사하고 README 와는
    # 대조하지 않아, README 쪽이 틀어져도 아무 검사가 잡지 못했습니다. 2026-12-06 에 넣었습니다.
    for inp_label, key in (("전체 텍스트", "full"), (r"앞 800자 \(답변 1개\)", "800")):
        blk = serving["inputs"][key]["PHQ2>=2"]
        gr, rf, wt = blk["grade_rate"], blk["refer"], blk["watch"]
        every(r"\| " + inp_label + r" \| ([\d.]+)% / ([\d.]+)% / ([\d.]+)% "
              r"\| ([\d.]+) / ([\d.]+) / ([\d.]+) "
              r"\| ([\d.]+) / ([\d.]+) / ([\d.]+)% \|",
              [num(gr["green"]) * 100, num(gr["yellow"]) * 100, num(gr["red"]) * 100,
               rf["recall"], rf["precision"], rf["specificity"],
               wt["recall"], wt["precision"], num(wt["flagged_rate"]) * 100],
              0.06, f"배포 등급별 결과 표({key})")

    # 등급별 실제 위험군 비율 표. 안정·관찰은 JSON 에 따로 없고 tp/fp 에서 유도됩니다.
    #   관찰(노랑만) = (watch.tp − refer.tp) / (watch 표시수 − refer 표시수)
    #   안정(초록)   = (위험군 − watch.tp) / (전체 − watch 표시수)
    grade_rates = {}
    for key in ("full", "800"):
        blk = serving["inputs"][key]["PHQ2>=2"]
        rf, wt = blk["refer"], blk["watch"]
        w_flag, r_flag = wt["tp"] + wt["fp"], rf["tp"] + rf["fp"]
        grade_rates[key] = [
            (n_pos - wt["tp"]) / (n_test - w_flag) * 100,          # 안정
            (wt["tp"] - rf["tp"]) / (w_flag - r_flag) * 100,       # 관찰
            num(rf["precision"]) * 100,                            # 상담 권유
        ]
    for i, grade in enumerate(("안정", "관찰", "상담 권유")):
        every(r"\| " + grade + r" \| ([\d.]+)% \| ([\d.]+)% \|",
              [grade_rates["full"][i], grade_rates["800"][i]], 0.06,
              f"등급별 실제 위험군 비율({grade})")

    # 최종 4모델 표(배포 가중치 열)
    members = serving["inputs"]["full"]["members_auroc"]
    # 모델 이름으로 시작하는 표가 여러 개(에폭별 AUROC 등) 있어, '최종 4모델' 절만 잘라 봅니다.
    sect = readme.split("**최종 4모델**", 1)
    ok(len(sect) == 2, "README 에서 '최종 4모델' 절을 찾지 못했습니다")
    block = sect[1].split("시연에서는", 1)[0] if len(sect) == 2 else ""
    rows = re.findall(r"^\| (KoBigBird_1234_f|KLUE-RoBERTa_888|KoBigBird_2222_f|KLUE-BERT_42) \| "
                      r"[\d.]+ \| ([\d.]+) \|", block, re.M)
    ok(len(rows) == len(members), f"README 최종 4모델 표에서 {len(members)}줄을 찾지 못했습니다 ({len(rows)}줄)")
    for name, auc in rows:
        ok(near(auc, members[name], 0.0015),
           f"최종 4모델 표 {name}: README {auc} != 결과 {members[name]:.4f}")
    avg = re.findall(r"^\| \*{0,2}4모델 평균\*{0,2} \| \*{0,2}[\d.]+\*{0,2} \| "
                     r"\*{0,2}([\d.]+)\*{0,2} \|", block, re.M)
    ok(len(avg) == 1, f"'최종 4모델' 절에서 평균 줄을 찾지 못했습니다 ({len(avg)}줄)")
    for v in avg:
        ok(near(v, full["auroc"], 0.0015),
           f"최종 4모델 표의 평균: README {v} != 결과 {full['auroc']:.4f}")

    if bad:
        print(f"어긋난 항목 {len(bad)}건 (검사 {checks}개)")
        for b in bad:
            print("  -", b)
        return 1
    print(f"검사 {checks}개 전부 일치 (내부 재계산, 파일 간 교차, README 본문·표 대조)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
