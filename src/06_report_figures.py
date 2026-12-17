# -*- coding: utf-8 -*-
"""
06. 보고서용 데이터 점검 · 신뢰성 통계 · 그림

README(보고서)의 표와 그림 중 results/ 의 다른 JSON에 없는 것을 만듭니다. 모델을 다시 학습하지 않습니다.
입력은 화자 CSV와, 02 · 03이 저장한 화자별 예측(results/preds/, 저장소에는 올리지 않음)입니다.

  1) 데이터 점검   : 결측 · 중복 · 라벨 분포 · 텍스트 길이 · 인구학 변수와 라벨의 관계
  2) 입력 범위     : 모델이 읽는 글자 수가 구술 전체에서 차지하는 비율
  3) 성능 비교     : 글자 수만 · 인구학 · TF-IDF · 4모델 앙상블(전체 텍스트 / 앞 800자), 같은 평가 화자
  4) 신뢰성        : 부트스트랩 신뢰구간 · 순열검정 · 짝지은 차이 · 하위집단 · 보정곡선 · 모델 간 일치도
  5) 임계값        : 원점수 임계값별 재현율 · 특이도 · 정밀도 · 표시 비율, 배포 등급별 실제 위험군 비율

난수는 SEED로 고정합니다. 같은 입력이면 같은 JSON이 나옵니다.

[실행] python src/06_report_figures.py --csv speakers.csv
       (문장 분리 전 CSV도 가능. 이 스크립트는 문장 분리 결과를 쓰지 않습니다)
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C

SEED = 42
MAX_CHARS = 20000          # 05_baseline.py 의 TF-IDF 입력과 같음
N_BOOT, N_PERM = 2000, 2000
READ = {"KLUE 계열": 800 * 8, "KoBigBird": 6000 * 5}   # 02_train_final.py 의 청크 크기 × 최대 청크 수
MEMBERS = ["KoBigBird_1234_f", "KoBigBird_2222_f", "KLUE-RoBERTa_888", "KLUE-BERT_42"]
CAL_MIN, CAL_MAX, T_WATCH, T_REFER = 0.50, 0.78, 0.4, 0.5   # 배포 구성 (ensemble.json)
RAW_WATCH = CAL_MIN + T_WATCH * (CAL_MAX - CAL_MIN)          # 0.612
RAW_REFER = CAL_MIN + T_REFER * (CAL_MAX - CAL_MIN)          # 0.640

C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Malgun Gothic", "AppleGothic", "NanumGothic",
                    "Noto Sans CJK KR", "DejaVu Sans"],   # Windows 기본 한글 글꼴. 다른 OS에서는 설치된 한글 글꼴 이름으로 바꿀 것
    "axes.unicode_minus": False, "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


def auc_ci(y, p, rng):
    idx, vals = np.arange(len(y)), []
    for _ in range(N_BOOT):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].min() != y[b].max():
            vals.append(roc_auc_score(y[b], p[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(roc_auc_score(y, p)), 4), [round(float(lo), 4), round(float(hi), 4)]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def read_pred(path, col):
    d = pd.read_csv(path)
    return dict(zip(d["sid"].astype(str), d[col].astype(float)))


def env_versions():
    """결과를 만든 환경. report_stats.json 에 같이 싣습니다."""
    import sys as _sys
    out = {"python": _sys.version.split()[0]}
    for mod in ("numpy", "pandas", "sklearn", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "(없음)"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--pred-dir", default=C.PRED_DIR)
    ap.add_argument("--fig-dir", default=os.path.join(C.ROOT, "docs", "figs"))
    ap.add_argument("--out", default=os.path.join(C.RESULTS, "report_stats.json"))
    args = ap.parse_args()
    # 콘솔 기본 인코딩이 cp949 인 환경(윈도)에서 출력에 섞인 수학 기호(−, U+2212)로
    # 죽는 일이 있었습니다. 호출하는 쪽이 PYTHONIOENCODING 을 주지 않아도 되게 여기서 고정합니다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(args.fig_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    # 환경을 함께 적습니다. 뒤에 커밋본과 수치가 어긋났을 때 먼저 볼 곳이
    # 라이브러리 버전인데, 기록이 없으면 그 비교를 할 수 없습니다.
    out = {"seed": SEED, "n_boot": N_BOOT, "n_perm": N_PERM, "env": env_versions()}

    def save(fig, name):
        fig.savefig(os.path.join(args.fig_dir, name), facecolor="white")
        plt.close(fig)
        print("그림 저장:", name, flush=True)

    # ------------------------------------------------------------------ 1) 데이터 점검
    raw = pd.read_csv(args.csv)
    df = C.load_speakers(args.csv)
    sid = df["speaker_id"].values
    phq, y = df["score"].astype(int).values, df["label"].values
    nch = df["text"].str.len().values
    age, edu, sex = df["age"].astype(float).values, df["edu"].astype(float).values, df["sex"].values
    chk = {
        "n_rows_before_exclusion": int(len(raw)), "n_excluded_label_mismatch": len(C.EXCLUDE_SPEAKERS),
        "n_speakers": int(len(df)), "n_positive": int(y.sum()), "positive_rate": round(float(y.mean()), 4),
        "missing": {c: int(raw[c].isna().sum()) for c in ("text", "PHQ2", "GAD2", "age", "sex", "edu")},
        "duplicate_speaker_id": int(df["speaker_id"].duplicated().sum()), "duplicate_text": int(df["text"].duplicated().sum()),
        "phq2_counts": {str(k): int((phq == k).sum()) for k in range(9)},
        "share_ge1_ge2_ge3": [round(float((phq >= k).mean()), 4) for k in (1, 2, 3)],
        "chars_total": int(nch.sum()), "chars_mean": round(float(nch.mean())), "chars_median": int(np.median(nch)),
        "chars_min": int(nch.min()), "chars_max": int(nch.max()), "n_under_500_chars": int((nch < 500).sum()),
        "keywords_median": int(df["n_keywords"].median()),
        "keywords_min_max": [int(df["n_keywords"].min()), int(df["n_keywords"].max())],
        "age_mean": round(float(age.mean()), 1), "age_min_max": [int(age.min()), int(age.max())],
        "sex_counts": {s: int((sex == s).sum()) for s in sorted(set(sex))},
        "edu_share_value_7_or_9": round(float(np.isin(edu, [7, 9]).mean()), 3), "edu_n_over_25": int((edu > 25).sum()),
        "phq2_gad2_spearman": round(float(stats.spearmanr(phq, df["GAD2"].astype(float))[0]), 3),
    }
    out["data_check"] = chk
    print(json.dumps(chk, ensure_ascii=False), flush=True)

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ks = np.arange(9)
    cnt = np.array([(phq == k).sum() for k in ks])
    ax.bar(ks, cnt, width=0.72, color=[C1 if k < C.CUT else C2 for k in ks])
    for k, c in zip(ks, cnt):
        ax.text(k, c + cnt.max() * 0.015, f"{c:,}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axvline(C.CUT - 0.5, color=INK2, lw=1, ls="--")
    ax.text(C.CUT - 0.42, cnt.max() * 0.93, f"기준: {C.CUT}점 이상 = 위험군", fontsize=8.5, color=INK2)
    ax.bar([np.nan], [np.nan], color=C1, label=f"정상 {int((1 - y).sum()):,}명")
    ax.bar([np.nan], [np.nan], color=C2, label=f"위험군 {int(y.sum()):,}명 ({y.mean() * 100:.1f}%)")
    ax.legend(loc="center right")
    ax.set_xticks(ks); ax.set_xlabel("우울 2문항 합 (0~8점)"); ax.set_ylabel("화자 수")
    ax.set_title("라벨 분포 — 우울 2문항 합과 위험군 기준")
    ax.grid(axis="x", visible=False)
    save(fig, "fig01_label_dist.png")

    # ------------------------------------------------------------------ 2) 입력 범위
    cover = {}
    for name, lim in {**READ, "TF-IDF 기준 모델": MAX_CHARS, "답변 1개 분량": 800}.items():
        frac = np.minimum(nch, lim) / nch
        cover[name] = {"max_chars": lim, "median_coverage": round(float(np.median(frac)), 3),
                       "share_fully_read": round(float((nch <= lim).mean()), 3)}
    out["input_coverage"] = cover
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.hist(nch, bins=np.logspace(np.log10(max(nch.min(), 100)), np.log10(nch.max()), 45), color=C1, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.22)
    for (name, lim), ha, dx in zip(READ.items(), ("right", "left"), (0.93, 1.07)):
        ax.axvline(lim, color=INK2, lw=1, ls="--")
        ax.text(lim * dx, top * 1.2, f"{name} 최대 {lim:,}자\n전문을 다 읽는 화자 {cover[name]['share_fully_read'] * 100:.0f}%",
                fontsize=8, color=INK, ha=ha, va="top")
    ax.set_xlabel("화자당 구술 글자 수 (로그 축)"); ax.set_ylabel("화자 수")
    ax.set_title(f"구술 길이 분포 — 중앙값 {int(np.median(nch)):,}자, 최대 {nch.max():,}자")
    save(fig, "fig02_text_length.png")

    # 인구학 변수와 라벨. 교육년은 값의 의미가 불분명해(7과 9에 몰림, 45 · 78 · 2023 같은 값) 집단 비교에서 뺍니다
    groups = {"성별": [(s, sex == s) for s in sorted(set(sex))],
              "나이": [("60~64", age < 65), ("65~69", (age >= 65) & (age < 70)), ("70~74", (age >= 70) & (age < 75)), ("75+", age >= 75)]}
    cov = {}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, (gname, gl) in zip(axes, groups.items()):
        tab = np.array([[int(y[m].sum()), int(m.sum() - y[m].sum())] for _, m in gl])
        rate = tab[:, 0] / tab.sum(1)
        ci = np.array([wilson(k, n) for k, n in zip(tab[:, 0], tab.sum(1))])
        pval = stats.chi2_contingency(tab)[1]
        cov[gname] = {"groups": {lab: {"n": int(m.sum()), "positive_rate": round(float(y[m].mean()), 4)} for lab, m in gl},
                      "chi2_p": float(f"{pval:.3g}")}
        x = np.arange(len(gl))
        ax.bar(x, rate, width=0.6, color=C1)
        ax.errorbar(x, rate, yerr=[rate - ci[:, 0], ci[:, 1] - rate], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
        ax.axhline(y.mean(), color=INK2, lw=1, ls="--")
        ax.set_xticks(x); ax.set_xticklabels([f"{lab}\n(n={int(m.sum()):,})" for lab, m in gl], fontsize=8)
        ax.set_title(f"{gname}  (χ² p={pval:.3g})", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("위험군 비율")
    axes[0].text(0.5, y.mean() + 0.006, f"전체 {y.mean() * 100:.1f}%", fontsize=8, color=INK2, ha="center")
    fig.suptitle("인구학 집단별 위험군 비율 (막대: 비율, 선: 95% 신뢰구간)", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "fig03_demographics.png")
    cov["text_length"] = {"median_chars_positive": int(np.median(nch[y == 1])), "median_chars_negative": int(np.median(nch[y == 0])),
                          "mannwhitney_p": float(f"{stats.mannwhitneyu(nch[y == 1], nch[y == 0]).pvalue:.3g}")}
    out["label_vs_covariates"] = cov

    # ------------------------------------------------------------------ 3) 같은 평가 화자에서 성능 비교
    full = read_pred(os.path.join(args.pred_dir, "final_serving_full.csv"), "raw")
    s800 = read_pred(os.path.join(args.pred_dir, "final_serving_800.csv"), "raw")
    # 평가 화자는 03이 저장한 예측 파일의 화자로 정합니다 (분할을 다시 계산하지 않으므로 입력 CSV의 행 구성에 영향받지 않음)
    test_ids = set(full)
    assert test_ids == set(s800) and test_ids <= set(sid), "예측 파일의 화자가 CSV와 맞지 않음"
    te = np.isin(sid, list(test_ids)); tr = ~te
    yt = y[te]
    P = {"4모델 앙상블 (전체 텍스트)": np.array([full[s] for s in sid[te]]),
         "4모델 앙상블 (앞 800자)": np.array([s800[s] for s in sid[te]]),
         "글자 수만": nch[te].astype(float)}
    Xd = np.column_stack([age, (sex == sorted(set(sex))[0]).astype(float), edu])
    P["인구학 변수"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")) \
        .fit(Xd[tr], y[tr]).predict_proba(Xd[te])[:, 1]
    text = df["text"].str[:MAX_CHARS].values
    print("TF-IDF 기준 모델 학습 중...", flush=True)
    tfidf = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=5, max_features=200000, sublinear_tf=True, dtype=np.float32),
        LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")).fit(text[tr], y[tr])
    P["TF-IDF + 로지스틱"] = tfidf.predict_proba(text[te])[:, 1]
    ens, e800 = P["4모델 앙상블 (전체 텍스트)"], P["4모델 앙상블 (앞 800자)"]

    order = ["글자 수만", "인구학 변수", "TF-IDF + 로지스틱", "4모델 앙상블 (앞 800자)", "4모델 앙상블 (전체 텍스트)"]
    perf = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "n_test_positive": int(yt.sum())}
    for k in order:
        a, ci = auc_ci(yt, P[k], rng)
        perf[k] = {"auroc": a, "ci95": ci}
    null = np.array([roc_auc_score(rng.permutation(yt), ens) for _ in range(N_PERM)])
    obs = roc_auc_score(yt, ens)
    perf["permutation_test_ensemble"] = {"null_mean": round(float(null.mean()), 4), "null_max": round(float(null.max()), 4),
                                         "p_value": float((np.sum(null >= obs) + 1) / (N_PERM + 1))}

    def paired(a, b):
        idx, d = np.arange(len(yt)), []
        for _ in range(N_BOOT):
            s = rng.choice(idx, len(idx), replace=True)
            if yt[s].min() != yt[s].max():
                d.append(roc_auc_score(yt[s], a[s]) - roc_auc_score(yt[s], b[s]))
        return {"diff": round(float(roc_auc_score(yt, a) - roc_auc_score(yt, b)), 4),
                "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}
    perf["paired_diff"] = {"앙상블 − TF-IDF": paired(ens, P["TF-IDF + 로지스틱"]),
                           "TF-IDF − 인구학": paired(P["TF-IDF + 로지스틱"], P["인구학 변수"]),
                           "전체 텍스트 − 앞 800자": paired(ens, e800)}
    perf["spearman"] = {"앙상블 vs TF-IDF": round(float(stats.spearmanr(ens, P["TF-IDF + 로지스틱"])[0]), 3),
                        "앙상블 vs 글자 수": round(float(stats.spearmanr(ens, nch[te])[0]), 3),
                        "앙상블 vs 나이": round(float(stats.spearmanr(ens, age[te])[0]), 3),
                        "전체 텍스트 vs 앞 800자": round(float(stats.spearmanr(ens, e800)[0]), 3)}
    out["same_test_speakers"] = perf
    print(json.dumps(perf, ensure_ascii=False), flush=True)

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="무작위 0.500")
    for k, c in (("인구학 변수", C4), ("TF-IDF + 로지스틱", C3), ("4모델 앙상블 (앞 800자)", C2), ("4모델 앙상블 (전체 텍스트)", C1)):
        fpr, tpr, _ = roc_curve(yt, P[k])
        ax.plot(fpr, tpr, color=c, lw=2.2 if "전체" in k else 1.6, label=f"{k} {perf[k]['auroc']:.3f}")
    ax.set_xlabel("1 - 특이도 (정상인데 표시된 비율)"); ax.set_ylabel("재현율 (위험군 중 포착 비율)")
    ax.set_title(f"ROC — 같은 평가 화자 {int(te.sum()):,}명")
    ax.legend(loc="lower right", title="AUROC", title_fontsize=8.5)
    ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "fig04_roc.png")

    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    yy = np.arange(len(order))[::-1]
    for k, yi in zip(order, yy):
        a, (lo, hi) = perf[k]["auroc"], perf[k]["ci95"]
        col = C1 if "앙상블" in k else INK2
        ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(a, yi, "o", color=col, ms=7, mec="white", mew=1.5)
        ax.text(hi + 0.004, yi, f"{a:.3f}  ({lo:.3f}–{hi:.3f})", va="center", fontsize=8.5, color=INK)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_yticks(yy); ax.set_yticklabels(order, color=INK)
    ax.set_xlim(0.44, 0.77); ax.set_xlabel("AUROC (점: 추정값, 선: 부트스트랩 95% 신뢰구간)")
    ax.set_title("모델별 AUROC — 앙상블(파랑)과 기준 모델(회색)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig05_auroc_ci.png")

    # ------------------------------------------------------------------ 5) 임계값 · 등급
    def at(th, p=ens, yy_=yt):
        m = C.screening_metrics(yy_, p, th)
        return {"threshold": round(float(th), 3), **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}}
    fpr, tpr, thr = roc_curve(yt, ens)
    j = int(np.argmax(tpr - fpr))
    risk = np.clip((ens - CAL_MIN) / (CAL_MAX - CAL_MIN), 0, 1)
    grades = {}
    for inp, p in (("전체 텍스트", ens), ("앞 800자", e800)):
        r = np.clip((p - CAL_MIN) / (CAL_MAX - CAL_MIN), 0, 1)
        grades[inp] = {lab: {"n": int(m.sum()), "share": round(float(m.mean()), 3), "positive_rate": round(float(yt[m].mean()), 3)}
                       for lab, m in (("안정", r < T_WATCH), ("관찰", (r >= T_WATCH) & (r < T_REFER)), ("상담 권유", r >= T_REFER))}
    out["thresholds"] = {"raw_threshold_table": [at(t) for t in (0.40, 0.45, 0.50, 0.55, 0.60, RAW_WATCH, RAW_REFER, 0.68)],
                         "youden": {**at(float(thr[j])), "J": round(float(tpr[j] - fpr[j]), 3)},
                         "raw_watch_boundary": round(RAW_WATCH, 3), "raw_refer_boundary": round(RAW_REFER, 3),
                         "raw_range": [round(float(ens.min()), 3), round(float(ens.max()), 3)],
                         "share_raw_below_0.50": round(float((ens < CAL_MIN).mean()), 3),
                         "share_raw_above_0.78": round(float((ens > CAL_MAX).mean()), 3),
                         "grades": grades}
    print(json.dumps(out["thresholds"], ensure_ascii=False), flush=True)

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    b = np.linspace(ens.min(), ens.max(), 36)
    for m, c, lab in ((yt == 0, C1, f"정상 {int((yt == 0).sum())}명"), (yt == 1, C2, f"위험군 {int((yt == 1).sum())}명")):
        ax.hist(ens[m], bins=b, density=True, histtype="stepfilled", color=c, alpha=0.55, edgecolor=c, linewidth=1.5, label=lab)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.15)
    ax.axvline(RAW_WATCH, color=INK2, lw=1, ls=":"); ax.axvline(RAW_REFER, color=INK2, lw=1, ls="--")
    ax.text(RAW_WATCH - 0.005, top * 1.12, f"관찰 {RAW_WATCH:.3f}", fontsize=8, color=INK2, ha="right", va="top")
    ax.text(RAW_REFER + 0.005, top * 1.12, f"상담 권유 {RAW_REFER:.2f}", fontsize=8, color=INK2, ha="left", va="top")
    ax.set_xlabel("원점수 (4모델 평균, 전체 텍스트)"); ax.set_ylabel("밀도")
    ax.set_title("점수 분포 — 두 집단이 크게 겹침")
    ax.legend(loc="upper left")
    save(fig, "fig06_score_dist.png")

    ts = np.linspace(0.35, 0.72, 101)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for key, c, lab in (("recall", C1, "재현율"), ("specificity", C2, "특이도"), ("precision", C3, "정밀도"), ("flagged_rate", C4, "표시 비율")):
        ax.plot(ts, [at(t)[key] for t in ts], color=c, lw=2, label=lab)
    ax.axvline(RAW_REFER, color=INK2, lw=1, ls="--"); ax.axvline(float(thr[j]), color=INK2, lw=1, ls=":")
    ax.text(RAW_REFER + 0.004, 1.03, f"배포 상담 권유 {RAW_REFER:.2f}", fontsize=8, color=INK2, ha="left")
    ax.text(float(thr[j]) - 0.004, 1.03, f"Youden {thr[j]:.3f}", fontsize=8, color=INK2, ha="right")
    ax.set_xlim(0.35, 0.72); ax.set_ylim(0, 1.08)
    ax.set_xlabel("원점수 임계값"); ax.set_ylabel("비율")
    ax.set_title("임계값에 따른 재현율 · 특이도 · 정밀도 · 표시 비율", pad=14)
    ax.legend(loc="center left")
    save(fig, "fig07_threshold.png")

    # ------------------------------------------------------------------ 4) 보정곡선 · 하위집단 · 일치도
    frac_pos, mean_pred = calibration_curve(yt, ens, n_bins=10, strategy="quantile")
    out["calibration"] = {"bins_mean_score": [round(float(v), 3) for v in mean_pred],
                          "bins_observed_rate": [round(float(v), 3) for v in frac_pos],
                          "mean_score": round(float(ens.mean()), 3), "observed_rate": round(float(yt.mean()), 3),
                          "brier": round(float(np.mean((ens - yt) ** 2)), 4),
                          "brier_constant_base_rate": round(float(np.mean((yt.mean() - yt) ** 2)), 4)}
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="완전 보정")
    ax.plot(mean_pred, frac_pos, "-o", color=C1, lw=2, ms=6, mec="white", mew=1.2, label="관측 (10분위)")
    ax.axhline(yt.mean(), color=INK2, lw=1, ls=":")
    ax.text(0.99, yt.mean() + 0.012, f"실제 위험군 비율 {yt.mean() * 100:.1f}%", fontsize=8, color=INK2, ha="right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("원점수 (10분위 구간 평균)"); ax.set_ylabel("그 구간의 실제 위험군 비율")
    ax.set_title("보정곡선 — 원점수는 확률이 아님")
    ax.legend(loc="upper left")
    save(fig, "fig08_calibration.png")

    a_t, s_t, n_t = age[te], sex[te], nch[te]
    sg = [("전체", np.ones(len(yt), bool))] + [(f"성별: {s}", s_t == s) for s in sorted(set(sex))] + \
         [("나이: 60~64", a_t < 65), ("나이: 65~69", (a_t >= 65) & (a_t < 70)), ("나이: 70+", a_t >= 70),
          ("길이: 짧은 절반", n_t <= np.median(n_t)), ("길이: 긴 절반", n_t > np.median(n_t))]
    sub = {}
    for lab, m in sg:
        a, ci = auc_ci(yt[m], ens[m], rng)
        a8, ci8 = auc_ci(yt[m], e800[m], rng)
        ref = risk[m] >= T_REFER
        sub[lab] = {"n": int(m.sum()), "n_positive": int(yt[m].sum()), "auroc": a, "ci95": ci, "auroc_800": a8, "ci95_800": ci8,
                    "mean_raw": round(float(ens[m].mean()), 3), "refer_rate": round(float(ref.mean()), 3),
                    "refer_recall": round(float(ref[yt[m] == 1].mean()), 3),
                    "refer_specificity": round(float((~ref[yt[m] == 0]).mean()), 3)}
    out["subgroups"] = sub
    print(json.dumps(sub, ensure_ascii=False), flush=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    labs = list(sub); yy = np.arange(len(labs))[::-1]
    for lab, yi in zip(labs, yy):
        a, (lo, hi) = sub[lab]["auroc"], sub[lab]["ci95"]
        col = INK if lab == "전체" else C1
        ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(a, yi, "o", color=col, ms=7, mec="white", mew=1.5)
        ax.text(0.862, yi, f"{a:.3f}  (n={sub[lab]['n']}, 위험군 {sub[lab]['n_positive']})", va="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--"); ax.axvline(sub["전체"]["auroc"], color=INK2, lw=1, ls=":")
    ax.set_yticks(yy); ax.set_yticklabels(labs, color=INK)
    ax.set_xlim(0.42, 1.08); ax.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("AUROC (4모델 앙상블, 전체 텍스트, 선: 95% 신뢰구간)")
    ax.set_title("하위집단별 AUROC")
    ax.grid(axis="y", visible=False)
    save(fig, "fig09_subgroup.png")

    # 재학습 4모델(5 epoch)의 화자 점수 사이 순위상관. 배포 가중치의 모델별 예측은 저장되어 있지 않아 재학습 예측을 씁니다
    rp = {m: read_pred(os.path.join(args.pred_dir, "repro", f"{m}_ep5.csv"), "prob") for m in MEMBERS}
    common_ids = [s for s in sid[te] if all(s in rp[m] for m in MEMBERS)]
    M = np.column_stack([[rp[m][s] for s in common_ids] for m in MEMBERS])
    rho = stats.spearmanr(M)[0]
    out["member_agreement_retrained_ep5"] = {"members": MEMBERS, "n": len(common_ids),
                                             "spearman": [[round(float(v), 3) for v in row] for row in rho]}
    fig, ax = plt.subplots(figsize=(4.9, 4.2))
    im = ax.imshow(rho, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0e3d7e"]), vmin=0.3, vmax=1.0)
    for i in range(4):
        for k in range(4):
            ax.text(k, i, f"{rho[i, k]:.2f}", ha="center", va="center", fontsize=9, color="white" if rho[i, k] > 0.6 else INK)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([m.replace("_", "\n", 1) for m in MEMBERS], fontsize=8, color=INK); ax.set_yticklabels(MEMBERS, fontsize=8, color=INK)
    ax.grid(False); ax.set_title("모델 간 점수 순위상관 (재학습 5 epoch)")
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "fig10_model_agreement.png")

    # 재학습 epoch별 평가 AUROC (results/repro_final4.json)
    rj = json.load(open(os.path.join(C.RESULTS, "repro_final4.json"), encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for m, c in zip(MEMBERS, (C1, C2, C3, C4)):
        v = rj["per_epoch_test_auroc"][m]
        ax.plot(range(1, 6), v, "-o", color=c, lw=2, ms=5, mec="white", mew=1, label=m)
    ax.set_xlim(0.8, 5.2); ax.set_xticks(range(1, 6))
    ax.set_xlabel("epoch"); ax.set_ylabel("평가 화자 AUROC")
    ax.set_title("재학습 epoch별 AUROC — 모델마다 가장 좋은 시점이 다름")
    ax.legend(loc="lower left", ncol=2)
    save(fig, "fig11_epoch_curve.png")

    vec, lr = tfidf.steps[0][1], tfidf.steps[1][1]
    names, coef = np.array(vec.get_feature_names_out()), lr.coef_[0]
    o = np.argsort(coef)
    out["tfidf_top_ngrams"] = {"toward_risk": [names[i] for i in o[::-1][:30]], "toward_normal": [names[i] for i in o[:30]]}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("저장:", args.out, flush=True)


if __name__ == "__main__":
    main()
