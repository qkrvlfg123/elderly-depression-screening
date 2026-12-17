# -*- coding: utf-8 -*-
"""08. 종합 보고서용 그림 — 데이터 점검 · 통계 검정 · SHAP 검증 (fig21~fig30)

06_report_figures.py 와 같은 색 · 글꼴 규약을 씁니다. 모델 가중치를 올리지 않고,
트랜스포머 점수는 03 이 저장한 results/preds/final_serving_full.csv 를 읽습니다.
SHAP 은 설명용으로 다시 학습한 TF-IDF 로지스틱에 붙입니다(배포 모델이 아닙니다).

[실행] python src/08_report_figures_data.py --csv speakers.csv
"""
import argparse, json, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 11.5, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 11,
})
SEED, CUT, MAX_CHARS = 42, 2, 20000
MEMBERS = ["KoBigBird_1234_f", "KoBigBird_2222_f", "KLUE-RoBERTa_888", "KLUE-BERT_42"]

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--fig-dir", dest="out", default=os.path.join(ROOT, "docs", "figs")); ap.add_argument("--stats", default=os.path.join(ROOT, "results", "report_data_stats.json"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
S = {}

def save(fig, name):
    fig.savefig(os.path.join(a.out, name), facecolor="white"); plt.close(fig)
    print("그림 저장:", name, flush=True)

sys.path.insert(0, os.path.join(ROOT, "src"))
import importlib.util
sp = importlib.util.spec_from_file_location("cm", os.path.join(ROOT, "src", "common.py"))
CM = importlib.util.module_from_spec(sp); sp.loader.exec_module(CM)

df = pd.read_csv(a.csv)
df["speaker_id"] = df["speaker_id"].astype(str)
df = df[~df["speaker_id"].isin(CM.EXCLUDE_SPEAKERS)].reset_index(drop=True)
y = (df["PHQ2"] >= CUT).astype(int).values
# 평가 화자는 저장된 예측 파일을 정본으로 씁니다. common.final_test_ids 는
# 문장 분리 후 CSV(5,819행) 기준이라, 원문 CSV(5,823행)로 부르면 다른 분할이 나옵니다.
te_ids = set(pd.read_csv(os.path.join(ROOT, "results", "preds",
                                      "KLUE-BERT_42_test.csv"))["sid"].astype(str))
te = df["speaker_id"].isin(te_ids).values
assert te.sum() == len(te_ids), f"평가 화자 불일치: {te.sum()} vs {len(te_ids)}"
print("화자 %d, 위험군 %d, 평가 %d" % (len(df), y.sum(), te.sum()), flush=True)
S["n_speakers"] = int(len(df)); S["n_positive"] = int(y.sum()); S["n_test"] = int(te.sum())

# ══ fig21 두 선별 문항의 분포와 관계 ══════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.54))
for ax, col, nm, col_c in [(axes[0], "PHQ2", "우울 2문항 합", C1), (axes[1], "GAD2", "불안 2문항 합", C3)]:
    v = df[col].dropna().astype(int)
    cnt = v.value_counts().sort_index()
    ax.bar(cnt.index, cnt.values, color=col_c, width=0.68)
    for k, c in cnt.items():
        ax.text(k, c + cnt.max() * .015, f"{c:,}", ha="center", fontsize=9.6, color=INK)
    ax.set_xticks(range(0, 9)); ax.set_xlabel("합산 점수 (0~8)"); ax.set_ylabel("화자 수")
    ax.set_title(f"{nm}  (중앙값 {v.median():.0f}, 평균 {v.mean():.2f})", fontsize=12.5)
ax = axes[2]
rho, p = stats.spearmanr(df["PHQ2"], df["GAD2"])
ct = pd.crosstab(df["PHQ2"], df["GAD2"])
im = ax.imshow(np.log1p(ct.values), cmap="Blues", origin="lower", aspect="auto")
ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns, fontsize=9.8)
ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index, fontsize=9.8)
ax.set_xlabel("불안 2문항"); ax.set_ylabel("우울 2문항"); ax.grid(False)
ax.set_title(f"두 척도의 동반 분포  (스피어만 {rho:.3f})", fontsize=12.5)
fig.suptitle("선별 문항 분포 — 우울과 불안이 강하게 같이 움직입니다", x=0.01, ha="left",
             fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, "fig21_items.png")
S["phq_gad_spearman"] = round(float(rho), 4); S["phq_gad_p"] = float(p)

# ══ fig22 라벨과 공변량의 관계 ════════════════════════════════════
conts = [("연령", "age"), ("글자 수", "n_chars"), ("키워드 수", "n_keywords"), ("교육 연수", "edu")]
rows = []
for nm, col in conts:
    v = pd.to_numeric(df[col], errors="coerce")
    m = v.notna().values
    rb, prb = stats.pointbiserialr(y[m], v[m])
    rs, prs = stats.spearmanr(y[m], v[m])
    u, pu = stats.mannwhitneyu(v[m][y[m] == 1], v[m][y[m] == 0], alternative="two-sided")
    n1, n0 = (y[m] == 1).sum(), (y[m] == 0).sum()
    rbc = 2 * u / (n1 * n0) - 1           # 순위양분 효과크기
    z = stats.norm.ppf(0.975)
    se = 1 / np.sqrt(m.sum() - 3)
    lo, hi = np.tanh(np.arctanh(rb) - z * se), np.tanh(np.arctanh(rb) + z * se)
    rows.append((nm, rb, lo, hi, rs, pu, rbc,
                 float(np.median(v[m][y[m] == 1])), float(np.median(v[m][y[m] == 0]))))
S["covariates"] = [{"name": r[0], "pointbiserial": round(r[1], 4), "ci95": [round(r[2], 4), round(r[3], 4)],
                    "spearman": round(r[4], 4), "mannwhitney_p": float(r[5]),
                    "rank_biserial": round(r[6], 4),
                    "median_pos": r[7], "median_neg": r[8]} for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.66), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
ys = np.arange(len(rows))
ax.errorbar([r[1] for r in rows], ys,
            xerr=[[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]],
            fmt="o", color=C1, ecolor=AXIS, capsize=3, ms=6)
ax.axvline(0, color=INK, lw=1)
for i, r in enumerate(rows):
    ax.text(0.145, i, f"r={r[1]:+.3f}  p={r[5]:.3g}", va="center", fontsize=10.4, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=11.7); ax.invert_yaxis()
ax.set_xlim(-0.12, 0.30); ax.set_xlabel("점이연 상관 (라벨 대비)")
ax.set_title("연속형 공변량 — 전부 0 근처", fontsize=12.7)
ax = axes[1]
cats = [("성별", "sex"), ("학력 구간", None)]
df["_edu_bin"] = pd.cut(pd.to_numeric(df["edu"], errors="coerce"),
                        [-1, 6, 9, 12, 100], labels=["~6년", "7~9년", "10~12년", "13년~"])
labs, chis = [], []
for nm, col in [("성별", "sex"), ("학력 구간", "_edu_bin")]:
    ct = pd.crosstab(df[col], y)
    chi2, pv, dof, _ = stats.chi2_contingency(ct)
    v_cramer = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    labs.append((nm, f"χ²={chi2:.1f}  p={pv:.2g}"))
    chis.append(v_cramer)
    S.setdefault("categorical", []).append({"name": nm, "chi2": round(float(chi2), 3),
                                            "p": float(pv), "cramers_v": round(float(v_cramer), 4)})
ax.barh(range(len(chis)), chis, color=C3, height=0.42)
for i, v in enumerate(chis):
    ax.text(v + max(chis) * .03, i - .13, f"{v:.3f}", va="center", fontsize=11.7,
            fontweight="bold", color=INK)
    ax.text(v + max(chis) * .03, i + .17, labs[i][1], va="center", fontsize=9.8, color=INK2)
ax.set_yticks(range(len(labs))); ax.set_yticklabels([l[0] for l in labs], fontsize=11.7)
ax.invert_yaxis()
ax.set_xlim(0, max(chis) * 2.3); ax.set_xlabel("Cramér's V (연관 강도)")
ax.set_title("범주형 공변량 — 통계적으로 유의하나 연관은 약합니다", fontsize=12.7)
fig.suptitle("라벨과 공변량의 관계 — 텍스트 밖 변수로는 거의 설명되지 않습니다",
             x=0.01, ha="left", fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, "fig22_covariates.png")

# ══ fig23 다중공선성 ══════════════════════════════════════════════
num = df[["age", "edu", "n_keywords", "n_chars", "GAD2"]].apply(pd.to_numeric, errors="coerce").dropna()
num.columns = ["연령", "교육", "키워드", "글자수", "불안"]   # 축 라벨이 겹치지 않게 짧은 한글로
corr = num.corr(method="spearman")
vifs = []
for c in num.columns:
    X = num.drop(columns=[c]).values; t = num[c].values
    r2 = LinearRegression().fit(X, t).score(X, t)
    vifs.append(1 / max(1e-9, 1 - r2))
S["vif"] = {c: round(float(v), 3) for c, v in zip(num.columns, vifs)}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=10.4,
                color="white" if abs(corr.values[i, j]) > .55 else INK)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, fontsize=10.4, rotation=0)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=10.4); ax.grid(False)
ax.set_title("공변량 스피어만 상관", fontsize=12.7)
ax = axes[1]
ax.barh(range(len(vifs)), vifs, color=[C2 if v >= 5 else C1 for v in vifs], height=0.5)
ax.axvline(5, color=C2, ls="--", lw=1); ax.text(5.05, -0.45, "VIF 5", fontsize=10.4, color=C2)
for i, v in enumerate(vifs): ax.text(v + .03, i, f"{v:.2f}", va="center", fontsize=11.1, color=INK)
ax.set_yticks(range(len(vifs))); ax.set_yticklabels(num.columns, fontsize=11.1); ax.invert_yaxis()
ax.set_xlim(0, max(max(vifs) * 1.35, 6)); ax.set_xlabel("분산팽창계수 (VIF)")
ax.set_title("다중공선성 — 전부 기준 아래", fontsize=12.7)
fig.suptitle("공변량 구조 점검", x=0.01, ha="left", fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, "fig23_collinearity.png")

# ══ fig24 분할 동질성 ═════════════════════════════════════════════
checks = []
for nm, col in [("연령", "age"), ("글자 수", "n_chars"), ("키워드 수", "n_keywords"), ("교육 연수", "edu")]:
    v = pd.to_numeric(df[col], errors="coerce")
    m = v.notna().values
    u, pv = stats.mannwhitneyu(v[m & te], v[m & ~te], alternative="two-sided")
    checks.append((nm, float(v[te].median()), float(v[~te].median()), pv))
ct = pd.crosstab(te, y); chi2, p_lab, _, _ = stats.chi2_contingency(ct)
ct2 = pd.crosstab(te, df["sex"]); chi2s, p_sex, _, _ = stats.chi2_contingency(ct2)
S["split_homogeneity"] = {"label_p": float(p_lab), "sex_p": float(p_sex),
                          "continuous": [{"name": c[0], "median_test": c[1], "median_train": c[2],
                                          "p": float(c[3])} for c in checks]}
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.66), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes[0]
x = np.arange(len(checks)); w = 0.36
ax.bar(x - w/2, [c[2] for c in checks], w, color=C1, label=f"학습 {int((~te).sum()):,}명")
ax.bar(x + w/2, [c[1] for c in checks], w, color=C2, label=f"평가 {int(te.sum()):,}명")
ax.set_yscale("log"); ax.set_ylabel("중앙값 (로그)")
ax.set_xticks(x); ax.set_xticklabels([f"{c[0]}\np={c[3]:.2f}" for c in checks], fontsize=10.4)
ax.legend(loc="upper left")
ax.set_title("연속형 변수 중앙값 — 분할 간 차이 없음", fontsize=12.7)
ax = axes[1]
rates = [y[~te].mean(), y[te].mean()]
ax.bar([0, 1], rates, color=[C1, C2], width=0.5)
for i, v in enumerate(rates):
    ax.text(i, v + .004, f"{v*100:.1f}%", ha="center", fontsize=13, fontweight="bold", color=INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["학습", "평가"], fontsize=11.7)
ax.set_ylim(0, 0.32); ax.set_ylabel("위험군 비율")
ax.set_title(f"라벨 비율  χ² p={p_lab:.2f} · 성별 p={p_sex:.2f}", fontsize=12.7)
fig.suptitle("화자 단위 8:2 분할의 동질성 — 층화하지 않았는데도 치우치지 않았습니다",
             x=0.01, ha="left", fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, "fig24_split.png")
json.dump(S, open(a.stats, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("1부 완료", flush=True)

# ══════════════════════════════════════════════════════════════════
# 2부. 텍스트 기준 모델 · SHAP · 성능 검증
# ══════════════════════════════════════════════════════════════════
text = df["text"].astype(str).str[:MAX_CHARS].values

# 보고 기준선과 같은 설정 (05_baseline.py)
char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=5, max_features=200000)
Xc_tr = char_vec.fit_transform(text[~te]); Xc_te = char_vec.transform(text[te])
clf_c = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xc_tr, y[~te])
p_char = clf_c.predict_proba(Xc_te)[:, 1]
auc_char = roc_auc_score(y[te], p_char)
print("char TF-IDF AUROC %.4f (보고값 0.646)" % auc_char, flush=True)

# 해석용 어절 모델 (보고 기준선이 아니라 설명 보조)
word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=10, max_features=60000,
                           token_pattern=r"(?u)\b\w\w+\b")
Xw_tr = word_vec.fit_transform(text[~te]); Xw_te = word_vec.transform(text[te])
clf_w = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xw_tr, y[~te])
p_word = clf_w.predict_proba(Xw_te)[:, 1]
auc_word = roc_auc_score(y[te], p_word)
print("word TF-IDF AUROC %.4f" % auc_word, flush=True)
S["auc_char_tfidf"] = round(float(auc_char), 4); S["auc_word_tfidf"] = round(float(auc_word), 4)

# ── SHAP (선형 모델은 해석적으로 정확: phi_i = beta_i * (x_i - E[x_i])) ──
# 선형 모델의 SHAP 은 phi_i = beta_i * (x_i - E[x_i]) 로 정확히 떨어집니다.
# shap.LinearExplainer 는 배경을 100개로 추려 근사하므로 직접 계산합니다.
import shap  # 설치 확인용(값은 아래에서 직접 계산)
beta = clf_w.coef_.ravel()
bg_mean = np.asarray(Xw_tr.mean(axis=0)).ravel()
SV = np.asarray(Xw_te.toarray() - bg_mean) * beta
# shap 라이브러리 값과 어긋나지 않는지 표본으로 대조
_e = shap.LinearExplainer(clf_w, Xw_tr, feature_perturbation="interventional")
_chk = np.asarray(_e.shap_values(Xw_te[:50]))
S["shap_max_abs_diff_vs_library"] = round(float(np.abs(_chk - SV[:50]).max()), 6)
print("SHAP 해석적 계산 vs 라이브러리 최대 차 %.2e" % S["shap_max_abs_diff_vs_library"], flush=True)
feat = np.array(word_vec.get_feature_names_out())
mean_abs = np.abs(SV).mean(axis=0)
top = np.argsort(mean_abs)[::-1][:20]
S["shap_top"] = [{"feature": feat[i], "mean_abs_shap": round(float(mean_abs[i]), 5),
                  "coef": round(float(beta[i]), 4)} for i in top]

fig, ax = plt.subplots(figsize=(7.8, 5.37))
order = top[::-1]
cols = [C2 if beta[i] > 0 else C1 for i in order]
ax.barh(range(len(order)), mean_abs[order], color=cols, height=0.62)
for i, j in enumerate(order):
    ax.text(mean_abs[j] * 1.03, i, f"{mean_abs[j]:.4f}", va="center", fontsize=9.9, color=INK)
ax.set_yticks(range(len(order))); ax.set_yticklabels(feat[order], fontsize=10.9)
ax.set_xlabel("평균 |SHAP| (평가 화자 1,164명)")
ax.set_xlim(0, mean_abs[top].max() * 1.22)
ax.set_title("SHAP 전역 중요도 상위 20 — 주황 = 위험 방향, 파랑 = 안정 방향\n"
             f"해석용 어절 TF-IDF 로지스틱 (AUROC {auc_word:.3f})", fontsize=12.7)
save(fig, "fig25_shap_bar.png")

fig = plt.figure(figsize=(7.8, 7.6))
shap.summary_plot(SV[:, top], Xw_te[:, top].toarray(), feature_names=feat[top],
                  show=False, max_display=20, plot_size=None)
plt.title("SHAP beeswarm — 값이 클수록(붉을수록) 그 표현이 많이 쓰인 화자", fontsize=12.7, loc="left")
plt.xlabel("SHAP 값 (로그 오즈 기여)")
save(plt.gcf(), "fig26_shap_beeswarm.png")

# 개별 설명 2건: 가장 높은 점수 / 가장 낮은 점수
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.39))
for ax, idx, nm in [(axes[0], int(np.argmax(p_word)), "가장 위험 쪽으로 읽힌 화자"),
                    (axes[1], int(np.argmin(p_word)), "가장 안정 쪽으로 읽힌 화자")]:
    sv = SV[idx]; k = np.argsort(np.abs(sv))[::-1][:10][::-1]
    ax.barh(range(len(k)), sv[k], color=[C2 if v > 0 else C1 for v in sv[k]], height=0.6)
    ax.set_yticks(range(len(k))); ax.set_yticklabels(feat[k], fontsize=10.4)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("SHAP 값")
    ax.set_title(f"{nm}  (점수 {p_word[idx]:.3f}, 실제 {'위험군' if y[te][idx] else '비위험군'})", fontsize=12.2)
fig.suptitle("개별 설명 — 같은 모델이 한 사람을 어떻게 읽었는지", x=0.01, ha="left",
             fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, "fig27_shap_local.png")

# ── fig28 PR 곡선 ────────────────────────────────────────────────
# 배포 앙상블 점수는 03 이 저장한 final_serving_full.csv 를 씁니다.
# preds/<모델>_test.csv 는 02 가 남긴 다른 회차라 AUROC 가 0.626 으로 다릅니다.
FS = pd.read_csv(os.path.join(ROOT, "results", "preds", "final_serving_full.csv"))
FS["sid"] = FS["sid"].astype(str); FS = FS.set_index("sid")
sid_order = df.loc[te, "speaker_id"].values
p_ens = FS.loc[sid_order, "raw"].values
S["auc_ensemble"] = round(float(roc_auc_score(y[te], p_ens)), 4)
assert abs(S["auc_ensemble"] - 0.6613) < 5e-4, S["auc_ensemble"]
y_te = y[te]
X_demo = df.loc[:, ["age", "edu", "n_keywords"]].apply(pd.to_numeric, errors="coerce").fillna(0).values
X_demo = np.column_stack([X_demo, (df["sex"].astype(str) == df["sex"].astype(str).mode()[0]).astype(int)])
demo_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
p_demo = demo_pipe.fit(X_demo[~te], y[~te]).predict_proba(X_demo[te])[:, 1]

fig, ax = plt.subplots(figsize=(5.6, 5.12))
for p_, nm, col in [(p_ens, "4모델 앙상블", C1), (p_char, "TF-IDF (char)", C3),
                    (p_word, "TF-IDF (word)", C4), (p_demo, "인구학", INK2)]:
    pr, rc, _ = precision_recall_curve(y_te, p_)
    apv = average_precision_score(y_te, p_)
    ax.plot(rc, pr, color=col, lw=1.8, label=f"{nm}  AP={apv:.3f}")
    S.setdefault("average_precision", {})[nm] = round(float(apv), 4)
ax.axhline(y_te.mean(), color=C2, ls="--", lw=1.2)
ax.text(0.02, y_te.mean() + .008, f"무작위 기준 {y_te.mean():.3f}", fontsize=10.4, color=C2)
ax.set_xlabel("재현율"); ax.set_ylabel("정밀도"); ax.set_ylim(0, 0.65); ax.legend(loc="upper right")
ax.set_title("정밀도-재현율 곡선 — 불균형 데이터에서 ROC 보다 솔직한 그림", fontsize=12.7)
save(fig, "fig28_pr_curve.png")

# ── fig29 교차검증 분산 · 학습곡선 ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
ax = axes[0]
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds_c, folds_d = [], []
for tr_i, va_i in skf.split(text, y):
    v = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=5, max_features=200000)
    Xa = v.fit_transform(text[tr_i]); Xb = v.transform(text[va_i])
    m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xa, y[tr_i])
    folds_c.append(roc_auc_score(y[va_i], m.predict_proba(Xb)[:, 1]))
    folds_d.append(roc_auc_score(y[va_i], make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight="balanced")).fit(X_demo[tr_i], y[tr_i]).predict_proba(X_demo[va_i])[:, 1]))
S["cv5_tfidf"] = [round(float(v), 4) for v in folds_c]
S["cv5_demo"] = [round(float(v), 4) for v in folds_d]
x = np.arange(5); w = 0.36
ax.bar(x - w/2, folds_d, w, color=INK2, label=f"인구학  {np.mean(folds_d):.3f} ± {np.std(folds_d):.3f}")
ax.bar(x + w/2, folds_c, w, color=C3, label=f"TF-IDF  {np.mean(folds_c):.3f} ± {np.std(folds_c):.3f}")
ax.axhline(0.5, color=AXIS, ls="--", lw=1)
ax.set_xticks(x); ax.set_xticklabels([f"폴드 {i+1}" for i in range(5)], fontsize=11.1)
ax.set_ylim(0.45, 0.72); ax.set_ylabel("AUROC"); ax.legend(loc="upper left")
ax.set_title("5-폴드 교차검증 — 폴드 간 분산", fontsize=12.7)
ax = axes[1]
sizes = np.linspace(0.15, 1.0, 6)
tr_sc, va_sc = [], []
Xw_all = word_vec.transform(text)
for s_ in sizes:
    n_ = int(s_ * (~te).sum())
    idx = np.random.default_rng(SEED).permutation(np.where(~te)[0])[:n_]
    m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xw_all[idx], y[idx])
    tr_sc.append(roc_auc_score(y[idx], m.predict_proba(Xw_all[idx])[:, 1]))
    va_sc.append(roc_auc_score(y[te], m.predict_proba(Xw_all[te])[:, 1]))
ax.plot(sizes * (~te).sum(), tr_sc, "o-", color=C2, label="학습 집합")
ax.plot(sizes * (~te).sum(), va_sc, "o-", color=C1, label="평가 집합")
ax.set_xlabel("학습 화자 수"); ax.set_ylabel("AUROC"); ax.set_ylim(0.4, 1.05); ax.legend(loc="center right")
ax.set_title("학습 곡선 — 학습 %.2f / 평가 %.2f 의 큰 틈" % (tr_sc[-1], va_sc[-1]),
             fontsize=12.7)
S["learning_curve"] = {"sizes": [int(s * (~te).sum()) for s in sizes],
                       "train": [round(float(v), 4) for v in tr_sc],
                       "test": [round(float(v), 4) for v in va_sc]}
fig.suptitle("일반화 점검", x=0.01, ha="left", fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, "fig29_cv_learning.png")

# ── fig30 순열검정 ───────────────────────────────────────────────
rng = np.random.default_rng(SEED)
null = np.array([roc_auc_score(rng.permutation(y_te), p_ens) for _ in range(2000)])
obs = roc_auc_score(y_te, p_ens)
pval = (np.sum(null >= obs) + 1) / (len(null) + 1)
S["permutation"] = {"n": 2000, "null_mean": round(float(null.mean()), 4),
                    "null_max": round(float(null.max()), 4), "observed": round(float(obs), 4),
                    "p_value": float(pval)}
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.hist(null, bins=48, color=AXIS)
ax.axvline(obs, color=C2, lw=2)
ax.text(obs - 0.004, ax.get_ylim()[1] * .92, f"관측 {obs:.3f}", ha="right", fontsize=11.7,
        color=C2, fontweight="bold")
ax.text(null.mean(), ax.get_ylim()[1] * .55, f"귀무 평균 {null.mean():.3f}\n최대 {null.max():.3f}",
        ha="center", fontsize=10.9, color=INK2)
ax.set_xlabel("라벨을 섞었을 때의 AUROC"); ax.set_ylabel("횟수")
ax.set_title(f"순열검정 2,000회 — p = {pval:.4f}", fontsize=12.7)
save(fig, "fig30_permutation.png")

json.dump(S, open(a.stats, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("2부 완료", flush=True)
