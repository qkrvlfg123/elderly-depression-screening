# -*- coding: utf-8 -*-
"""07. 종합 보고서용 그림 — 구조 · 트러블슈팅 (fig12~fig20)

06_report_figures.py 와 같은 색 · 글꼴 규약을 씁니다. 모델 가중치를 올리지 않습니다.
입력은 화자 CSV 와 results/ 의 예측 · JSON 뿐입니다.

[실행] python src/07_report_figures_struct.py --csv speakers.csv
"""
import argparse, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Malgun Gothic", "AppleGothic", "NanumGothic",
                    "Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 11.5, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 11,
})
MEMBERS = ["KoBigBird_1234_f", "KoBigBird_2222_f", "KLUE-RoBERTa_888", "KLUE-BERT_42"]
CAL_MIN, CAL_MAX = 0.50, 0.78

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--fig-dir", dest="out", default=os.path.join(ROOT, "docs", "figs"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")

def save(fig, name):
    fig.savefig(os.path.join(a.out, name), facecolor="white"); plt.close(fig)
    print("그림 저장:", name, flush=True)

def box(ax, x, y, w, h, text, fc, ec, fs=8.5, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.5)

def arrow(ax, x1, y1, x2, y2, color=INK2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, color=color, lw=1.2))

spk = pd.read_csv(a.csv)
spk["speaker_id"] = spk["speaker_id"].astype(str)

# ── F12 데이터 퍼널 ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.4, 4.27)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
steps = [("원천 JSON\n약 115,000 개", 1.0, C1),
         ("화자 단위 통합\n5,823 명 · 1.24억 자", 0.86, C1),
         ("라벨 불일치 4명 제외\n5,819 명", 0.72, C2),
         ("화자 단위 8:2 분할", 0.60, C3)]
y = 0.80
for i, (t, frac, col) in enumerate(steps):
    w = 0.30 + 0.46 * frac
    box(ax, (1 - w) / 2, y - 0.14, w, 0.13, t, "#ffffff", col)
    if i < len(steps) - 1: arrow(ax, 0.5, y - 0.145, 0.5, y - 0.195)
    y -= 0.205
box(ax, 0.10, 0.02, 0.36, 0.13, "학습 4,655 명", "#f3f7fd", C1)
box(ax, 0.54, 0.02, 0.36, 0.13, "평가 1,164 명\n(위험군 258)", "#fff6ef", C2)
arrow(ax, 0.42, 0.185, 0.28, 0.155); arrow(ax, 0.58, 0.185, 0.72, 0.155)
ax.set_title("데이터 퍼널 — 원천부터 평가 화자까지", loc="left", fontsize=14.3, fontweight="bold", color=INK)
save(fig, "fig12_funnel.png")

# ── F13 낙관 편향 폭포 ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.4, 3.9))
labels = ["발표 당시\n(기록)", "배포 가중치\n서빙과 같은 처리", "절단점 3점\n기준", "서비스 입력 분량\n앞 800자"]
vals = [0.674, 0.661, 0.659, 0.604]
cols = [INK2, C1, C3, C2]
bars = ax.bar(range(4), vals, color=cols, width=0.56)
for i, v in enumerate(vals):
    ax.text(i, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
for i in range(3):
    ax.annotate("", xy=(i + 0.72, vals[i + 1]), xytext=(i + 0.28, vals[i]),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, linestyle=":"))
    ax.text(i + 0.5, (vals[i] + vals[i + 1]) / 2 + 0.008, f"{vals[i+1]-vals[i]:+.3f}",
            ha="center", fontsize=11.1, color=INK2)
ax.axhline(0.5, color=AXIS, lw=1, ls="--")
ax.text(3.45, 0.503, "무작위 0.5", fontsize=10.4, color=INK2, ha="right")
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=11.1)
ax.set_ylim(0.48, 0.70); ax.set_ylabel("AUROC")
ax.set_title("보고 수치의 이동 — 평가 화자로 고른 값에서 내려온 경로", loc="left")
save(fig, "fig13_optimism.png")

# ── F14 서비스 안에서의 위치 · 담당 구분 ──────────────────────────
fig, ax = plt.subplots(figsize=(8.8, 3.11)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.add_patch(FancyBboxPatch((0.005, 0.20), 0.185, 0.56, boxstyle="round,pad=0.012",
                            fc="#fafafa", ec=AXIS, lw=1.1, ls="--"))
ax.add_patch(FancyBboxPatch((0.225, 0.20), 0.515, 0.56, boxstyle="round,pad=0.012",
                            fc="#f3f7fd", ec=C1, lw=1.8, ls="solid"))
ax.add_patch(FancyBboxPatch((0.805, 0.20), 0.19, 0.56, boxstyle="round,pad=0.012",
                            fc="#fafafa", ec=AXIS, lw=1.1, ls="--"))
ax.text(0.0975, 0.80, "① 수집 · 팀 담당", ha="center", fontsize=11.2, color=INK2)
ax.text(0.4825, 0.80, "② ~ ④ 이 저장소", ha="center", fontsize=12, color=C1, fontweight="bold")
ax.text(0.900, 0.80, "⑤ 전달 · 팀 담당", ha="center", fontsize=11.2, color=INK2)
box(ax, 0.018, 0.515, 0.159, 0.185, "녹화\n오늘의 질문", "#ffffff", AXIS, 7.8, INK2)
box(ax, 0.018, 0.265, 0.159, 0.185, "STT\n음성 → 텍스트", "#ffffff", AXIS, 7.8, INK2)
arrow(ax, 0.0975, 0.510, 0.0975, 0.455, AXIS)
box(ax, 0.240, 0.300, 0.153, 0.365, "전처리\n\n화자 통합\n라벨 검증\nKSSDS 문장 분리", "#ffffff", C1, 7.6)
box(ax, 0.413, 0.300, 0.153, 0.365, "모델링\n\n문장 경계 청킹\n4모델 앙상블\n→ 원점수", "#ffffff", C1, 7.6)
box(ax, 0.586, 0.300, 0.153, 0.365, "판정\n\n보정 0.50~0.78\n행복지수\n3등급", "#ffffff", C1, 7.6)
arrow(ax, 0.393, 0.4825, 0.413, 0.4825, C1); arrow(ax, 0.566, 0.4825, 0.586, 0.4825, C1)
box(ax, 0.815, 0.300, 0.170, 0.365, "웹 화면\n\n행복지수\n자서전 · 숏폼\n상담 권유 문구", "#ffffff", AXIS, 7.6, INK2)
arrow(ax, 0.180, 0.3575, 0.240, 0.420, AXIS)
arrow(ax, 0.739, 0.4825, 0.815, 0.4825, C1)
ax.text(0.777, 0.525, "POST /predict", ha="center", fontsize=9.6, color=C1, fontweight="bold")
ax.text(0.5, 0.075, "경계는 POST /predict 하나. 화면은 happiness_index · grade · message 만 읽습니다.",
        ha="center", fontsize=10.7, color=INK2)
ax.set_title("서비스 안에서의 위치와 담당 구분 (점선 = 팀 담당, 실선 = 이 저장소)",
             loc="left", fontsize=14.3, fontweight="bold", color=INK)
save(fig, "fig14_scope.png")

# ── F15 서버 세 판 비교 ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.4, 4.15)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
cols_h = ["", "학습 · 평가 (02 · 03)", "발표 최종본 server.py", "현재 04_serve_api.py"]
rows = [
    ("청크 경계", "문장 경계", "글자 단위 슬라이싱", "문장 경계"),
    ("KoBigBird", "3,072토큰\n6,000자 × 5", "2,048토큰\n4,096자 × 2", "3,072토큰\n6,000자 × 5"),
    ("KLUE 계열", "512토큰\n800자 × 8", "512토큰\n1,024자 × 5", "512토큰\n800자 × 8"),
    ("청크 집계", "평균", "최댓값", "평균"),
    ("패딩", "max_length", "없음", "max_length"),
]
xs = [0.0, 0.17, 0.42, 0.70]; ws = [0.17, 0.25, 0.28, 0.30]
for j, (x, w, h) in enumerate(zip(xs, ws, cols_h)):
    if h: box(ax, x, 0.875, w, 0.095, h, "#eef3f8" if j != 2 else "#fdeee6",
              AXIS if j != 2 else C2, 8.4)
y = 0.855
for name, *cells in rows:
    hgt = 0.155 if "\n" in cells[0] else 0.105
    y -= hgt + 0.012
    box(ax, xs[0], y, ws[0], hgt, name, "#f7f9fb", AXIS, 8.2, INK2)
    for j, c in enumerate(cells):
        same = (c == cells[0])
        fc = "#ffffff" if j != 1 else ("#fdeee6" if not same else "#ffffff")
        ec = C2 if (j == 1 and not same) else AXIS
        box(ax, xs[j + 1], y, ws[j + 1], hgt, c, fc, ec, 8.2)
ax.text(0.0, 0.015, "주황 = 학습·평가와 다른 칸. 발표 최종본은 다섯 항목이 모두 어긋났고, 현재 저장소는 모두 같습니다.",
        fontsize=10.7, color=C2)
ax.set_title("같은 POST /predict 를 내보낸 서버 세 판", loc="left", fontsize=14.3, fontweight="bold", color=INK)
save(fig, "fig15_three_servers.png")

# ── F16 어텐션 전환 임계 ──────────────────────────────────────────
CPT = 800 / 512.0; THR_TOK = (5 + 2 * 3) * 64; THR_CH = THR_TOK * CPT
def chunks_server(c):
    total = min(c, 8192)
    return [min(4096, total - i) for i in range(0, total, 4096)][:2]
n = spk["n_chars"]
all_chunks, cats = [], {"1청크이고 짧음": 0, "2청크이고 뒤가 짧음": 0, "전부 block_sparse": 0}
for c in n:
    ch = chunks_server(c); all_chunks.extend(ch)
    if any(x < THR_CH for x in ch):
        cats["1청크이고 짧음" if len(ch) == 1 else "2청크이고 뒤가 짧음"] += 1
    else: cats["전부 block_sparse"] += 1
all_chunks = np.array(all_chunks)
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.66), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
bins = np.logspace(np.log10(max(20, all_chunks.min())), np.log10(all_chunks.max() * 1.02), 44)
below = all_chunks[all_chunks < THR_CH]
ax.hist(all_chunks, bins=bins, color=C1, alpha=.85, label="block_sparse 유지")
ax.hist(below, bins=bins, color=C2, label="original_full 로 전환")
ax.axvline(THR_CH, color=INK, lw=1.4, ls="--")
ax.set_yscale("log"); ax.set_ylim(0.7, len(all_chunks))
ax.annotate("704토큰 = 약 1,100자" + chr(10) + "왼쪽 " + f"{len(below):,}" + "개가 전환",
            xy=(THR_CH, 45), xytext=(THR_CH * 0.055, 150), fontsize=10.9, color=INK,
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
ax.set_xscale("log"); ax.set_xlabel("청크 길이 (자, 로그)"); ax.set_ylabel("청크 수 (로그)")
ax.legend(loc="upper left", framealpha=0)
ax.set_title("발표 서버가 만든 청크 " + f"{len(all_chunks):,}" + "개의 길이 분포\n"
             "전환 기준은 (5 + 2 x 3) x 64 = 704토큰", fontsize=12.5)
ax = axes[1]
ks = list(cats.keys()); vs = [cats[k] for k in ks]
ax.barh(range(3), vs, color=[C2, C2, C1], height=0.55)
for i, v in enumerate(vs):
    ax.text(v + len(n) * .012, i, f"{v:,}명 ({100*v/len(n):.1f}%)", va="center", fontsize=11.1, color=INK)
ax.set_yticks(range(3)); ax.set_yticklabels(ks, fontsize=11.1); ax.invert_yaxis()
ax.set_xlim(0, len(n) * 1.3); ax.set_xlabel("화자 수")
hit = cats["1청크이고 짧음"] + cats["2청크이고 뒤가 짧음"]
ax.set_title(f"청크 하나라도 전환에 걸리는 화자\n합계 {hit:,}명 ({100*hit/len(n):.1f}%)", fontsize=12.5)
fig.tight_layout()
save(fig, "fig16_attention_switch.png")

# ── F17 청크 수 포화 ──────────────────────────────────────────────
import math
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.66))
for ax, (nm, cc, mc, col) in zip(axes, [("KoBigBird  4,096자 × 최대 2", 4096, 2, C1),
                                        ("KLUE 계열  1,024자 × 최대 5", 1024, 5, C3)]):
    k = n.apply(lambda c: min(max(1, math.ceil(c / cc)), mc))
    vc = k.value_counts().sort_index()
    ax.bar(vc.index, vc.values, color=[col if i == mc else INK2 for i in vc.index], width=0.6)
    for i, v in zip(vc.index, vc.values):
        ax.text(i, v + len(n) * 0.012, f"{100*v/len(n):.1f}%", ha="center", fontsize=10.7, color=INK)
    ax.set_xticks(list(vc.index)); ax.set_xlabel("청크 수"); ax.set_ylabel("화자 수")
    ax.set_ylim(0, len(n) * 1.12)
    ax.set_title(f"{nm}\n상한 포화 {100*(k == mc).mean():.1f}%", fontsize=12.5)
fig.suptitle("최댓값 집계의 길이 효과가 작동하는 구간 — 상한에 붙으면 더 오르지 않습니다",
             x=0.01, ha="left", fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.93])
save(fig, "fig17_chunk_saturation.png")

# ── F18 길이와 위험도 (현재 구성) ─────────────────────────────────
# 배포 앙상블 점수는 03 이 저장한 final_serving_full.csv 가 정본입니다.
# preds/<모델>_test.csv 는 02 가 남긴 다른 회차(앙상블 AUROC 0.626)라 쓰지 않습니다.
P = pd.read_csv(os.path.join(ROOT, "results", "preds", "final_serving_full.csv"))
P["sid"] = P["sid"].astype(str); P = P.set_index("sid")
P["score"] = ((P["raw"] - CAL_MIN) / (CAL_MAX - CAL_MIN)).clip(0, 1)
df = P.join(spk.set_index("speaker_id")[["n_chars", "PHQ2"]], how="inner")
df["label"] = (df["PHQ2"] >= 2).astype(int)
rho = df["n_chars"].corr(df["score"], method="spearman")
rho_l = df["n_chars"].corr(df["label"], method="spearman")
df["q"] = pd.qcut(df["n_chars"], 4, labels=["Q1\n짧음", "Q2", "Q3", "Q4\n긺"])
g = df.groupby("q", observed=True).agg(med=("n_chars", "median"), sc=("score", "mean"), lb=("label", "mean"))
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.78), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
ax.scatter(df["n_chars"], df["score"], s=7, alpha=0.30, color=C1, edgecolors="none")
ax.set_xscale("log"); ax.set_xlabel("화자 글자 수 (로그)"); ax.set_ylabel("보정 후 위험도")
ax.set_title(f"길이와 위험도 — 스피어만 {rho:+.3f}", fontsize=12.7)
ax = axes[1]
x = np.arange(4); w = 0.38
ax.bar(x - w/2, g["sc"], w, color=C1, label="모델 위험도 평균")
ax.bar(x + w/2, g["lb"], w, color=C2, label="실제 위험군 비율")
for i in range(4):
    ax.text(i - w/2, g["sc"].iloc[i] + 0.006, f"{g['sc'].iloc[i]:.3f}", ha="center", fontsize=10.1, color=INK)
    ax.text(i + w/2, g["lb"].iloc[i] + 0.006, f"{g['lb'].iloc[i]:.3f}", ha="center", fontsize=10.1, color=INK)
ax.set_xticks(x); ax.set_xticklabels([f"{l}\n{int(m):,}자" for l, m in zip(g.index, g["med"])], fontsize=10.4)
ax.set_ylim(0, 0.33); ax.legend(loc="upper center", ncol=2)
ax.set_title(f"글자수 4분위 — 라벨 자체는 {rho_l:+.3f}", fontsize=12.7)
fig.suptitle("현재 구성(청크 평균)에도 길이 효과가 약하게 남아 있습니다. 평가 화자 1,164명",
             x=0.01, ha="left", fontsize=14.3, fontweight="bold", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.92])
save(fig, "fig18_length_bias.png")

# ── F19 두 청킹 함수의 차이 ───────────────────────────────────────
sys.path.insert(0, os.path.join(ROOT, "src"))
import importlib.util
sp = importlib.util.spec_from_file_location("cm", os.path.join(ROOT, "src", "common.py"))
CM = importlib.util.module_from_spec(sp); sp.loader.exec_module(CM)
sub = spk["text"].head(600)
res = []
for nm, cc, mc in [("KoBigBird\n6,000자 × 5", 6000, 5), ("KLUE 계열\n800자 × 8", 800, 8)]:
    d_norm = sum(1 for t in sub if CM.chunk_text_train_legacy(t, cc, mc) != CM.chunk_text(t, cc, mc))
    d_np = sum(1 for t in sub.head(300)
               if CM.chunk_text_train_legacy(re.sub(r"[.!?]", "", str(t)), cc, mc)
               != CM.chunk_text(re.sub(r"[.!?]", "", str(t)), cc, mc))
    res.append((nm, 100 * d_norm / len(sub), 100 * d_np / 300))
fig, ax = plt.subplots(figsize=(7.6, 3.66))
x = np.arange(2); w = 0.36
ax.bar(x - w/2, [r[1] for r in res], w, color=C1, label="문장부호 있는 원문")
ax.bar(x + w/2, [r[2] for r in res], w, color=C2, label="문장부호 제거 (STT 출력 가정)")
for i, r in enumerate(res):
    ax.text(i - w/2, r[1] + 2.5, f"{r[1]:.2f}%", ha="center", fontsize=11.7, color=INK)
    ax.text(i + w/2, r[2] + 2.5, f"{r[2]:.0f}%", ha="center", fontsize=11.7, fontweight="bold", color=C2)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in res], fontsize=11.4)
ax.set_ylim(0, 150); ax.set_ylabel("두 함수 결과가 다른 화자 비율 (%)")
ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.legend(loc="upper left", framealpha=0)
ax.set_title("학습 청킹(chunk_text_train_legacy) ↔ 평가·서빙 청킹(chunk_text)\n"
             "문장부호가 없으면 갈라짐 — 긴 문장을 상한 단위로 쪼개는 줄이 학습 쪽에 없습니다", fontsize=12.7)
save(fig, "fig19_chunker_gap.png")

# ── F20 검증 하네스 ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.4, 3.9)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
items = [("문서 수치 ↔ 결과 JSON 대조", "320 개 항목 일치", C1),
         ("└ 위 대조의 역방향 시험", "22 가지 중 21 가지 잡힘", C2),
         ("재실행 일치", "PYTHONHASHSEED 바꿔도 같은 결과", C1),
         ("└ 재실행 검사 자체의 역방향 시험", "2 / 2 통과", C2),
         ("전처리 공유 검사", "4 가지 통과", C1),
         ("└ 위 검사의 역방향 시험", "4 / 4 잡힘", C2)]
y = 0.92
for name, val, col in items:
    ind = 0.045 if name.startswith("└") else 0.0
    box(ax, 0.01 + ind, y - 0.112, 0.50 - ind, 0.102, name, "#ffffff", col, 8.6)
    box(ax, 0.54, y - 0.112, 0.45, 0.102, val, "#f7f9fb", AXIS, 8.6, INK2)
    y -= 0.136
ax.text(0.01, 0.015, "검사가 통과했다는 사실만으로는 그 검사가 무엇을 막는지 알 수 없습니다. "
                      "그래서 모든 검사에 역방향 시험을 붙입니다.", fontsize=10.9, color=INK2)
ax.set_title("검증 하네스 — 검사와 그 검사의 역방향 시험 (전부 CI)", loc="left",
             fontsize=14.3, fontweight="bold", color=INK)
save(fig, "fig20_harness.png")
print("완료")
