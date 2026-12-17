# -*- coding: utf-8 -*-
"""
추론 엔진 단독 시연 (Gradio)

웹 화면을 거치지 않고 이 저장소의 범위(② 전처리 ~ ④ 판정)만 브라우저에서 확인하는 도구.
점수 계산은 `04_serve_api.py` 의 함수를 그대로 불러 씁니다. 시연용 코드를 따로 두면
서버와 값이 갈라지므로, 로딩 · 청킹 · 집계 · 보정 · 등급을 한 군데서만 정의합니다.

  입력  : 답변 텍스트 한 덩어리 (STT 출력 자리)
  출력  : 행복지수 · 등급 · 문구 · 원점수 · 모델별 점수 · 모델이 실제로 읽은 청크 · 소요 시간

[실행]
    pip install -r requirements.txt gradio
    python src/demo_gradio.py                       # http://127.0.0.1:7860
    python src/demo_gradio.py --models <폴더> --port 7860

배포 가중치 4개가 `saved_models/final/<모델명>/` 에 있고 `ensemble.json` 이 있어야 합니다
(03_evaluate_final.py 가 만듭니다). 가중치가 없으면 점수를 지어내지 않고 종료합니다.

[가중치 없이 되는 것]
    python src/demo_gradio.py --chunks-only "텍스트..."    # 청킹 경계만 출력

주의: 진단 도구가 아니라 선별 · 권유용. 등급 경계와 점수 재조정 구간은 시연 문장으로 정한
초기값이고 데이터로 맞춘 값이 아닙니다(README §6.2). 성능은 평가 화자 1,164명 기준이며
실제 서비스 사용자의 발화와 STT 출력으로는 시험하지 않았습니다(README §7.1).
"""
import os
import sys
import time
import argparse
import importlib.util

MAX_CHARS = 20000          # 입력 상한. 넘으면 앞에서부터만 쓰고 알립니다
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)    # common.py 를 04_serve_api.py 와 같은 경로에서 찾게 합니다

import common as C         # noqa: E402  (경로 설정 뒤에 가져옵니다)

# 합성 예시. 실제 데이터의 구술이 아니라 화면 확인용으로 지어낸 문장입니다.
EXAMPLES = [
    "그때는 참 재미있었지요. 동네 사람들하고 밤늦게까지 이야기도 하고, 아이들 크는 것 보는 게 제일 좋았어요. 요즘도 아침에 일어나면 라디오 켜 놓고 화분에 물을 줍니다.",
    "요새는 사람 만나는 일이 거의 없어요. 자식들은 바쁘니까 전화도 어쩌다 하고, 집에 혼자 있으면 하루가 참 길어요. 밥도 그냥 대충 먹고 누워 있습니다.",
]


def load_server_module():
    """04_serve_api.py 를 모듈로 불러옵니다. 파일명이 숫자로 시작해 import 문으로는 못 가져옵니다."""
    path = os.path.join(SRC, "04_serve_api.py")
    spec = importlib.util.spec_from_file_location("serve_api", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as e:
        sys.exit(f"""[설치 필요] 04_serve_api.py 를 불러오지 못했습니다: {e}
  pip install -r requirements.txt gradio""")
    return mod


def chunk_report(text, chunk_chars, max_chunks):
    """모델이 실제로 읽는 청크를 사람이 볼 수 있게 적습니다(README §3.3)."""
    chunks = C.chunk_text(text, chunk_chars, max_chunks)
    used = sum(len(c) for c in chunks)
    lines = [f"입력 {len(text):,}자 → 청크 {len(chunks)}개 · 읽은 글자 {used:,}자 "
             f"(청크 {chunk_chars:,}자 × 최대 {max_chunks}개)"]
    if used < len(text):
        lines.append(f"읽지 않은 글자 {len(text) - used:,}자. 청크 상한을 넘은 뒤쪽이거나, "
                     "20자 이하라서 버려진 조각이다(common.chunk_text).")
    for i, c in enumerate(chunks, 1):
        head = c[:60].replace("\n", " ")
        lines.append(f"  {i}. {len(c):,}자  {head}{'…' if len(c) > 60 else ''}")
    return "\n".join(lines)


def build_scorer(serve):
    """텍스트 → (요약 표, 모델별 점수, 청크 내역) 을 돌려주는 함수를 만듭니다."""

    def score(text):
        text = (text or "").strip()
        if not text:
            return [["입력 없음", "텍스트를 입력하세요"]], {}, ""
        note = ""
        if len(text) > MAX_CHARS:
            note = f"입력이 {len(text):,}자라 앞 {MAX_CHARS:,}자만 사용했습니다.\n"
            text = text[:MAX_CHARS]

        t0 = time.time()
        try:
            per_model = {m["name"]: round(serve.predict_one(text, m), 4) for m in serve.loaded}
        except Exception as e:                       # 추론 실패를 화면에 그대로 적습니다
            return [["추론 실패", f"{type(e).__name__}: {e}"]], {}, note
        elapsed = time.time() - t0

        raw = sum(per_model.values()) / len(per_model)
        risk = serve.calibrate(raw)
        happiness, grade, emoji, message = serve.to_grade(risk)

        summary = [
            ["등급", f"{emoji} {grade}"],
            ["행복지수", f"{happiness} / 100"],
            ["화면 문구", message],
            ["위험도(보정 후)", f"{risk:.4f}"],
            ["원점수(모델 평균)", f"{raw:.4f}"],
            ["등급 경계", f"관찰 {serve.THRESHOLDS['watch']} · 상담 권유 {serve.THRESHOLDS['refer']}"],
            ["추론 시간", f"{elapsed:.1f}초 ({len(serve.loaded)}개 모델 순차)"],
        ]
        first = serve.loaded[0]
        chunks = note + chunk_report(text, first["chunk_chars"], first["max_chunks"])
        return summary, per_model, chunks

    return score


def launch(serve, port, host):
    try:
        import gradio as gr
    except ImportError:
        sys.exit("[설치 필요] pip install gradio")

    score = build_scorer(serve)
    names = ", ".join(m["name"] for m in serve.loaded)

    with gr.Blocks(title="우울 위험 선별 엔진 시연") as app:
        gr.Markdown(
            "## 우울 위험 선별 엔진 시연\n"
            f"로딩된 모델: **{names}** · 장치 `{serve.DEVICE}`\n\n"
            "서비스 화면을 거치지 않고 추론 엔진만 확인하는 도구. 점수 계산은 "
            "`04_serve_api.py` 의 `POST /predict` 와 같은 함수를 씁니다.\n\n"
            "> 진단이 아니라 선별 · 권유용. 등급 경계와 점수 재조정 구간은 시연 문장으로 정한 "
            "초기값이고(README §6.2), 성능은 평가 화자 1,164명 기준(전체 텍스트 AUROC 0.661 · "
            "앞 800자 0.604)입니다. 실제 사용자의 발화와 STT 출력으로는 시험하지 않았습니다."
        )
        with gr.Row():
            with gr.Column():
                box = gr.Textbox(label="답변 텍스트 (STT 출력 자리)", lines=12,
                                 placeholder="어르신 답변 텍스트를 넣으세요.")
                btn = gr.Button("판정", variant="primary")
                gr.Examples(EXAMPLES, inputs=box,
                            label="합성 예시 (실제 데이터가 아니라 화면 확인용 문장)")
            with gr.Column():
                out_sum = gr.Dataframe(headers=["항목", "값"], label="판정 결과",
                                       wrap=True, interactive=False)
                out_models = gr.JSON(label="모델별 원점수")
                out_chunks = gr.Textbox(label="모델이 실제로 읽은 범위", lines=8)
        btn.click(score, inputs=box, outputs=[out_sum, out_models, out_chunks])
        box.submit(score, inputs=box, outputs=[out_sum, out_models, out_chunks])

    app.launch(server_name=host, server_port=port)


def main():
    ap = argparse.ArgumentParser(description="추론 엔진 단독 시연 (Gradio)")
    ap.add_argument("--models", default=os.path.join(C.ROOT, "saved_models", "final"),
                    help="배포 가중치 폴더 (기본 saved_models/final)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1", help="기본은 로컬만. 외부 공개는 0.0.0.0")
    ap.add_argument("--chunks-only", metavar="텍스트",
                    help="가중치 없이 청킹 경계만 출력합니다")
    ap.add_argument("--chunk-chars", type=int, default=800,
                    help="--chunks-only 의 청크 크기 (기본 800: KLUE 계열 설정)")
    ap.add_argument("--max-chunks", type=int, default=8,
                    help="--chunks-only 의 최대 청크 수 (기본 8: KLUE 계열 설정)")
    args = ap.parse_args()

    if args.chunks_only:
        print(chunk_report(args.chunks_only, args.chunk_chars, args.max_chunks))
        return

    serve = load_server_module()
    serve.load_models(args.models)
    if not serve.loaded:
        sys.exit(
            f"[중단] 모델을 로딩하지 못했습니다: {args.models}\n"
            "  배포 가중치 4개와 ensemble.json 이 필요합니다 (03_evaluate_final.py 가 만듭니다).\n"
            "  가중치 없이 확인할 것: python src/demo_gradio.py --chunks-only \"텍스트...\""
        )
    launch(serve, args.port, args.host)


if __name__ == "__main__":
    main()
