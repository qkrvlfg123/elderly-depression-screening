# -*- coding: utf-8 -*-
"""전처리가 한 곳에만 있는지 검사합니다.

실행:  python src/check_preprocess_shared.py            (데이터·모델 가중치·네트워크 불필요)
       python src/check_preprocess_shared.py --selftest (이 검사 자체의 역방향 시험)

왜 필요한가가 아니라 무엇을 막는가를 적습니다. 발표 최종본 서버(modeling/server.py)는
토크나이저 호출에서 padding 인자를 빠뜨렸습니다. KoBigBird는 입력 길이에 따라 어텐션 방식이
바뀌므로(block_size 64 · num_random_blocks 3 → 704토큰 이하는 original_full 로 전환),
그 한 줄 때문에 평가와 다른 연산을 했습니다. 터지지도 느려지지도 않고 그럴듯한 점수가 나오는
고장이라 시험으로도 안 걸립니다.

전처리 인자가 파일마다 적혀 있으면 같은 일이 다시 일어납니다. 그래서 토크나이저 호출과
청킹을 common.py 에만 두고, 다른 파일에 생기면 여기서 실패시킵니다.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SELF = os.path.basename(__file__)

# common.py 밖에 있으면 안 되는 것
TOKENIZER_MARKS = ['padding="max_length"', 'return_tensors="pt"']
CHUNK_REGEX_MARK = '(?<=[.!?])'


def py_files(src_dir):
    for n in sorted(os.listdir(src_dir)):
        if n.endswith(".py") and n not in ("common.py", SELF):
            yield n, os.path.join(src_dir, n)


def check_a(src_dir, fail):
    """토크나이저를 common.py 밖에서 직접 부르지 않습니다."""
    for name, path in py_files(src_dir):
        body = open(path, encoding="utf-8").read()
        for mark in TOKENIZER_MARKS:
            if mark in body:
                fail(f"A {name}: 토크나이저를 직접 부릅니다 ({mark}). common.encode_chunks 를 씁니다")


def check_b(src_dir, fail):
    """문장 분할 정규식을 common.py 밖에서 다시 정의하지 않습니다."""
    for name, path in py_files(src_dir):
        if CHUNK_REGEX_MARK in open(path, encoding="utf-8").read():
            fail(f"B {name}: 청킹 정규식을 다시 정의한다 ({CHUNK_REGEX_MARK}). common 의 청킹 함수를 씁니다")


def check_c(C, fail):
    """encode_chunks 가 넘기는 인자가 학습 때 그대로인지."""
    seen = {}

    class FakeEnc(dict):
        def to(self, d):
            seen["device"] = d
            return self

    def fake_tok(texts, **kw):
        seen["texts"] = texts
        seen["kw"] = kw
        return FakeEnc()

    C.encode_chunks(fake_tok, "가나다", 512)
    kw = seen.get("kw", {})
    want = {"truncation": True, "max_length": 512, "padding": "max_length", "return_tensors": "pt"}
    for k, v in want.items():
        if kw.get(k) != v:
            fail(f"C encode_chunks 인자 {k}: 기대 {v!r}, 관측 {kw.get(k)!r}")
    if "device" in seen:
        fail("C encode_chunks: device 를 안 줬는데 .to() 를 불렀다")
    seen.clear()
    C.encode_chunks(fake_tok, ["가", "나"], 128, "cpu")
    if seen.get("device") != "cpu":
        fail(f"C encode_chunks: device 를 줬는데 .to() 가 안 불렸다 ({seen.get('device')!r})")


def check_d(C, fail):
    """학습 청킹과 평가·서빙 청킹의 알려진 차이를 고정합니다.

    두 함수는 같지 않습니다. 합치려면 재학습이 필요하므로, 차이가 사라지면(= 학습 청킹이 바뀌면)
    여기서 실패해 재학습 없이 넘어가지 않게 합니다.
    """
    cc, mc = 800, 8
    plain = "오늘은 손주가 왔습니다. 밥을 같이 먹었습니다. 기분이 좋았습니다."
    if C.chunk_text(plain, cc, mc) != C.chunk_text_train_legacy(plain, cc, mc):
        fail("D 문장부호가 있는 정상 텍스트인데 두 청킹 결과가 다릅니다")

    nopunct = "오늘은 손주가 왔고 밥을 같이 먹었고 기분이 좋았다 " * 120   # 문장부호 없음
    legacy = C.chunk_text_train_legacy(nopunct, cc, mc)
    shared = C.chunk_text(nopunct, cc, mc)
    if not legacy or max(len(c) for c in legacy) <= cc:
        fail(f"D 학습 청킹이 상한({cc}자)을 넘기지 않습니다. 청킹이 바뀌었다면 재학습이 필요합니다")
    if shared and max(len(c) for c in shared) > cc:
        fail(f"D 평가·서빙 청킹이 상한({cc}자)을 넘겼다")
    if legacy == shared:
        fail("D 문장부호 없는 입력에서 두 청킹이 같아졌습니다. 학습 청킹이 바뀌었다면 재학습이 필요합니다")


def run(src_dir):
    sys.path.insert(0, src_dir)
    import importlib.util
    spec = importlib.util.spec_from_file_location("common_under_test", os.path.join(src_dir, "common.py"))
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)

    bad = []
    fail = bad.append
    check_a(src_dir, fail)
    check_b(src_dir, fail)
    check_c(C, fail)
    check_d(C, fail)
    return bad


# ── 이 검사 자체의 역방향 시험 ──────────────────────────────────────

CASES = [
    ("S1", "04 에 토크나이저 직접 호출을 되살린다", "04_serve_api.py",
     'enc = C.encode_chunks(m["tok"], c, m["max_len"], DEVICE)',
     'enc = m["tok"](c, truncation=True, max_length=m["max_len"], padding="max_length",\n'
     '                       return_tensors="pt").to(DEVICE)', "A"),
    ("S2", "02 에 청킹 정규식을 되살린다", "02_train_final.py",
     "def mkrows(dframe, cc, mc):",
     'def _old(t):\n    return re.split(r"(?<=[.!?])\\\\s*", str(t))\n\n\ndef mkrows(dframe, cc, mc):', "B"),
    ("S3", "encode_chunks 에서 패딩을 뺍니다", "common.py",
     '    enc = tok(texts, truncation=True, max_length=max_len,\n'
     '              padding="max_length", return_tensors="pt")',
     '    enc = tok(texts, truncation=True, max_length=max_len, return_tensors="pt")', "C"),
    ("S4", "학습 청킹을 평가 청킹과 같게 만듭니다", "common.py",
     "    ss = [p.strip() for p in re.split(r\"(?<=[.!?])\\s*\", str(text)) if p.strip()]",
     "    return chunk_text(text, chunk_chars, max_chunks)\n"
     "    ss = [p.strip() for p in re.split(r\"(?<=[.!?])\\s*\", str(text)) if p.strip()]", "D"),
]


def selftest():
    rows = []
    for cid, desc, rel, old, new, expect in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "src")
            shutil.copytree(HERE, dst, ignore=shutil.ignore_patterns("__pycache__"))
            path = os.path.join(dst, rel)
            body = open(path, encoding="utf-8").read()
            if body.count(old) != 1:
                rows.append((cid, desc, expect, "준비실패", f"{rel}: 바꿀 대상이 {body.count(old)}개"))
                continue
            open(path, "w", encoding="utf-8", newline="").write(body.replace(old, new))
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            out = subprocess.run([sys.executable, os.path.join(dst, SELF)], env=env,
                                 capture_output=True, text=True, encoding="utf-8",
                                 errors="replace")
            hit = [l for l in (out.stdout or "").splitlines() if l.strip().startswith("- " + expect)]
            rows.append((cid, desc, expect, expect if hit else "못잡음",
                         hit[0].strip() if hit else (out.stdout or "").strip().splitlines()[-1:] or ""))

    w = max(len(r[1]) for r in rows)
    print("전처리 공유 검사의 역방향 시험: 일부러 흩뜨렸을 때의 결과\n")
    print(f"{'ID':4s} {'바꾼 내용':{w}s} {'기대':8s} {'관측':8s} 보고 내용")
    for cid, desc, expect, got, first in rows:
        print(f"{cid:4s} {desc:{w}s} {expect:8s} {got:8s} {first}")
    wrong = [r for r in rows if r[2] != r[3]]
    print(f"\n{len(rows)}개 중 {len(rows) - len(wrong)}개를 검사가 잡아냈습니다. 기대와 다른 사례 {len(wrong)}개.")
    return 1 if wrong else 0


def main():
    ap = argparse.ArgumentParser(description="전처리가 common.py 한 곳에만 있는지 검사")
    ap.add_argument("--selftest", action="store_true", help="이 검사 자체의 역방향 시험")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    bad = run(HERE)
    if bad:
        print(f"전처리 공유 검사 실패 {len(bad)}건")
        for b in bad:
            print("  - " + b)
        return 1
    print("전처리 공유 검사 통과 (토크나이저 호출·청킹이 common.py 한 곳에 있음, 학습/서빙 청킹 차이 고정)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
