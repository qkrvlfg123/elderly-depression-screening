# -*- coding: utf-8 -*-
"""종합보고서.md -> 종합보고서.html -> 종합보고서.pdf

PDF 는 Chrome 의 print-to-pdf 로 만듭니다(기존 PDF 와 같은 방식: Producer = Skia/PDF).
실행:  python docs/make_report_pdf.py
PDF 에는 생성 시각이 들어가므로 바이트 단위로 같지는 않고, 쪽 구성이 같게 나옵니다.
의존성 없음(표준 라이브러리 + Chrome).
"""
import os
import html as _html
import re
import subprocess
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
MD = DOCS / "종합보고서.md"
HTML = DOCS / "종합보고서.html"
PDF = DOCS / "종합보고서.pdf"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
]

CSS = """
@page { size: A4; margin: 17mm 15mm 16mm; }
* { box-sizing: border-box; }
body { font-family: 'Malgun Gothic','맑은 고딕',sans-serif; font-size: 10pt; line-height: 1.68;
       color: #1d242b; margin: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
h1 { font-size: 16.5pt; font-weight: 800; letter-spacing: -.3px; margin: 0 0 14px;
     padding-bottom: 6px; border-bottom: 2px solid #1d242b; page-break-before: always; page-break-after: avoid; }
h1.title { page-break-before: avoid; font-size: 20pt; border-bottom: none; margin-bottom: 6px; }
h2 { font-size: 12.5pt; font-weight: 800; margin: 18px 0 7px; padding-left: 8px;
     border-left: 4px solid #2f6690; page-break-after: avoid; }
h3 { font-size: 11pt; font-weight: 800; margin: 14px 0 6px; color: #2f4858; page-break-after: avoid; }
p { margin: 0 0 8px; text-align: justify; }
.lead { color: #55626e; font-size: 10.5pt; margin-bottom: 2px; }
blockquote { margin: 10px 0; padding: 8px 12px; border-left: 3px solid #b9c6d2;
             background: #f6f8fa; color: #3d4954; }
blockquote p:last-child { margin-bottom: 0; }
table { width: 100%; border-collapse: collapse; margin: 8px 0 12px; font-size: 8.8pt; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #c3cedb; padding: 4px 6px; vertical-align: top; text-align: left; }
th { background: #eef3f8; font-weight: 700; }
tr:nth-child(even) td { background: #fafbfd; }
figure { margin: 8px 0 10px; page-break-inside: avoid; }
figure .cap { font-size: 9.2pt; font-weight: 700; color: #2f4858; margin-bottom: 5px; }
/* 세로로 긴 그림은 높이를 묶습니다. 안 묶으면 그림 한 장이 쪽 높이를 거의 다 먹어
   통째로 다음 쪽으로 밀리고, 앞 쪽이 비어 버립니다(그림 11·22·26·35·36·40). */
img { display: block; max-width: 100%; max-height: 150mm; width: auto; height: auto;
      margin: 0 auto; border: 1px solid #dde4ec; }
code { font-family: Consolas,'Courier New',monospace; font-size: 9pt;
       background: #f1f4f7; padding: 1px 4px; border-radius: 3px; }
pre.ascii { font-family: Consolas,'D2Coding','Malgun Gothic',monospace; font-size: 9pt; line-height: 1.5;
            background: #f6f8fa; border: 1px solid #e1e7ee; border-radius: 4px; padding: 9px 12px;
            margin: 8px 0 12px; white-space: pre; overflow-x: hidden; page-break-inside: avoid; }
hr { border: 0; border-top: 1px solid #dde4ec; margin: 14px 0; }
"""

INLINE_CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*(.+?)\*\*")
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
IMAGE_LINE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
BOX = re.compile(r"[┌┐└┘├┤┬┴┼]")


def inline(text):
    """인라인 마크다운 -> HTML. 코드 조각을 먼저 빼 두어 그 안은 건드리지 않습니다."""
    slots = []

    def stash(m):
        slots.append("<code>%s</code>" % _html.escape(m.group(1)))
        return "\x00%d\x00" % (len(slots) - 1)

    text = INLINE_CODE.sub(stash, text)
    text = _html.escape(text)
    text = BOLD.sub(r"<strong>\1</strong>", text)
    text = LINK.sub(r'<a href="\2">\1</a>', text)
    text = text.replace("\\~", "~").replace("\\*", "*").replace("\\_", "_")
    for i, frag in enumerate(slots):
        text = text.replace("\x00%d\x00" % i, frag)
    return text


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_sep(line):
    return bool(re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", line.strip())) and "-" in line



def _img_size(src, dpi=200.0, max_mm=168.0):
    """그림을 그릴 때 쓴 크기(화소/dpi)대로 인쇄합니다.

    모든 그림을 폭 100% 로 깔면 좁게 그린 그림은 확대돼 선이 뭉개지고,
    넓게 그린 그림은 축소돼 글자가 6pt 까지 작아집니다. 원래 크기를 지키면
    그림마다 글자 크기가 들쭉날쭉하지 않습니다.
    """
    try:
        from PIL import Image
        base = os.path.dirname(os.path.abspath(__file__))
        with Image.open(os.path.join(base, src)) as im:
            mm = im.width / dpi * 25.4
    except Exception:
        return ""
    return ' style="width:%.1fmm"' % min(mm, max_mm)


FENCE = chr(96) * 3


def convert(md):
    lines = md.split("\n")
    out, i, first_h1 = [], 0, True
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if not line:
            i += 1
            continue

        # 코드 블록. 이 처리가 없으면 블록 안의 "#" 주석이 제목으로 잡혀
        # 쪽이 끊기고, 대괄호가 링크로 바뀝니다.
        if line.startswith(FENCE):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith(FENCE):
                buf.append(lines[i])
                i += 1
            i += 1
            while buf and not buf[-1].strip():
                buf.pop()
            out.append('<pre class="ascii">%s</pre>'
                       % _html.escape(chr(10).join(buf)))
            continue

        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = inline(line[level:].strip())
            if level == 1 and first_h1:
                out.append('<h1 class="title">%s</h1>' % text)
                first_h1 = False
            else:
                out.append("<h%d>%s</h%d>" % (min(level, 4), text, min(level, 4)))
            i += 1
            continue

        # 선으로 그린 도식: 들여쓰기와 줄바꿈을 그대로 둬야 모양이 유지된다
        if BOX.search(raw):
            buf = []
            while i < len(lines) and lines[i].strip():
                buf.append(lines[i])
                i += 1
            if len(buf) > 1:
                joined = chr(10).join(buf)
                out.append('<pre class="ascii">%s</pre>' % _html.escape(joined))
                continue
            line, raw, i = buf[0].strip(), buf[0], i - 1

        if line == "---":
            out.append("<hr>")
            i += 1
            continue

        # 표
        if line.startswith("|") and i + 1 < len(lines) and is_sep(lines[i + 1]):
            head = split_row(line)
            i += 2
            body = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                body.append(split_row(lines[i]))
                i += 1
            out.append("<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (
                "".join("<th>%s</th>" % inline(c) for c in head),
                "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % inline(c) for c in r) for r in body),
            ))
            continue

        # 그림: 캡션 문단(**[그림 n]** …) 과 이미지를 한 덩어리로 묶어 쪽이 갈리지 않게 합니다
        cap = None
        if line.startswith("**[") and i + 1 < len(lines):
            nxt = i + 1
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            if nxt < len(lines) and IMAGE_LINE.match(lines[nxt].strip()):
                cap, i = line, nxt
                line = lines[i].strip()

        m = IMAGE_LINE.match(line)
        if m:
            alt, src = m.group(1), m.group(2)
            parts = ['<figure>']
            if cap:
                parts.append('<div class="cap">%s</div>' % inline(cap))
            parts.append('<img src="%s" alt="%s"%s>'
                         % (src, _html.escape(alt), _img_size(src)))
            parts.append("</figure>")
            out.append("".join(parts))
            i += 1
            continue

        if line.startswith("> "):
            buf = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                buf.append(lines[i].strip()[2:])
                i += 1
            out.append("<blockquote><p>%s</p></blockquote>" % inline(" ".join(buf)))
            continue

        out.append("<p>%s</p>" % inline(line))
        i += 1
    return "\n".join(out)


def find_chrome():
    for c in CHROME_CANDIDATES:
        if Path(c).exists():
            return c
    sys.exit("Chrome 을 찾지 못했습니다. CHROME_CANDIDATES 에 경로를 추가할 것.")


def main():
    md = MD.read_text(encoding="utf-8")
    title = md.split("\n", 1)[0].lstrip("# ").strip()
    HTML.write_text(
        "<!DOCTYPE html>\n<html lang=\"ko\"><head><meta charset=\"utf-8\">\n"
        "<title>%s</title>\n<style>%s</style></head><body>\n%s\n</body></html>\n"
        % (_html.escape(title), CSS, convert(md)),
        encoding="utf-8",
    )
    subprocess.run([
        find_chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        "--print-to-pdf=%s" % PDF, HTML.as_uri(),
    ], check=True)
    print("PDF:", PDF, PDF.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
