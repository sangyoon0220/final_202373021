"""check.py — 제출 전 점검 (표 14.2의 검사 여덟 개).

명세 네 칸 (12장)
- 입력: 저장소 폴더의 파일들. 선택으로 결과를 저장할 파일 경로 하나 (예: python check.py check_final.txt)
- 출력: 검사마다 한 줄에 PASS 또는 FAIL, 마지막 줄에 "FAIL n개". 경로를 주면 같은 내용을 그 파일에도 저장
- 하면 안 되는 일: 다른 파일을 고치거나 지우는 것, 파이썬 파일을 실행하는 것
- 실패 시 동작: 파일이 없거나 읽을 수 없으면 그 검사를 FAIL로 적고 다음 검사로 넘어간다
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP = {"raw", ".venv", "venv", "__pycache__", ".git"}
BLANKS = ["TODO", "[입력]", "[출력]", "(작성)", "___"]
SECRET = re.compile(r"""api[_-]?key\s*=\s*["'][^"']+["']""", re.IGNORECASE)
PHONE = re.compile(r"01[016789]-?\d{3,4}-?\d{4}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PRIVATE_COLS = ["이름", "성명", "학번", "연락처", "전화", "주소", "이메일"]


def files(*exts):
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in exts and not (set(p.relative_to(ROOT).parts) & SKIP):
            yield p


def read(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def c1_readme():
    t = read("README.md")
    ok = "넣으면" in t and not any(b in t for b in BLANKS)
    return ok, "문제 문장 있음, 빈칸 없음" if ok else "'넣으면' 문장이 없거나 빈칸 표시가 남아 있음"


def c2_data():
    n = len(read("data/clean.csv").strip().splitlines())
    return n >= 100, f"data/clean.csv {n}줄"


def c3_syntax():
    bad = []
    for p in files(".py"):
        try:
            ast.parse(p.read_text(encoding="utf-8-sig"))
        except SyntaxError:
            bad.append(p.name)
    return not bad, "문법 오류 없음" if not bad else f"문법 오류: {bad}"


def c4_log():
    log = (ROOT / "results/train_log.txt").stat().st_mtime
    others = {n: (ROOT / n).stat().st_mtime for n in ["train.py", "clean.py", "data/clean.csv"]}
    late = [n for n, t in others.items() if t > log]
    return not late, "train_log.txt가 가장 나중" if not late else f"train_log.txt보다 나중에 바뀐 파일: {late}"


def c5_wrong():
    ok = (ROOT / "results/wrong_examples.csv").exists()
    return ok, "results/wrong_examples.csv 있음" if ok else "results/wrong_examples.csv 없음"


def c6_secret():
    hit = [p.name for p in files(".py", ".md", ".txt", ".toml") if SECRET.search(p.read_text(encoding="utf-8-sig"))]
    return not hit, "비밀키 줄 없음" if not hit else f"비밀키로 보이는 줄: {hit}"


def c7_private():
    t = read("data/clean.csv")
    header = t.splitlines()[0]
    cols = [c for c in PRIVATE_COLS if c in header]
    body = "\n".join(t.splitlines()[1:])
    vals = bool(PHONE.search(body) or EMAIL.search(body))
    ok = not cols and not vals
    return ok, "개인정보 열·값 없음" if ok else f"개인정보 열 {cols}, 휴대폰/이메일 값 {vals}"


def c8_ailog():
    t = read("AI_LOG.md")
    ok = len(t.strip()) > 0 and not any(b in t for b in BLANKS)
    return ok, "빈칸 없음" if ok else "빈칸 표시가 남아 있음"


CHECKS = [("1 README", c1_readme), ("2 데이터", c2_data), ("3 코드 문법", c3_syntax),
          ("4 실행 증거", c4_log), ("5 틀린 사례", c5_wrong), ("6 비밀키", c6_secret),
          ("7 개인정보", c7_private), ("8 AI 기록", c8_ailog)]


def main():
    out, fails = [], 0
    for name, fn in CHECKS:
        try:
            ok, why = fn()
        except (OSError, UnicodeDecodeError, IndexError) as e:
            ok, why = False, f"읽을 수 없음 ({e.__class__.__name__})"
        fails += not ok
        out.append(f"{'PASS' if ok else 'FAIL'}  {name}: {why}")
    out.append(f"FAIL {fails}개")
    text = "\n".join(out)
    print(text)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
