
from pathlib import Path
import ast
import re
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent

checks = []

def add_check(name, condition):
    status = "PASS" if condition else "FAIL"
    checks.append((name, status))

# 1. README 문제 정의 문장 확인
readme_path = ROOT / "README.md"
if readme_path.exists():
    readme = readme_path.read_text(encoding="utf-8")
    problem_ok = "넣으면" in readme and "[" not in readme and "]" not in readme
else:
    problem_ok = False
add_check("README 문제 정의 문장", problem_ok)

# 2. 정제 데이터 존재 및 행 수 확인
clean_path = ROOT / "data" / "clean.csv"
try:
    clean_df = pd.read_csv(clean_path)
    data_ok = len(clean_df) >= 100
except Exception:
    data_ok = False
add_check("정제 데이터 100행 이상", data_ok)

# 3. 모든 파이썬 파일 문법 검사
py_files = list(ROOT.glob("*.py"))
syntax_ok = bool(py_files)

for path in py_files:
    try:
        ast.parse(path.read_text(encoding="utf-8"))
    except Exception:
        syntax_ok = False

add_check("Python 문법 검사", syntax_ok)

# 4. 학습 로그가 관련 파일보다 최신인지 확인
log_path = ROOT / "results" / "train_log.txt"
train_path = ROOT / "train.py"
clean_script = ROOT / "clean.py"

try:
    log_time = log_path.stat().st_mtime
    time_ok = all(
        log_time > path.stat().st_mtime
        for path in [train_path, clean_script, clean_path]
    )
except Exception:
    time_ok = False

add_check("학습 로그 최신성", time_ok)

# 5. 오분류 사례 파일 확인
wrong_path = ROOT / "results" / "wrong_examples.csv"
add_check("오분류 사례 파일 존재", wrong_path.exists())

# 6. 코드와 문서의 인증키 등 민감정보 검사
scan_files = list(ROOT.glob("*.py")) + [
    ROOT / "README.md",
    ROOT / "AI_LOG.md"
]

secret_pattern = re.compile(
    r'(?i)(api[_-]?key|secret[_-]?key|password)\s*=\s*["\'][^"\']+["\']'
)

secret_ok = True
for path in scan_files:
    if path.exists():
        content = path.read_text(encoding="utf-8")
        if secret_pattern.search(content):
            secret_ok = False

add_check("민감정보 노출 검사", secret_ok)

# 7. 정제 데이터의 개인정보 관련 열 및 값 검사
try:
    df = pd.read_csv(clean_path)
    forbidden_words = ["이름", "학번", "연락처", "전화번호", "주소", "학생ID"]
    column_ok = not any(
        word in str(col)
        for col in df.columns
        for word in forbidden_words
    )

    text = df.astype(str).to_string()
    contact_pattern = re.compile(
        r'01[016789]-?\d{3,4}-?\d{4}|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}'
    )
    value_ok = not contact_pattern.search(text)
    privacy_ok = column_ok and value_ok
except Exception:
    privacy_ok = False

add_check("정제 데이터 개인정보 검사", privacy_ok)

# 8. AI 활용 기록의 빈칸 검사
ai_path = ROOT / "AI_LOG.md"
if ai_path.exists():
    ai_log = ai_path.read_text(encoding="utf-8")
    ai_ok = (
        len(ai_log.strip()) > 0
        and "여기에 입력" not in ai_log
        and "작성 예정" not in ai_log
        and "[내용 입력]" not in ai_log
    )
else:
    ai_ok = False

add_check("AI 활용 기록 확인", ai_ok)

# 검사 결과 출력
lines = []
for name, status in checks:
    line = f"[{status}] {name}"
    print(line)
    lines.append(line)

fail_count = sum(status == "FAIL" for _, status in checks)
last_line = f"FAIL {fail_count}개"

print(last_line)
lines.append(last_line)

# 명령어로 결과 저장 경로를 전달한 경우 저장
if len(sys.argv) > 1:
    output_path = Path(sys.argv[1])
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"검사 결과 저장: {output_path}")
