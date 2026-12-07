
from pathlib import Path
import pandas as pd
import numpy as np


# ==========================================
# 1. 파일 경로 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RAW_PATH = BASE_DIR / "raw" / "따릉이_B.csv"
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_PATH = OUTPUT_DIR / "clean.csv"


# ==========================================
# 2. 원본 데이터 불러오기
# ==========================================

def clean_data():

    print("=" * 50)
    print("따릉이 데이터 정제 시작")
    print("=" * 50)

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"원본 데이터 파일을 찾을 수 없습니다: {RAW_PATH}"
        )

    df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")

    print(f"\n[원본 데이터]")
    print(f"전체 행 수: {len(df)}")
    print(f"전체 열 수: {len(df.columns)}")


    # ==========================================
    # 3. 필요한 열 확인
    # ==========================================

    required_columns = [
        "날짜", "요일", "대여소번호", "대여소유형",
        "거치대수", "기온", "강수량", "풍속",
        "담당자연락처", "대여건수", "대여수준"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"원본 데이터에 필요한 열이 없습니다: {missing_columns}"
        )

    # 필요한 열만 선택
    df = df[required_columns].copy()


    # ==========================================
    # 4. 완전히 중복된 행 제거
    # ==========================================

    before = len(df)

    df = df.drop_duplicates().copy()

    removed_duplicates = before - len(df)

    print("\n[중복 데이터 처리]")
    print(f"중복 제거 행 수: {removed_duplicates}")


    # ==========================================
    # 5. 요일 데이터 통일
    # ==========================================

    weekday_map = {
        "월요일": "월",
        "화요일": "화",
        "수요일": "수",
        "목요일": "목",
        "금요일": "금",
        "토요일": "토",
        "일요일": "일",
        "Mon": "월",
        "Tue": "화",
        "Wed": "수",
        "Thu": "목",
        "Fri": "금",
        "Sat": "토",
        "Sun": "일"
    }

    df["요일"] = (
        df["요일"]
        .astype(str)
        .str.strip()
        .replace(weekday_map)
    )

    # 날짜를 기준으로 요일 확인 및 수정
    df["날짜"] = pd.to_datetime(
        df["날짜"],
        errors="coerce"
    )

    day_names = {
        0: "월",
        1: "화",
        2: "수",
        3: "목",
        4: "금",
        5: "토",
        6: "일"
    }

    date_weekday = df["날짜"].dt.dayofweek.map(day_names)

    weekday_errors = (
        df["요일"] != date_weekday
    ).sum()

    df["요일"] = date_weekday

    print("\n[요일 데이터 처리]")
    print("요일 표기를 월~일로 통일했습니다.")
    print(f"날짜와 요일이 일치하지 않았던 행: {weekday_errors}")


    # ==========================================
    # 6. 기온 데이터 정제
    # ==========================================

    before_temp = df["기온"].astype(str).str.contains(
        "도", regex=False
    ).sum()

    # 숫자 뒤에 붙은 '도' 제거
    df["기온"] = (
        df["기온"]
        .astype(str)
        .str.replace("도", "", regex=False)
        .str.strip()
    )

    df["기온"] = pd.to_numeric(
        df["기온"],
        errors="coerce"
    )

    # 비정상적인 -99 값을 결측치로 변경
    invalid_temp = (df["기온"] == -99).sum()

    df.loc[df["기온"] == -99, "기온"] = np.nan

    # 결측치는 중앙값으로 대체
    temp_median = df["기온"].median()

    df["기온"] = df["기온"].fillna(temp_median)

    print("\n[기온 데이터 처리]")
    print(f"'도'가 포함된 행: {before_temp}")
    print(f"-99 비정상 값: {invalid_temp}")
    print(f"기온 결측치 대체 기준: {temp_median}")


    # ==========================================
    # 7. 거치대수 데이터 정제
    # ==========================================

    df["거치대수"] = pd.to_numeric(
        df["거치대수"],
        errors="coerce"
    )

    invalid_rack = (df["거치대수"] < 0).sum()

    # 음수는 실제 거치대수로 사용할 수 없으므로 결측 처리
    df.loc[df["거치대수"] < 0, "거치대수"] = np.nan

    rack_median = df["거치대수"].median()

    df["거치대수"] = df["거치대수"].fillna(rack_median)

    print("\n[거치대수 데이터 처리]")
    print(f"음수로 확인된 행: {invalid_rack}")
    print(f"대체 기준 중앙값: {rack_median}")


    # ==========================================
    # 8. 강수량 데이터 정제
    # ==========================================

    df["강수량"] = pd.to_numeric(
        df["강수량"],
        errors="coerce"
    )

    rain_missing = df["강수량"].isna().sum()

    rain_median = df["강수량"].median()

    df["강수량"] = df["강수량"].fillna(rain_median)

    print("\n[강수량 데이터 처리]")
    print(f"결측치 수: {rain_missing}")
    print(f"대체 기준 중앙값: {rain_median}")


    # ==========================================
    # 9. 풍속 데이터 정제
    # ==========================================

    df["풍속"] = pd.to_numeric(
        df["풍속"],
        errors="coerce"
    )

    wind_median = df["풍속"].median()

    df["풍속"] = df["풍속"].fillna(wind_median)


    # ==========================================
    # 10. 대여소 유형 및 정답 확인
    # ==========================================

    df["대여소유형"] = (
        df["대여소유형"]
        .astype(str)
        .str.strip()
    )

    df["대여수준"] = (
        df["대여수준"]
        .astype(str)
        .str.strip()
    )

    valid_levels = ["많음", "적음"]

    invalid_target = ~df["대여수준"].isin(valid_levels)

    if invalid_target.any():
        raise ValueError(
            "대여수준에 많음 또는 적음이 아닌 값이 있습니다."
        )

    if df["대여소유형"].isin(["", "nan"]).any():
        raise ValueError("대여소유형에 비어 있는 값이 있습니다.")


    # ==========================================
    # 11. 예측에 필요한 열만 남기기
    # ==========================================

    # 대여소번호, 날짜, 담당자연락처는 제외
    # 대여건수는 정답(대여수준)과 직접 연결될 수 있어 제외

    final_columns = [
        "요일",
        "대여소유형",
        "거치대수",
        "기온",
        "강수량",
        "풍속",
        "대여수준"
    ]

    clean_df = df[final_columns].copy()


    # ==========================================
    # 12. 최종 데이터 검사
    # ==========================================

    if clean_df.isnull().sum().sum() > 0:
        raise ValueError("정제 후에도 결측치가 남아 있습니다.")

    if len(clean_df) < 100:
        raise ValueError("정제된 데이터가 100행 미만입니다.")

    numeric_columns = [
        "거치대수", "기온", "강수량", "풍속"
    ]

    for col in numeric_columns:
        if not np.isfinite(clean_df[col]).all():
            raise ValueError(f"{col} 열에 비정상적인 숫자가 있습니다.")

    if (clean_df["거치대수"] < 0).any():
        raise ValueError("거치대수에 음수가 남아 있습니다.")


    # ==========================================
    # 13. 정제 데이터 저장
    # ==========================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    clean_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 50)
    print("데이터 정제 완료")
    print("=" * 50)

    print(f"최종 행 수: {len(clean_df)}")
    print(f"최종 열 수: {len(clean_df.columns)}")

    print("\n최종 열 목록:")
    print(clean_df.columns.tolist())

    print("\n대여수준 분포:")
    print(clean_df["대여수준"].value_counts())

    print("\n결측치 확인:")
    print(clean_df.isnull().sum())

    print(f"\n저장 위치: {OUTPUT_PATH}")


# ==========================================
# 14. 실행
# ==========================================

if __name__ == "__main__":
    clean_data()