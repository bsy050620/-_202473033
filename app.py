
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==========================================
# 1. 파일 경로 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "results" / "model.joblib"
DATA_PATH = BASE_DIR / "data" / "clean.csv"


# ==========================================
# 2. Streamlit 화면 설정
# ==========================================

st.set_page_config(
    page_title="따릉이 대여 수준 예측",
    page_icon="🚲",
    layout="centered"
)

st.title("🚲 따릉이 대여 수준 예측 앱")

st.write(
    "대여소의 하루 조건을 입력하면 "
    "대여 수준이 많음인지 적음인지 예측합니다."
)

st.divider()


# ==========================================
# 3. 모델과 데이터 불러오기
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "모델 파일이 없습니다. train.py를 먼저 실행하세요."
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "정제 데이터가 없습니다. clean.py를 먼저 실행하세요."
        )

    model = joblib.load(MODEL_PATH)

    data = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig"
    )

    return model, data


try:
    model, data = load_model()

except Exception as e:
    st.error(f"파일을 불러오는 중 오류가 발생했습니다: {e}")
    st.stop()


# ==========================================
# 4. 학습 데이터의 입력 범위 확인
# ==========================================

numeric_columns = [
    "거치대수",
    "기온",
    "강수량",
    "풍속"
]

ranges = {}

for col in numeric_columns:
    ranges[col] = (
        float(data[col].min()),
        float(data[col].max())
    )

weekday_options = [
    "월", "화", "수", "목", "금", "토", "일"
]

station_options = sorted(
    data["대여소유형"].dropna().unique().tolist()
)


# ==========================================
# 5. 입력 화면
# ==========================================

st.subheader("1. 대여소 정보 입력")

st.caption(
    "아래 항목을 선택하거나 숫자로 입력해 주세요."
)

col1, col2 = st.columns(2)

with col1:

    weekday = st.selectbox(
        "요일",
        weekday_options
    )

    rack_count = st.number_input(
        "거치대수",
        min_value=0,
        max_value=1000,
        value=17,
        step=1
    )

    temperature = st.number_input(
        "기온 (℃)",
        min_value=-100.0,
        max_value=100.0,
        value=20.0,
        step=0.1
    )

with col2:

    station_type = st.selectbox(
        "대여소 유형",
        station_options
    )

    rainfall = st.number_input(
        "강수량 (mm)",
        min_value=0.0,
        max_value=1000.0,
        value=0.0,
        step=0.1
    )

    wind_speed = st.number_input(
        "풍속 (m/s)",
        min_value=0.0,
        max_value=100.0,
        value=2.0,
        step=0.1
    )


# ==========================================
# 6. 예측 버튼
# ==========================================

st.divider()

st.subheader("2. 대여 수준 예측")

if st.button(
    "대여 수준 예측하기",
    type="primary",
    use_container_width=True
):

    # 입력값을 DataFrame으로 구성
    input_data = pd.DataFrame(
        [{
            "요일": weekday,
            "대여소유형": station_type,
            "거치대수": rack_count,
            "기온": temperature,
            "강수량": rainfall,
            "풍속": wind_speed
        }]
    )


    # ======================================
    # 7. 입력값 검사
    # ======================================

    impossible = []

    if rack_count < 0:
        impossible.append("거치대수는 음수일 수 없습니다.")

    if temperature < -30 or temperature > 50:
        impossible.append(
            "기온이 일반적인 입력 범위(-30~50℃)를 벗어났습니다."
        )

    if rainfall < 0:
        impossible.append("강수량은 음수일 수 없습니다.")

    if wind_speed < 0:
        impossible.append("풍속은 음수일 수 없습니다.")

    if impossible:

        for message in impossible:
            st.error(message)

        st.stop()


    # ======================================
    # 8. 학습 데이터 범위와 비교
    # ======================================

    warnings = []

    for col in numeric_columns:

        minimum, maximum = ranges[col]

        value = float(input_data.iloc[0][col])

        if value < minimum or value > maximum:

            warnings.append(
                f"{col} 값({value})이 학습 데이터 범위 "
                f"({minimum:.1f}~{maximum:.1f})를 벗어났습니다."
            )

    if weekday not in data["요일"].unique():
        warnings.append("학습 데이터에 없는 요일입니다.")

    if station_type not in data["대여소유형"].unique():
        warnings.append("학습 데이터에 없는 대여소 유형입니다.")

    if warnings:

        st.warning(
            "입력값 중 학습 데이터 범위를 벗어난 항목이 있습니다."
        )

        for warning in warnings:
            st.write(f"- {warning}")

        st.caption(
            "범위 밖 입력에 대한 예측 결과는 신뢰도가 낮을 수 있습니다."
        )


    # ======================================
    # 9. 모델 예측
    # ======================================

    try:

        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("3. 예측 결과")

        if prediction == "많음":

            st.success("🚲 예상 대여 수준: 많음")

        else:

            st.info("🚲 예상 대여 수준: 적음")

        st.write(
            f"입력한 조건을 바탕으로 예측한 대여 수준은 "
            f"**{prediction}**입니다."
        )

        # 입력 조건 표시
        st.subheader("입력한 조건")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(f"예측 중 오류가 발생했습니다: {e}")


# ==========================================
# 10. 한계 안내
# ==========================================

st.divider()

st.subheader("4. 이용 시 주의사항")

st.warning(
    """
    **예측 결과의 한계**

    1. 본 앱은 실제 서울시 따릉이 운영 기록이 아닌 가상 데이터를 학습했습니다.
    2. 학습에 사용된 데이터의 범위와 조건이 제한적이므로 새로운 환경에서는 예측이 부정확할 수 있습니다.
    3. 실제 대여량은 주변 시설, 시간대, 행사, 교통 상황 등 다양한 요인의 영향을 받지만 해당 요인은 모델에 포함되지 않았습니다.

    따라서 예측 결과는 참고용으로만 활용해야 하며 실제 대여량을 보장하지 않습니다.
    """
)
