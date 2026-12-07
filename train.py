
from pathlib import Path
import io
from contextlib import redirect_stdout

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ==========================================
# 1. 파일 경로 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "clean.csv"
RESULT_DIR = BASE_DIR / "results"

MODEL_PATH = RESULT_DIR / "model.joblib"
WRONG_PATH = RESULT_DIR / "wrong_examples.csv"
LOG_PATH = RESULT_DIR / "train_log.txt"

RANDOM_STATE = 42


# ==========================================
# 2. 데이터 불러오기
# ==========================================

def train_model():

    print("=" * 60)
    print("따릉이 대여 수준 예측 모델 학습")
    print("=" * 60)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "data/clean.csv 파일이 없습니다. clean.py를 먼저 실행하세요."
        )

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    print("\n[데이터 확인]")
    print(f"전체 데이터: {df.shape}")

    # 입력 변수와 정답 변수
    feature_columns = [
        "요일",
        "대여소유형",
        "거치대수",
        "기온",
        "강수량",
        "풍속"
    ]

    target_column = "대여수준"

    X = df[feature_columns]
    y = df[target_column]

    print(f"입력 변수: {feature_columns}")
    print(f"정답 변수: {target_column}")

    print("\n[정답 데이터 분포]")
    print(y.value_counts())


    # ==========================================
    # 3. 훈련 데이터와 테스트 데이터 분리
    # ==========================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n[데이터 분리]")
    print(f"훈련 데이터: {len(X_train)}개")
    print(f"테스트 데이터: {len(X_test)}개")
    print(f"random_state: {RANDOM_STATE}")


    # ==========================================
    # 4. 전처리 파이프라인
    # ==========================================

    categorical_columns = [
        "요일",
        "대여소유형"
    ]

    numeric_columns = [
        "거치대수",
        "기온",
        "강수량",
        "풍속"
    ]

    def create_preprocessor():

        categorical_pipeline = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore")
        )

        numeric_pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler()
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("category", categorical_pipeline, categorical_columns),
                ("number", numeric_pipeline, numeric_columns)
            ]
        )

        return preprocessor


    # ==========================================
    # 5. 기준선과 모델 2개 설정
    # ==========================================

    models = {

        "기준선(Dummy)": make_pipeline(
            create_preprocessor(),
            DummyClassifier(strategy="most_frequent")
        ),

        "로지스틱 회귀": make_pipeline(
            create_preprocessor(),
            LogisticRegression(max_iter=1000)
        ),

        "랜덤 포레스트": make_pipeline(
            create_preprocessor(),
            RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                min_samples_leaf=2
            )
        )
    }


    # ==========================================
    # 6. 모델 학습 및 정확도 비교
    # ==========================================

    results = {}
    predictions = {}

    for name, model in models.items():

        print(f"\n[{name} 학습]")

        # 훈련 데이터로만 전처리 기준을 학습
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_accuracy = accuracy_score(
            y_train, train_pred
        )

        test_accuracy = accuracy_score(
            y_test, test_pred
        )

        results[name] = {
            "훈련 정확도": train_accuracy,
            "테스트 정확도": test_accuracy,
            "정확도 차이": train_accuracy - test_accuracy
        }

        predictions[name] = test_pred

        print(f"훈련 정확도: {train_accuracy:.4f}")
        print(f"테스트 정확도: {test_accuracy:.4f}")


    # ==========================================
    # 7. 모델 정확도 비교표
    # ==========================================

    result_df = pd.DataFrame(results).T

    print("\n" + "=" * 60)
    print("[모델별 정확도 비교]")
    print("=" * 60)

    print(
        result_df.to_string(
            formatters={
                "훈련 정확도": "{:.4f}".format,
                "테스트 정확도": "{:.4f}".format,
                "정확도 차이": "{:.4f}".format
            }
        )
    )


    # ==========================================
    # 8. 최종 모델 선택
    # ==========================================

    # 기준선은 제외하고 실제 예측 모델 중 테스트 정확도가 높은 모델 선택
    candidate_models = [
        "로지스틱 회귀",
        "랜덤 포레스트"
    ]

    best_name = max(
        candidate_models,
        key=lambda name: results[name]["테스트 정확도"]
    )

    best_model = models[best_name]
    best_pred = predictions[best_name]

    print("\n" + "=" * 60)
    print("[최종 모델 선택]")
    print("=" * 60)

    print(f"선택된 모델: {best_name}")
    print(
        f"훈련 정확도: {results[best_name]['훈련 정확도']:.4f}"
    )
    print(
        f"테스트 정확도: {results[best_name]['테스트 정확도']:.4f}"
    )


    # ==========================================
    # 9. 혼동행렬 출력
    # ==========================================

    labels = ["적음", "많음"]

    cm = confusion_matrix(
        y_test,
        best_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=["실제 적음", "실제 많음"],
        columns=["예측 적음", "예측 많음"]
    )

    print("\n" + "=" * 60)
    print("[최종 모델 혼동행렬]")
    print("=" * 60)

    print(cm_df)

    print("\n[분류 성능 보고서]")

    print(
        classification_report(
            y_test,
            best_pred,
            labels=labels,
            zero_division=0
        )
    )


    # ==========================================
    # 10. 틀린 사례 저장
    # ==========================================

    wrong_mask = (y_test != best_pred)

    wrong_examples = X_test.loc[wrong_mask].copy()

    wrong_examples["실제 대여수준"] = y_test.loc[wrong_mask]

    wrong_examples["예측 대여수준"] = pd.Series(
        best_pred,
        index=y_test.index
    ).loc[wrong_mask]

    wrong_examples.to_csv(
        WRONG_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[오분류 사례]")
    print(f"틀린 사례 수: {len(wrong_examples)}")

    if len(wrong_examples) > 0:
        print("\n틀린 사례 상위 3개:")
        print(wrong_examples.head(3).to_string(index=False))


    # ==========================================
    # 11. 최종 모델 저장
    # ==========================================

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    print("\n[모델 저장]")
    print(f"선택된 모델: {best_name}")
    print(f"저장 위치: {MODEL_PATH}")


# ==========================================
# 12. 실행 결과를 train_log.txt에 저장
# ==========================================

if __name__ == "__main__":

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    log_buffer = io.StringIO()

    with redirect_stdout(log_buffer):
        train_model()

    log_text = log_buffer.getvalue()

    LOG_PATH.write_text(
        log_text,
        encoding="utf-8-sig"
    )

    print(log_text)

    print(f"\n실행 기록 저장 완료: {LOG_PATH}")