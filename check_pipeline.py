"""저장된 sklearn Pipeline(outputs/sales_amount_pipeline.joblib)을 불러와 내용과 예측 결과를 확인하는 스크립트."""

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "outputs" / "sales_amount_pipeline.joblib"


def main() -> None:
    pipeline = joblib.load(MODEL_PATH)

    print("=== Pipeline 구조 ===")
    print(pipeline)

    sample = pd.DataFrame(
        [
            {
                "customer_age": 30,
                "region": "서울",
                "category": "전자",
                "payment_method": "카드",
                "customer_gender": "M",
            }
        ]
    )
    pred = pipeline.predict(sample)

    print("\n=== 샘플 입력 ===")
    print(sample)
    print(f"\n예측된 매출액(amount): {pred[0]:,.0f}원")


if __name__ == "__main__":
    main()
