"""
용지 구분 프로그램 사용 예제
Example usage of Document Classification System
"""

from src.preprocessor import ImagePreprocessor
from src.classifier import DocumentClassifier
import numpy as np


def example_1_preprocess_image():
    """예제 1: 이미지 전처리"""
    print("=" * 60)
    print("예제 1: 이미지 전처리")
    print("=" * 60)

    preprocessor = ImagePreprocessor(target_size=(224, 224))

    # 단일 이미지 전처리
    image_path = "path/to/your/image.jpg"

    try:
        # 기본 전처리
        processed_image = preprocessor.preprocess(image_path)
        print(f"전처리된 이미지 크기: {processed_image.shape}")

        # 노이즈 제거 + 대비 향상
        enhanced_image = preprocessor.preprocess(
            image_path,
            denoise=True,
            enhance=True
        )
        print(f"향상된 이미지 크기: {enhanced_image.shape}")

    except Exception as e:
        print(f"오류: {e}")
        print("이미지 경로를 수정해주세요.")


def example_2_train_model():
    """예제 2: 모델 훈련"""
    print("\n" + "=" * 60)
    print("예제 2: 모델 훈련")
    print("=" * 60)

    # 샘플 데이터 생성 (실제로는 실제 이미지 데이터 사용)
    X_train = np.random.rand(100, 224, 224, 3)  # 100개의 샘플 이미지
    y_train = np.random.randint(0, 6, 100)      # 6개 클래스

    X_val = np.random.rand(20, 224, 224, 3)     # 20개의 검증 이미지
    y_val = np.random.randint(0, 6, 20)

    # 모델 생성 및 훈련
    classifier = DocumentClassifier()
    classifier.build_model(use_pretrained=True)
    classifier.compile_model()

    print("\n모델 구조:")
    classifier.get_model_summary()

    # 주의: 실제 훈련은 시간이 오래 걸립니다
    # classifier.train(X_train, y_train, X_val, y_val, epochs=2)
    # classifier.save_model("models/example_model.keras")

    print("\n실제 훈련을 원하시면 위 주석을 해제하세요.")


def example_3_classify_document():
    """예제 3: 문서 분류"""
    print("\n" + "=" * 60)
    print("예제 3: 문서 분류")
    print("=" * 60)

    try:
        # 모델 로드
        classifier = DocumentClassifier()
        classifier.load_model("models/document_classifier.keras")

        # 이미지 전처리
        preprocessor = ImagePreprocessor()
        image_path = "path/to/your/document.jpg"
        processed_image = preprocessor.preprocess(image_path)

        # 예측
        results = classifier.predict_with_labels(processed_image)

        for doc_type, probability in results:
            print(f"문서 타입: {doc_type}, 확률: {probability:.2%}")

    except FileNotFoundError as e:
        print(f"오류: {e}")
        print("먼저 모델을 훈련시켜주세요: python main.py train")
    except Exception as e:
        print(f"오류: {e}")


def example_4_batch_classification():
    """예제 4: 여러 문서 일괄 분류"""
    print("\n" + "=" * 60)
    print("예제 4: 여러 문서 일괄 분류")
    print("=" * 60)

    try:
        # 모델 로드
        classifier = DocumentClassifier()
        classifier.load_model("models/document_classifier.keras")

        # 여러 이미지 전처리
        preprocessor = ImagePreprocessor()
        image_paths = [
            "path/to/document1.jpg",
            "path/to/document2.jpg",
            "path/to/document3.jpg",
        ]

        processed_images = preprocessor.preprocess_batch(image_paths)

        # 일괄 예측
        results = classifier.predict_with_labels(processed_images)

        for i, (doc_type, probability) in enumerate(results):
            print(f"문서 {i+1}: {doc_type} ({probability:.2%})")

    except FileNotFoundError as e:
        print(f"오류: {e}")
        print("먼저 모델을 훈련시켜주세요: python main.py train")
    except Exception as e:
        print(f"오류: {e}")


def main():
    """메인 함수"""
    print("\n용지 구분 프로그램 사용 예제\n")

    # 예제 실행
    example_1_preprocess_image()
    example_2_train_model()
    example_3_classify_document()
    example_4_batch_classification()

    print("\n" + "=" * 60)
    print("모든 예제 완료!")
    print("=" * 60)
    print("\n실제 사용을 위해서는 main.py를 사용하세요:")
    print("  python main.py --help")


if __name__ == "__main__":
    main()
