"""
용지 구분 프로그램 - 메인 실행 파일
Document Classification System - Main Entry Point
"""

import os
import sys
import argparse
from pathlib import Path

from src.preprocessor import ImagePreprocessor
from src.classifier import DocumentClassifier
from src.utils import (
    get_image_files,
    organize_files_by_type,
    print_classification_report,
    create_sample_data_structure,
    plot_training_history
)
import numpy as np


def classify_documents(input_path, model_path, output_dir=None, denoise=False, enhance=False):
    """
    문서 분류 실행

    Args:
        input_path: 입력 이미지 파일 또는 디렉토리 경로
        model_path: 학습된 모델 경로
        output_dir: 분류된 파일을 저장할 디렉토리
        denoise: 노이즈 제거 여부
        enhance: 대비 향상 여부
    """
    print("\n" + "=" * 60)
    print("문서 분류 시작")
    print("=" * 60)

    # 모델 로드
    print(f"\n모델 로드 중: {model_path}")
    classifier = DocumentClassifier()
    try:
        classifier.load_model(model_path)
    except FileNotFoundError:
        print(f"\n오류: 모델 파일을 찾을 수 없습니다: {model_path}")
        print("먼저 'train' 명령으로 모델을 훈련시키세요.")
        return

    # 이미지 파일 가져오기
    if os.path.isfile(input_path):
        image_files = [input_path]
        source_dir = os.path.dirname(input_path)
    elif os.path.isdir(input_path):
        image_files = get_image_files(input_path)
        source_dir = input_path
    else:
        print(f"\n오류: 유효하지 않은 경로입니다: {input_path}")
        return

    if not image_files:
        print(f"\n오류: 이미지 파일을 찾을 수 없습니다: {input_path}")
        return

    print(f"\n{len(image_files)}개의 이미지 파일 발견")

    # 이미지 전처리
    print("\n이미지 전처리 중...")
    preprocessor = ImagePreprocessor()
    processed_images = preprocessor.preprocess_batch(image_files, denoise=denoise, enhance=enhance)

    # 문서 분류
    print("\n문서 분류 중...")
    predictions = classifier.predict_with_labels(processed_images)

    # 결과 정리
    results = []
    for i, (image_path, (doc_type, probability)) in enumerate(zip(image_files, predictions)):
        filename = os.path.basename(image_path)
        results.append((filename, doc_type, probability))

    # 결과 출력
    print_classification_report(results)

    # 파일 정리 (output_dir가 지정된 경우)
    if output_dir:
        print(f"\n분류된 파일을 {output_dir}로 정리 중...")
        organize_files_by_type(results, source_dir, output_dir)
        print(f"\n완료! 파일이 {output_dir}에 정리되었습니다.")


def train_model(data_dir, model_path, epochs=20, use_pretrained=True):
    """
    모델 훈련

    Args:
        data_dir: 훈련 데이터 디렉토리 (train, test 서브디렉토리 포함)
        model_path: 모델 저장 경로
        epochs: 훈련 에포크 수
        use_pretrained: 사전 훈련된 모델 사용 여부
    """
    print("\n" + "=" * 60)
    print("모델 훈련 시작")
    print("=" * 60)

    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    # 디렉토리 확인
    if not os.path.exists(train_dir):
        print(f"\n오류: 훈련 데이터 디렉토리를 찾을 수 없습니다: {train_dir}")
        print("'init-data' 명령으로 데이터 구조를 생성하고 이미지를 추가하세요.")
        return

    # 데이터 로드
    print("\n훈련 데이터 로드 중...")
    X_train, y_train = load_dataset(train_dir)

    if len(X_train) == 0:
        print(f"\n오류: 훈련 데이터가 없습니다.")
        print(f"각 문서 타입별 폴더에 이미지를 추가하세요: {train_dir}")
        return

    print(f"훈련 데이터: {len(X_train)}개")

    # 검증 데이터 로드
    X_val, y_val = None, None
    if os.path.exists(test_dir):
        print("\n검증 데이터 로드 중...")
        X_val, y_val = load_dataset(test_dir)
        if len(X_val) > 0:
            print(f"검증 데이터: {len(X_val)}개")

    # 모델 구축 및 컴파일
    print("\n모델 구축 중...")
    classifier = DocumentClassifier()
    classifier.build_model(use_pretrained=use_pretrained)
    classifier.compile_model()

    print("\n모델 구조:")
    classifier.get_model_summary()

    # 모델 훈련
    print(f"\n모델 훈련 시작 (에포크: {epochs})...")
    history = classifier.train(X_train, y_train, X_val, y_val, epochs=epochs)

    # 모델 저장
    print(f"\n모델 저장 중: {model_path}")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    classifier.save_model(model_path)

    # 훈련 히스토리 시각화
    history_plot_path = model_path.replace('.h5', '_history.png').replace('.keras', '_history.png')
    plot_training_history(history, save_path=history_plot_path)

    print("\n훈련 완료!")


def load_dataset(data_dir):
    """
    데이터셋 로드

    Args:
        data_dir: 데이터 디렉토리 (각 클래스별 서브디렉토리 포함)

    Returns:
        tuple: (이미지 배열, 레이블 배열)
    """
    preprocessor = ImagePreprocessor()
    images = []
    labels = []

    for class_idx, doc_type in enumerate(DocumentClassifier.DOCUMENT_TYPES):
        class_dir = os.path.join(data_dir, doc_type)
        if not os.path.exists(class_dir):
            continue

        image_files = get_image_files(class_dir)
        for img_path in image_files:
            try:
                img = preprocessor.preprocess(img_path)
                images.append(img)
                labels.append(class_idx)
            except Exception as e:
                print(f"경고: {img_path} 로드 실패 - {str(e)}")

    return np.array(images), np.array(labels)


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(
        description="용지 구분 프로그램 - AI 기반 문서 분류 시스템",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예제:
  # 데이터 구조 초기화
  python main.py init-data

  # 모델 훈련
  python main.py train --data data --model models/document_classifier.keras --epochs 30

  # 단일 이미지 분류
  python main.py classify --input image.jpg --model models/document_classifier.keras

  # 디렉토리 내 모든 이미지 분류 및 정리
  python main.py classify --input images/ --model models/document_classifier.keras --output classified/

지원 문서 타입:
  - 신분증
  - 영수증
  - 계약서
  - 명함
  - 청구서
  - 기타
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="명령")

    # init-data 명령
    parser_init = subparsers.add_parser("init-data", help="데이터 디렉토리 구조 초기화")
    parser_init.add_argument("--data", default="data", help="데이터 디렉토리 (기본값: data)")

    # train 명령
    parser_train = subparsers.add_parser("train", help="모델 훈련")
    parser_train.add_argument("--data", default="data", help="데이터 디렉토리 (기본값: data)")
    parser_train.add_argument("--model", default="models/document_classifier.keras",
                              help="모델 저장 경로 (기본값: models/document_classifier.keras)")
    parser_train.add_argument("--epochs", type=int, default=20, help="훈련 에포크 수 (기본값: 20)")
    parser_train.add_argument("--no-pretrained", action="store_true",
                              help="사전 훈련된 모델 사용 안 함")

    # classify 명령
    parser_classify = subparsers.add_parser("classify", help="문서 분류")
    parser_classify.add_argument("--input", required=True,
                                 help="입력 이미지 파일 또는 디렉토리")
    parser_classify.add_argument("--model", default="models/document_classifier.keras",
                                 help="학습된 모델 경로 (기본값: models/document_classifier.keras)")
    parser_classify.add_argument("--output", help="분류된 파일을 저장할 디렉토리")
    parser_classify.add_argument("--denoise", action="store_true", help="노이즈 제거 적용")
    parser_classify.add_argument("--enhance", action="store_true", help="대비 향상 적용")

    args = parser.parse_args()

    if args.command == "init-data":
        create_sample_data_structure(args.data)

    elif args.command == "train":
        train_model(
            data_dir=args.data,
            model_path=args.model,
            epochs=args.epochs,
            use_pretrained=not args.no_pretrained
        )

    elif args.command == "classify":
        classify_documents(
            input_path=args.input,
            model_path=args.model,
            output_dir=args.output,
            denoise=args.denoise,
            enhance=args.enhance
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
