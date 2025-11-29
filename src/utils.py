"""
유틸리티 함수 모듈
Utility functions for document classification
"""

import os
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def create_directory(path):
    """
    디렉토리 생성 (이미 존재하면 무시)

    Args:
        path: 생성할 디렉토리 경로
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def organize_files_by_type(results, source_dir, output_dir):
    """
    분류 결과에 따라 파일 정리

    Args:
        results: [(파일명, 문서타입, 확률)] 리스트
        source_dir: 원본 파일 디렉토리
        output_dir: 정리된 파일을 저장할 디렉토리
    """
    create_directory(output_dir)

    for filename, doc_type, probability in results:
        # 문서 타입별 디렉토리 생성
        type_dir = os.path.join(output_dir, doc_type)
        create_directory(type_dir)

        # 파일 복사
        source_path = os.path.join(source_dir, filename)
        dest_path = os.path.join(type_dir, filename)

        try:
            shutil.copy2(source_path, dest_path)
            print(f"[{doc_type}] {filename} (확률: {probability:.2%})")
        except Exception as e:
            print(f"파일 복사 오류: {filename} - {str(e)}")


def plot_training_history(history, save_path=None):
    """
    훈련 히스토리 시각화

    Args:
        history: Keras History 객체
        save_path: 그래프 저장 경로 (None이면 화면에 표시)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 정확도 그래프
    ax1.plot(history.history['accuracy'], label='훈련 정확도')
    if 'val_accuracy' in history.history:
        ax1.plot(history.history['val_accuracy'], label='검증 정확도')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('모델 정확도')
    ax1.legend()
    ax1.grid(True)

    # 손실 그래프
    ax2.plot(history.history['loss'], label='훈련 손실')
    if 'val_loss' in history.history:
        ax2.plot(history.history['val_loss'], label='검증 손실')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('모델 손실')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"훈련 히스토리 그래프가 {save_path}에 저장되었습니다.")
    else:
        plt.show()


def get_image_files(directory, extensions=None):
    """
    디렉토리에서 이미지 파일 목록 가져오기

    Args:
        directory: 검색할 디렉토리
        extensions: 지원할 파일 확장자 리스트

    Returns:
        list: 이미지 파일 경로 리스트
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']

    image_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions):
                image_files.append(os.path.join(root, file))

    return sorted(image_files)


def print_classification_report(results):
    """
    분류 결과 리포트 출력

    Args:
        results: [(파일명, 문서타입, 확률)] 리스트
    """
    print("\n" + "=" * 60)
    print("문서 분류 결과 리포트")
    print("=" * 60)

    # 문서 타입별 통계
    type_counts = {}
    for _, doc_type, _ in results:
        type_counts[doc_type] = type_counts.get(doc_type, 0) + 1

    print(f"\n총 {len(results)}개의 문서가 분류되었습니다.\n")

    print("문서 타입별 통계:")
    print("-" * 40)
    for doc_type, count in sorted(type_counts.items()):
        percentage = (count / len(results)) * 100
        print(f"{doc_type:12s}: {count:3d}개 ({percentage:5.1f}%)")

    print("\n" + "=" * 60)


def validate_image_path(path):
    """
    이미지 파일 경로 검증

    Args:
        path: 검증할 파일 경로

    Returns:
        bool: 유효한 이미지 파일 여부
    """
    if not os.path.exists(path):
        return False

    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    return any(path.lower().endswith(ext) for ext in valid_extensions)


def create_sample_data_structure(base_dir="data"):
    """
    샘플 데이터 디렉토리 구조 생성

    Args:
        base_dir: 기본 데이터 디렉토리
    """
    from src.classifier import DocumentClassifier

    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")

    # 각 문서 타입별 디렉토리 생성
    for doc_type in DocumentClassifier.DOCUMENT_TYPES:
        create_directory(os.path.join(train_dir, doc_type))
        create_directory(os.path.join(test_dir, doc_type))

    print(f"샘플 데이터 구조가 {base_dir}에 생성되었습니다.")
    print("\n각 문서 타입별 폴더에 이미지를 추가하세요:")
    for doc_type in DocumentClassifier.DOCUMENT_TYPES:
        print(f"  - {train_dir}/{doc_type}/")
        print(f"  - {test_dir}/{doc_type}/")
