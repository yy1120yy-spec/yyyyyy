"""
이미지 전처리 모듈
Image preprocessing for document classification
"""

import cv2
import numpy as np
from PIL import Image


class ImagePreprocessor:
    """이미지 전처리 클래스"""

    def __init__(self, target_size=(224, 224)):
        """
        Args:
            target_size: 출력 이미지 크기 (width, height)
        """
        self.target_size = target_size

    def load_image(self, image_path):
        """
        이미지 파일 로드

        Args:
            image_path: 이미지 파일 경로

        Returns:
            numpy.ndarray: 로드된 이미지
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            raise Exception(f"이미지 로드 오류: {str(e)}")

    def resize_image(self, image):
        """
        이미지 크기 조정

        Args:
            image: 입력 이미지

        Returns:
            numpy.ndarray: 크기가 조정된 이미지
        """
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)

    def normalize_image(self, image):
        """
        이미지 정규화 (0-1 범위로)

        Args:
            image: 입력 이미지

        Returns:
            numpy.ndarray: 정규화된 이미지
        """
        return image.astype(np.float32) / 255.0

    def denoise_image(self, image):
        """
        이미지 노이즈 제거

        Args:
            image: 입력 이미지

        Returns:
            numpy.ndarray: 노이즈가 제거된 이미지
        """
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    def enhance_contrast(self, image):
        """
        이미지 대비 향상

        Args:
            image: 입력 이미지

        Returns:
            numpy.ndarray: 대비가 향상된 이미지
        """
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

    def preprocess(self, image_path, denoise=False, enhance=False):
        """
        전체 전처리 파이프라인

        Args:
            image_path: 이미지 파일 경로
            denoise: 노이즈 제거 여부
            enhance: 대비 향상 여부

        Returns:
            numpy.ndarray: 전처리된 이미지
        """
        # 이미지 로드
        image = self.load_image(image_path)

        # 노이즈 제거 (선택사항)
        if denoise:
            image = self.denoise_image(image)

        # 대비 향상 (선택사항)
        if enhance:
            image = self.enhance_contrast(image)

        # 크기 조정
        image = self.resize_image(image)

        # 정규화
        image = self.normalize_image(image)

        return image

    def preprocess_batch(self, image_paths, denoise=False, enhance=False):
        """
        여러 이미지 일괄 전처리

        Args:
            image_paths: 이미지 파일 경로 리스트
            denoise: 노이즈 제거 여부
            enhance: 대비 향상 여부

        Returns:
            numpy.ndarray: 전처리된 이미지 배치
        """
        processed_images = []
        for path in image_paths:
            try:
                img = self.preprocess(path, denoise, enhance)
                processed_images.append(img)
            except Exception as e:
                print(f"경고: {path} 처리 실패 - {str(e)}")
                continue

        return np.array(processed_images)
