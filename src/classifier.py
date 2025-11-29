"""
문서 분류 모듈
Document classification using CNN
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import pickle


class DocumentClassifier:
    """문서 분류 클래스"""

    # 지원하는 문서 타입
    DOCUMENT_TYPES = [
        "신분증",      # ID Card
        "영수증",      # Receipt
        "계약서",      # Contract
        "명함",        # Business Card
        "청구서",      # Invoice
        "기타"         # Others
    ]

    def __init__(self, num_classes=6, input_shape=(224, 224, 3)):
        """
        Args:
            num_classes: 분류할 문서 타입 수
            input_shape: 입력 이미지 크기
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self.history = None

    def build_model(self, use_pretrained=True):
        """
        CNN 모델 구축

        Args:
            use_pretrained: 사전 훈련된 모델(MobileNetV2) 사용 여부

        Returns:
            keras.Model: 구축된 모델
        """
        if use_pretrained:
            # MobileNetV2 사용 (전이 학습)
            base_model = MobileNetV2(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet'
            )
            base_model.trainable = False  # 기본 레이어는 동결

            model = models.Sequential([
                base_model,
                layers.GlobalAveragePooling2D(),
                layers.Dropout(0.2),
                layers.Dense(128, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        else:
            # 간단한 CNN 모델 구축
            model = models.Sequential([
                layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Flatten(),
                layers.Dropout(0.5),
                layers.Dense(256, activation='relu'),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, activation='softmax')
            ])

        self.model = model
        return model

    def compile_model(self, learning_rate=0.001):
        """
        모델 컴파일

        Args:
            learning_rate: 학습률
        """
        if self.model is None:
            raise ValueError("먼저 build_model()을 호출하세요.")

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=20, batch_size=32):
        """
        모델 훈련

        Args:
            X_train: 훈련 이미지 데이터
            y_train: 훈련 레이블
            X_val: 검증 이미지 데이터
            y_val: 검증 레이블
            epochs: 훈련 에포크 수
            batch_size: 배치 크기

        Returns:
            History: 훈련 히스토리
        """
        if self.model is None:
            raise ValueError("먼저 build_model()과 compile_model()을 호출하세요.")

        # 콜백 설정
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7
            )
        ]

        # 검증 데이터 설정
        validation_data = (X_val, y_val) if X_val is not None else None

        # 모델 훈련
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        return self.history

    def predict(self, images):
        """
        문서 타입 예측

        Args:
            images: 예측할 이미지 (numpy array)

        Returns:
            tuple: (예측된 클래스 인덱스, 확률)
        """
        if self.model is None:
            raise ValueError("모델이 로드되지 않았습니다.")

        # 단일 이미지인 경우 배치 차원 추가
        if len(images.shape) == 3:
            images = np.expand_dims(images, axis=0)

        predictions = self.model.predict(images, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        probabilities = np.max(predictions, axis=1)

        return predicted_classes, probabilities

    def predict_with_labels(self, images):
        """
        문서 타입 예측 (레이블 포함)

        Args:
            images: 예측할 이미지

        Returns:
            list: (문서 타입 이름, 확률) 튜플 리스트
        """
        predicted_classes, probabilities = self.predict(images)

        results = []
        for cls, prob in zip(predicted_classes, probabilities):
            doc_type = self.DOCUMENT_TYPES[cls]
            results.append((doc_type, float(prob)))

        return results

    def save_model(self, model_path):
        """
        모델 저장

        Args:
            model_path: 모델 저장 경로
        """
        if self.model is None:
            raise ValueError("저장할 모델이 없습니다.")

        # 모델 저장
        self.model.save(model_path)
        print(f"모델이 {model_path}에 저장되었습니다.")

    def load_model(self, model_path):
        """
        모델 로드

        Args:
            model_path: 모델 파일 경로
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {model_path}")

        self.model = keras.models.load_model(model_path)
        print(f"모델이 {model_path}에서 로드되었습니다.")

    def get_model_summary(self):
        """모델 요약 정보 출력"""
        if self.model is None:
            raise ValueError("모델이 없습니다.")

        return self.model.summary()

    def evaluate(self, X_test, y_test):
        """
        모델 평가

        Args:
            X_test: 테스트 이미지 데이터
            y_test: 테스트 레이블

        Returns:
            tuple: (loss, accuracy)
        """
        if self.model is None:
            raise ValueError("모델이 로드되지 않았습니다.")

        results = self.model.evaluate(X_test, y_test, verbose=0)
        loss, accuracy = results[0], results[1]

        print(f"테스트 Loss: {loss:.4f}")
        print(f"테스트 Accuracy: {accuracy:.4f}")

        return loss, accuracy
