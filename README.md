# 용지 구분 프로그램 (Document Classification System)

AI 기반 자동 문서 분류 시스템입니다. 스캔된 이미지나 사진을 분석하여 문서 종류를 자동으로 구분합니다.

## 주요 기능

- 이미지/스캔 문서 자동 분류
- 6가지 문서 타입 지원 (신분증, 영수증, 계약서, 명함, 청구서, 기타)
- AI 기반 딥러닝 모델 (MobileNetV2 전이 학습 또는 커스텀 CNN)
- 이미지 전처리 (노이즈 제거, 대비 향상)
- 분류된 파일 자동 정리
- 명령줄 인터페이스 (CLI)

## 시스템 요구사항

- Python 3.8 이상
- 최소 4GB RAM (모델 훈련 시 8GB 권장)
- GPU (선택사항, 훈련 속도 향상)

## 설치 방법

### 1. 저장소 클론

```bash
git clone https://github.com/yy1120yy-spec/yyyyyy.git
cd yyyyyy
```

### 2. 필요한 패키지 설치

```bash
pip install -r requirements.txt
```

## 사용 방법

### 1. 데이터 구조 초기화

먼저 훈련 데이터를 위한 디렉토리 구조를 생성합니다:

```bash
python main.py init-data
```

이 명령은 다음과 같은 구조를 생성합니다:

```
data/
├── train/
│   ├── 신분증/
│   ├── 영수증/
│   ├── 계약서/
│   ├── 명함/
│   ├── 청구서/
│   └── 기타/
└── test/
    ├── 신분증/
    ├── 영수증/
    ├── 계약서/
    ├── 명함/
    ├── 청구서/
    └── 기타/
```

### 2. 훈련 데이터 준비

각 문서 타입별 폴더에 해당하는 이미지 파일을 추가합니다:

- `data/train/신분증/` - 신분증 이미지들
- `data/train/영수증/` - 영수증 이미지들
- `data/train/계약서/` - 계약서 이미지들
- 등등...

**권장 데이터 수량:**
- 훈련용: 각 카테고리당 최소 50-100개 이미지
- 검증용: 각 카테고리당 최소 10-20개 이미지

### 3. 모델 훈련

준비된 데이터로 모델을 훈련합니다:

```bash
# 기본 설정 (사전 훈련된 MobileNetV2 사용, 20 에포크)
python main.py train

# 커스텀 설정
python main.py train --data data --model models/my_model.keras --epochs 30

# 사전 훈련된 모델 없이 처음부터 훈련 (더 오래 걸림)
python main.py train --no-pretrained --epochs 50
```

**훈련 옵션:**
- `--data`: 데이터 디렉토리 (기본값: `data`)
- `--model`: 모델 저장 경로 (기본값: `models/document_classifier.keras`)
- `--epochs`: 훈련 에포크 수 (기본값: 20)
- `--no-pretrained`: 사전 훈련된 모델 사용 안 함

훈련이 완료되면 모델 파일과 훈련 히스토리 그래프가 생성됩니다.

### 4. 문서 분류

훈련된 모델로 새로운 문서를 분류합니다:

```bash
# 단일 이미지 분류
python main.py classify --input image.jpg --model models/document_classifier.keras

# 디렉토리 내 모든 이미지 분류
python main.py classify --input images/ --model models/document_classifier.keras

# 분류 결과를 폴더별로 정리
python main.py classify --input images/ --model models/document_classifier.keras --output classified/

# 이미지 전처리 옵션 사용
python main.py classify --input images/ --model models/document_classifier.keras --denoise --enhance
```

**분류 옵션:**
- `--input`: 입력 이미지 파일 또는 디렉토리 (필수)
- `--model`: 학습된 모델 경로 (기본값: `models/document_classifier.keras`)
- `--output`: 분류된 파일을 저장할 디렉토리 (선택사항)
- `--denoise`: 노이즈 제거 적용
- `--enhance`: 대비 향상 적용

## 프로젝트 구조

```
yyyyyy/
├── src/                          # 소스 코드
│   ├── __init__.py              # 패키지 초기화
│   ├── preprocessor.py          # 이미지 전처리 모듈
│   ├── classifier.py            # 문서 분류 모델
│   └── utils.py                 # 유틸리티 함수
├── models/                       # 학습된 모델 저장
├── data/                         # 데이터셋
│   ├── train/                   # 훈련 데이터
│   └── test/                    # 검증 데이터
├── main.py                       # 메인 실행 파일
├── requirements.txt              # 패키지 의존성
└── README.md                     # 사용 가이드
```

## 지원 문서 타입

1. **신분증** - 주민등록증, 운전면허증, 여권 등
2. **영수증** - 구매 영수증, 거래 명세서 등
3. **계약서** - 각종 계약서, 동의서 등
4. **명함** - 비즈니스 카드
5. **청구서** - 세금계산서, 청구서 등
6. **기타** - 위 카테고리에 속하지 않는 문서

## 기술 스택

- **Python** - 프로그래밍 언어
- **TensorFlow/Keras** - 딥러닝 프레임워크
- **OpenCV** - 이미지 처리
- **NumPy** - 수치 연산
- **Matplotlib** - 시각화

## 모델 아키텍처

### 옵션 1: 전이 학습 (기본, 권장)
- **베이스 모델**: MobileNetV2 (ImageNet 사전 훈련)
- **커스텀 레이어**: GlobalAveragePooling + Dense layers
- **장점**: 적은 데이터로도 높은 정확도, 빠른 훈련

### 옵션 2: 커스텀 CNN
- **아키텍처**: 4개의 Conv2D + MaxPooling 레이어
- **장점**: 완전한 커스터마이징 가능
- **단점**: 더 많은 데이터와 훈련 시간 필요

## 성능 향상 팁

1. **데이터 품질**
   - 다양한 조명, 각도의 이미지 수집
   - 고해상도 이미지 사용
   - 각 카테고리당 균등한 데이터 수

2. **전처리**
   - 스캔 품질이 낮은 경우 `--denoise` 옵션 사용
   - 흐릿한 이미지는 `--enhance` 옵션 사용

3. **모델 튜닝**
   - 에포크 수 조정 (`--epochs`)
   - 데이터 증강 (향후 버전에서 지원 예정)

## 문제 해결

### Q: "모델 파일을 찾을 수 없습니다" 오류
A: 먼저 `python main.py train` 명령으로 모델을 훈련시켜야 합니다.

### Q: 정확도가 낮습니다
A: 다음을 확인하세요:
- 각 카테고리당 충분한 훈련 데이터 (최소 50개)
- 데이터 품질 (해상도, 선명도)
- 에포크 수 증가 (`--epochs 50`)

### Q: GPU를 사용하고 싶습니다
A: TensorFlow GPU 버전을 설치하세요:
```bash
pip install tensorflow-gpu
```

## 향후 계획

- [ ] 웹 인터페이스 (Web UI)
- [ ] 데이터 증강 (Data Augmentation)
- [ ] 추가 문서 타입 지원
- [ ] OCR 통합
- [ ] 배치 처리 성능 최적화

## 라이선스

MIT License

## 기여

이슈 리포트와 풀 리퀘스트는 언제나 환영합니다!

## 문의

문제가 있거나 궁금한 점이 있으시면 GitHub Issues에 등록해주세요.
