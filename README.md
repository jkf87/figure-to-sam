# SAM Object Detector

자동으로 이미지에서 객체를 감지하고 분리하여 투명 배경 PNG로 저장하는 도구입니다.

**SAM3** (최신) 및 **SAM2.1** (Segment Anything Model)을 지원하며, M4 Mac (32GB RAM)에 최적화되어 있습니다.

## 주요 기능

- ✨ **자동 객체 감지**: 수동 프롬프트 없이 이미지의 모든 객체 자동 감지
- 🎯 **고품질 분할**: SAM3 (최신) 또는 SAM2.1 모델 선택 가능
- 📄 **PDF 지원**: PDF 문서를 자동으로 이미지로 변환하여 처리
- 📐 **문서 레이아웃 분석**: Surya OCR로 텍스트/표/도표 분리
- 🔄 **다중 백엔드**: SAM2.1 (범용), Surya (문서 특화)
- 🍎 **M4 Mac 최적화**: Metal Performance Shaders (MPS) 지원
- 🖼️ **투명 배경 PNG**: 재사용하기 쉬운 RGBA 형식 출력
- 📁 **배치 처리**: 폴더 내 여러 이미지/PDF 자동 처리
- 💾 **메모리 효율**: 32GB RAM에서 안정적으로 동작
- 🖥️ **GUI 지원**: 사용하기 쉬운 그래픽 인터페이스 제공

## 설치 방법

### 1. Python 환경 준비

Python 3.10 이상이 필요합니다:

```bash
# Python 버전 확인
python3 --version
```

### 2. 의존성 패키지 설치

```bash
# pip 업그레이드
pip3 install --upgrade pip

# 필요한 패키지 설치
pip3 install -r requirements.txt
```

설치되는 주요 패키지:
- `transformers` - SAM3 모델 (HuggingFace)
- `torch` - PyTorch (MPS 지원 포함)
- `opencv-python` - 이미지 처리
- `pillow` - PNG 저장
- `numpy` - 배열 연산
- `accelerate` - HuggingFace 모델 가속

선택 사항:
- `ultralytics` - SAM2.1 모델 (레거시)

### 3. 폴더 구조 생성

```bash
# 입력/출력 폴더 생성
mkdir -p input output
```

## 사용 방법

### 🖥️ GUI 사용 (추천)

GUI를 사용하면 드래그 앤 드롭으로 이미지를 추가하고, 설정을 쉽게 변경할 수 있습니다.

**실행:**

```bash
# 방법 1: 실행 스크립트 사용
./run_gui.sh

# 방법 2: 직접 실행
python3 sam_gui.py
```

**GUI 기능:**
- 🖱️ **이미지 추가**: 버튼 클릭으로 한 개 또는 여러 개 이미지 선택
- 🔄 **백엔드 선택**: SAM3 (최신) 또는 SAM2.1 (레거시) 선택 가능
- ⚙️ **설정 조정**: 모델, 신뢰도, 출력 형식 등 실시간 변경
- 🎨 **프리셋**: Fast/Balanced/Quality 원클릭 설정
- 📊 **실시간 진행률**: 처리 상태 및 로그 실시간 확인
- 📂 **결과 열기**: 처리 완료 후 바로 결과 폴더 열기

### 💻 명령줄 사용 (CLI)

#### 기본 사용법

1. **이미지를 `input/` 폴더에 넣기**

```bash
# 예시: kids_marketplace_home.png를 input 폴더로 복사
cp kids_marketplace_home.png input/
```

2. **스크립트 실행**

```bash
# SAM3 사용 (기본값, 추천)
python3 sam_unified_detector.py

# 또는 SAM2.1 사용 (config.py에서 MODEL_BACKEND = "sam2.1"로 변경 후)
python3 sam_unified_detector.py
```

3. **결과 확인**

추출된 객체들은 `output/` 폴더에 저장됩니다:

```
output/
└── kids_marketplace_home/
    ├── kids_marketplace_home_object_0000.png  # 가장 큰 객체
    ├── kids_marketplace_home_object_0001.png  # 두 번째 객체
    ├── kids_marketplace_home_object_0002.png  # 세 번째 객체
    ...
    └── kids_marketplace_home_visualization.png  # 전체 감지 결과
```

### 빠른 테스트

예시 이미지로 바로 테스트하려면:

```bash
# 실행 스크립트에 권한 부여
chmod +x run_example.sh

# 예시 실행
./run_example.sh
```

## 설정 커스터마이징

`config.py` 파일을 편집하여 다양한 설정을 변경할 수 있습니다:

### 주요 설정

```python
# 입력/출력 디렉토리
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

# 백엔드 선택
MODEL_BACKEND = "sam3"  # "sam3" (최신) 또는 "sam2.1" (레거시)

# SAM3 모델 (HuggingFace Transformers)
SAM3_MODEL = "facebook/sam3"

# SAM2.1 모델 (Ultralytics - 레거시)
SAM2_MODEL = "sam2.1_b.pt"  # tiny, small, base, large

# 최소 객체 크기 (픽셀)
MIN_OBJECT_AREA = 100  # 작은 노이즈 제거

# 신뢰도 임계값 (0.0 ~ 1.0)
CONFIDENCE_THRESHOLD = 0.25  # 낮을수록 더 많은 객체 감지

# 출력 형식
OUTPUT_FORMAT = "rgba"  # "rgba", "rgb", "both"

# 크롭 설정
CROP_TO_BBOX = True  # True = 파일 크기 작음, False = 원본 크기 유지
CROP_PADDING = 10  # 크롭 시 여백 (픽셀)
```

### 성능 조정

#### 더 빠른 처리 속도를 원한다면 (SAM2.1 사용):

```python
MODEL_BACKEND = "sam2.1"
SAM2_MODEL = "sam2.1_t.pt"  # Tiny 모델 사용
MIN_OBJECT_AREA = 500  # 더 큰 객체만 감지
```

#### 더 높은 품질을 원한다면 (SAM3 사용 - 추천):

```python
MODEL_BACKEND = "sam3"  # 최신 SAM3 모델
CONFIDENCE_THRESHOLD = 0.3  # 적절한 임계값
MIN_OBJECT_AREA = 50  # 작은 객체도 감지
```

## 모델 비교

### SAM3 (HuggingFace Transformers - 추천)

| 모델 | 백엔드 | 속도 | 품질 | 메모리 사용 | 추천 용도 |
|------|--------|------|------|-------------|-----------|
| `facebook/sam3` | HuggingFace | 보통 ⚡⚡ | 최고 ⭐⭐⭐⭐⭐ | 중간 | **최신 모델 (기본값)** |

### SAM2.1 (Ultralytics - 레거시)

| 모델 | 백엔드 | 파라미터 | 속도 | 품질 | 메모리 사용 | 추천 용도 |
|------|--------|----------|------|------|-------------|-----------|
| `sam2.1_t.pt` | Ultralytics | 38.9M | 빠름 ⚡⚡⚡ | 보통 | 낮음 | 빠른 프로토타이핑 |
| `sam2.1_s.pt` | Ultralytics | 46M | 빠름 ⚡⚡ | 좋음 | 낮음 | 일반적인 사용 |
| `sam2.1_b.pt` | Ultralytics | 80.8M | 보통 ⚡ | 우수 ⭐⭐⭐ | 보통 | 균형잡힌 선택 |
| `sam2.1_l.pt` | Ultralytics | 224.4M | 느림 | 최고 ⭐⭐⭐⭐ | 높음 | 최고 품질 필요 시 |

**성능 참고:**
- SAM3는 더 적은 개념에서도 높은 정확도를 제공합니다
- M4 Mac 32GB에서는 모든 모델이 실행 가능합니다
- SAM3는 기본적으로 자동 그리드 기반 감지를 사용합니다

## 성능 벤치마크

M4 Mac (32GB RAM)에서 예상 성능:

- **처리 속도**: 이미지당 약 25-35초
- **메모리 사용**: 약 4-6GB
- **검출 능력**: 이미지당 수십~수백 개 객체 감지 가능

예시 (kids_marketplace_home.png):
- 이미지 크기: 1200x800
- 감지된 객체: ~20개
- 처리 시간: ~28초
- 메모리 사용: ~5GB

## 문제 해결

### MPS 장치를 찾을 수 없음

```
MPS not available - PyTorch not built with MPS
```

**해결 방법**: PyTorch 재설치

```bash
pip3 uninstall torch torchvision
pip3 install torch torchvision
```

### 메모리 부족 오류

**해결 방법**: 더 작은 모델 사용

```python
# config.py에서 변경
SAM_MODEL = "sam2.1_t.pt"  # Tiny 모델로 변경
```

### 객체가 너무 많이 감지됨

**해결 방법**: 신뢰도 임계값 상향

```python
# config.py에서 변경
CONFIDENCE_THRESHOLD = 0.4  # 0.25에서 0.4로 증가
MIN_OBJECT_AREA = 500  # 작은 객체 필터링
```

### 객체가 너무 적게 감지됨

**해결 방법**: 신뢰도 임계값 하향

```python
# config.py에서 변경
CONFIDENCE_THRESHOLD = 0.15  # 0.25에서 0.15로 감소
MIN_OBJECT_AREA = 50  # 작은 객체도 포함
```

### 처리 속도가 너무 느림

**해결 방법**:
1. Tiny 모델 사용
2. 이미지 크기 줄이기
3. CPU 대신 MPS 사용 확인

```bash
# MPS 사용 여부 확인
python3 -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

## 고급 사용법

### 특정 이미지만 처리

```python
# sam_object_detector.py 수정
# main() 함수에서:

detector = SAMObjectDetector()
detector.load_model()

# 단일 이미지 처리
image_path = Path("input/kids_marketplace_home.png")
output_dir = Path("output")
num_objects, time_taken = detector.process_image(image_path, output_dir)

print(f"Extracted {num_objects} objects in {time_taken:.1f}s")
```

### Python 스크립트에서 사용

```python
from pathlib import Path
from sam_object_detector import SAMObjectDetector
import config

# 설정 변경
config.OUTPUT_FORMAT = "rgba"
config.CROP_TO_BBOX = True
config.SAVE_VISUALIZATION = True

# 감지기 생성
detector = SAMObjectDetector(model_name="sam2.1_b.pt", device="mps")
detector.load_model()

# 이미지 처리
stats = detector.process_directory(
    input_dir=Path("input"),
    output_dir=Path("output")
)

# 결과 출력
detector.print_summary(stats)
```

### 커스텀 후처리

```python
from sam_object_detector import SAMObjectDetector
from PIL import Image, ImageFilter

detector = SAMObjectDetector()
detector.load_model()

# 객체 감지
image_path = Path("input/image.png")
objects = detector.detect_objects(image_path)

# 커스텀 처리
for i, obj in enumerate(objects):
    # RGBA 이미지 추출
    rgba_img = detector.extract_object_rgba(image_rgb, obj['mask'], obj['bbox'])

    # 블러 효과 추가
    blurred = rgba_img.filter(ImageFilter.GaussianBlur(radius=2))

    # 저장
    blurred.save(f"output/custom_{i}.png")
```

## 프로젝트 구조

```
figure-to-sam/
├── README.md                    # 이 파일
├── spec.md                      # 프로젝트 스펙
├── requirements.txt             # Python 의존성
├── config.py                    # 설정 파일
├── sam_object_detector.py       # 메인 스크립트
├── run_example.sh              # 예시 실행 스크립트
├── kids_marketplace_home.png   # 예시 이미지
├── input/                      # 입력 이미지 폴더
└── output/                     # 출력 결과 폴더
    └── [이미지명]/
        ├── *_object_0000.png   # 추출된 객체들
        └── *_visualization.png # 시각화 결과
```

## 기술 스택

- **SAM3**: Meta의 최신 Segment Anything Model (HuggingFace)
- **SAM2.1**: Meta의 Segment Anything Model v2.1 (Ultralytics)
- **HuggingFace Transformers**: SAM3 모델 로딩 및 추론
- **Ultralytics**: SAM2.1 구현 및 추론 엔진 (레거시)
- **PyTorch**: MPS 백엔드로 M4 GPU 가속
- **OpenCV**: 이미지 로딩 및 처리
- **Pillow**: PNG 저장 및 투명도 처리

## 라이선스

이 프로젝트는 SAM2.1 모델을 사용합니다:
- SAM2.1: Apache 2.0 License (Meta)
- Ultralytics: AGPL-3.0 License

## 참고 자료

- [SAM3 HuggingFace 모델](https://huggingface.co/facebook/sam3)
- [SAM2 공식 문서](https://github.com/facebookresearch/sam2)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [Ultralytics SAM 문서](https://docs.ultralytics.com/models/sam/)
- [PyTorch MPS 가이드](https://pytorch.org/docs/stable/notes/mps.html)

## 문의 및 기여

문제가 발생하거나 개선 사항이 있다면 이슈를 등록해주세요.

---

**Made with ❤️ for M4 Mac**
