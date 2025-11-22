# SAM3 빠른 시작 가이드

SAM3로 객체 검출을 시작하는 가장 빠른 방법입니다.

## 5분 안에 시작하기

### 1단계: 의존성 설치 (2분)

```bash
# requirements 설치
pip3 install -r requirements.txt
```

설치되는 주요 패키지:
- `transformers` - SAM3 모델
- `torch` - PyTorch (MPS 지원)
- `opencv-python`, `pillow`, `numpy` - 이미지 처리
- `accelerate` - 모델 가속

### 2단계: 폴더 준비 (30초)

```bash
# 입력/출력 폴더 생성
mkdir -p input output
```

### 3단계: 이미지 추가 (30초)

```bash
# 테스트할 이미지를 input 폴더에 복사
cp your_image.png input/
```

### 4단계: 실행 (2분)

#### 방법 A: GUI 사용 (추천)

```bash
python3 sam_gui.py
```

1. "Add Image(s)" 버튼 클릭
2. 이미지 선택
3. "Start Processing" 클릭
4. 완료!

#### 방법 B: CLI 사용

```bash
python3 sam_unified_detector.py
```

## 결과 확인

```bash
# 출력 폴더 열기
open output/
```

또는 GUI의 "Open Output Folder" 버튼 클릭

결과물:
```
output/
└── your_image/
    ├── your_image_object_0000.png  # 객체 1 (투명 배경)
    ├── your_image_object_0001.png  # 객체 2
    ├── ...
    └── your_image_visualization.png # 전체 감지 결과
```

## 설정 조정 (선택사항)

### GUI에서 조정

- **Backend**: `sam3` (최신) 또는 `sam2.1` (레거시)
- **Confidence**: 슬라이더로 감지 민감도 조정
- **Min Area**: 최소 객체 크기 설정
- **Presets**: Fast / Balanced / Quality 원클릭 설정

### config.py에서 조정

```python
# 백엔드 선택
MODEL_BACKEND = "sam3"  # 또는 "sam2.1"

# 신뢰도 임계값
CONFIDENCE_THRESHOLD = 0.25  # 낮을수록 더 많은 객체 감지

# 최소 객체 크기
MIN_OBJECT_AREA = 100  # 작은 노이즈 필터링
```

## 일반적인 사용 시나리오

### 시나리오 1: AI 생성 이미지에서 객체 추출

```bash
# 나노바나나 등으로 생성한 이미지를 input/에 넣기
cp nanobanana_output.png input/

# SAM3로 처리
python3 sam_unified_detector.py
```

### 시나리오 2: 제품 사진 배경 제거

```python
# config.py
OUTPUT_FORMAT = "rgba"  # 투명 배경
CROP_TO_BBOX = True     # 크롭하여 저장
CROP_PADDING = 20       # 여백 추가
```

### 시나리오 3: 배치 처리 (여러 이미지)

```bash
# input 폴더에 여러 이미지 추가
cp *.png input/

# GUI로 한 번에 처리
python3 sam_gui.py
# "Add Image(s)"에서 여러 파일 선택 가능
```

## 성능 최적화

### 빠른 처리가 필요할 때

**GUI Preset 사용:**
- "Fast" 버튼 클릭

**또는 config.py:**
```python
MODEL_BACKEND = "sam2.1"
SAM2_MODEL = "sam2.1_t.pt"
MIN_OBJECT_AREA = 500
```

### 최고 품질이 필요할 때

**GUI Preset 사용:**
- "Quality" 버튼 클릭

**또는 config.py:**
```python
MODEL_BACKEND = "sam3"
CONFIDENCE_THRESHOLD = 0.20
MIN_OBJECT_AREA = 50
```

## 문제 해결

### "No module named 'transformers'" 오류

```bash
pip3 install transformers
```

### 메모리 부족

```python
# config.py
MODEL_BACKEND = "sam2.1"
SAM2_MODEL = "sam2.1_t.pt"  # 더 작은 모델 사용
```

### 객체가 너무 많이 감지됨

```python
# config.py
CONFIDENCE_THRESHOLD = 0.4  # 임계값 높이기
MIN_OBJECT_AREA = 500       # 최소 크기 증가
```

### 객체가 너무 적게 감지됨

```python
# config.py
CONFIDENCE_THRESHOLD = 0.15  # 임계값 낮추기
MIN_OBJECT_AREA = 50         # 최소 크기 감소
```

### MPS 사용 불가 (M4 Mac 아닌 경우)

```python
# config.py
DEVICE = "cpu"  # 또는 "cuda" (NVIDIA GPU)
```

## 다음 단계

1. **고급 사용법**: [README.md](README.md) 참조
2. **SAM3 마이그레이션**: [MIGRATION_TO_SAM3.md](MIGRATION_TO_SAM3.md) 참조
3. **코드 커스터마이징**: `sam3_detector.py` 또는 `sam_object_detector.py` 수정

## 유용한 팁

### Tip 1: 프리뷰 먼저 보기

GUI의 visualization 파일(`*_visualization.png`)을 먼저 확인하여 감지된 객체가 적절한지 확인하세요.

### Tip 2: 설정 실험

같은 이미지로 다양한 설정을 테스트하여 최적값을 찾으세요:
- Confidence: 0.15, 0.25, 0.35
- Min Area: 50, 100, 500

### Tip 3: 배치 vs 개별

- **배치 처리**: 비슷한 타입의 이미지 여러 장
- **개별 처리**: 각 이미지마다 다른 설정이 필요할 때

### Tip 4: M4 Mac 최적화

- MPS가 자동으로 활성화되므로 추가 설정 불필요
- 32GB RAM이면 모든 모델 실행 가능
- AUTO_CLEANUP이 기본 활성화되어 메모리 관리 자동

## 지원 및 피드백

- **문제 발생**: GitHub Issues
- **성능 개선 아이디어**: Pull Requests 환영
- **질문**: README.md 먼저 확인

---

**축하합니다!** 🎉 SAM3로 객체 검출을 시작하셨습니다!
