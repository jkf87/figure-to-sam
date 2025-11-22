# SAM3 마이그레이션 가이드

이 문서는 SAM2.1에서 SAM3로 업그레이드하는 방법을 안내합니다.

## 변경 사항 요약

### 1. 새로운 백엔드 시스템
- **이전**: Ultralytics SAM2.1만 지원
- **현재**: SAM3 (HuggingFace Transformers) + SAM2.1 (Ultralytics) 이중 지원

### 2. 새로운 파일 구조
```
figure-to-sam/
├── sam_object_detector.py      # SAM2.1 구현 (레거시)
├── sam3_detector.py             # SAM3 구현 (신규)
├── sam_unified_detector.py      # 통합 인터페이스 (신규)
├── sam_gui.py                   # GUI (SAM3 지원으로 업데이트)
└── config.py                    # 설정 (백엔드 선택 옵션 추가)
```

### 3. 의존성 변경
**requirements.txt** 업데이트:
```diff
+ transformers>=4.50.0           # SAM3 지원
+ accelerate>=0.20.0             # HuggingFace 가속
- ultralytics>=8.3.0 (선택사항)  # SAM2.1 레거시 지원
```

## 마이그레이션 단계

### 1단계: 의존성 업데이트

```bash
# 기존 패키지 제거 (선택사항)
pip3 uninstall ultralytics -y

# 새 의존성 설치
pip3 install -r requirements.txt
```

### 2단계: 설정 파일 업데이트

**config.py** 변경사항:

```python
# 기존
SAM_MODEL = "sam2.1_b.pt"

# 신규
MODEL_BACKEND = "sam3"  # 또는 "sam2.1"
SAM3_MODEL = "facebook/sam3"
SAM2_MODEL = "sam2.1_b.pt"  # SAM2.1 사용 시
```

### 3단계: 코드 실행 방법 변경

#### CLI 사용법

**기존:**
```bash
python3 sam_object_detector.py
```

**신규 (추천):**
```bash
# SAM3 사용 (기본값)
python3 sam_unified_detector.py

# SAM2.1 계속 사용
# config.py에서 MODEL_BACKEND = "sam2.1"로 변경 후
python3 sam_unified_detector.py
```

#### Python 스크립트 사용법

**기존:**
```python
from sam_object_detector import SAMObjectDetector

detector = SAMObjectDetector(model_name="sam2.1_b.pt")
detector.load_model()
detector.process_directory(input_dir, output_dir)
```

**신규:**
```python
from sam_unified_detector import create_detector
import config

# SAM3 사용
config.MODEL_BACKEND = "sam3"
detector = create_detector()

# 또는 SAM2.1 사용
detector = create_detector(
    model_backend="sam2.1",
    model_name="sam2.1_b.pt"
)

detector.load_model()
detector.process_directory(input_dir, output_dir)
```

### 4단계: GUI 사용

GUI는 자동으로 두 백엔드를 모두 지원합니다:

```bash
python3 sam_gui.py
```

GUI에서 "Backend" 드롭다운에서 `sam3` 또는 `sam2.1`을 선택할 수 있습니다.

## SAM3의 주요 차이점

### 1. 자동 감지 방식
- **SAM2.1**: Ultralytics의 자동 감지
- **SAM3**: 그리드 기반 점 프롬프트 자동 생성 (더 정확)

### 2. 모델 로딩
- **SAM2.1**: Ultralytics 캐시 (`~/.cache/ultralytics/`)
- **SAM3**: HuggingFace Hub 캐시 (`~/.cache/huggingface/`)

### 3. 성능
- **SAM3**: 270K 개념 지원, 더 높은 정확도
- **SAM2.1**: 빠른 처리 속도, 다양한 모델 크기 옵션

## 하위 호환성

기존 SAM2.1 코드는 **계속 작동**합니다:

```bash
# 레거시 스크립트는 여전히 사용 가능
python3 sam_object_detector.py
```

다만 SAM2.1을 사용하려면:
1. `ultralytics` 패키지 설치 필요 (requirements.txt 주석 해제)
2. `config.py`에서 `MODEL_BACKEND = "sam2.1"` 설정

## 성능 비교

| 백엔드 | 정확도 | 속도 | 메모리 | 추천 용도 |
|--------|--------|------|--------|-----------|
| SAM3 | ⭐⭐⭐⭐⭐ | ⚡⚡ | 중간 | 고품질 객체 검출 |
| SAM2.1 Base | ⭐⭐⭐ | ⚡ | 중간 | 균형잡힌 성능 |
| SAM2.1 Tiny | ⭐⭐ | ⚡⚡⚡ | 낮음 | 빠른 프로토타이핑 |
| SAM2.1 Large | ⭐⭐⭐⭐ | ⚡ | 높음 | 최고 품질 (레거시) |

## 권장 사항

### 새 프로젝트
- **SAM3** 사용을 권장합니다 (최신 모델, 더 높은 정확도)

### 기존 프로젝트
- 처리 시간이 중요하다면: **SAM2.1 Tiny** 유지
- 정확도가 중요하다면: **SAM3**로 업그레이드
- 현재 결과에 만족한다면: 변경 불필요

### M4 Mac 최적화
- 두 백엔드 모두 MPS (Metal Performance Shaders) 지원
- 32GB RAM에서 안정적으로 동작
- SAM3는 자동으로 배치 처리로 메모리 최적화

## 문제 해결

### SAM3 모델 다운로드 실패
```bash
# HuggingFace 토큰 설정 (필요시)
huggingface-cli login
```

### Transformers 버전 오류
```bash
pip3 install --upgrade transformers accelerate
```

### SAM2.1 계속 사용하고 싶을 때
```bash
# ultralytics 설치
pip3 install ultralytics>=8.3.0

# config.py 수정
MODEL_BACKEND = "sam2.1"
SAM2_MODEL = "sam2.1_b.pt"
```

### GUI에서 백엔드 선택이 안 보일 때
- `sam_gui.py`가 최신 버전인지 확인
- 재시작 후 다시 시도

## 추가 도움말

문제가 발생하면:
1. 의존성이 올바르게 설치되었는지 확인
2. Python 버전 확인 (3.10 이상 필요)
3. GitHub Issues에 문의

## 결론

SAM3로의 마이그레이션은:
- ✅ 점진적으로 진행 가능 (하위 호환성 유지)
- ✅ 더 높은 정확도 제공
- ✅ GUI에서 간단히 전환 가능
- ✅ 기존 워크플로우 유지

**추천**: 테스트용으로 SAM3를 먼저 시도해보고, 결과가 만족스러우면 기본값으로 사용하세요.
