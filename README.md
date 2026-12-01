# Korean Offensive Language Detection

`klue/roberta-base`를 활용한 **한국어 혐오 표현 이진 분류** 프로젝트입니다.
AEDA 증강과 Transformer Encoder 층 제거에 따른 성능·학습 시간을 비교합니다.

- **데이터:** [Korean HateSpeech Dataset](https://github.com/kocohub/korean-hate-speech)
- **라벨:** `True` = 원본 `hate`, `False` = 원본 `offensive` 또는 `none`
- **데이터 분할:** 라벨이 공개된 train/dev를 합쳐 학습·검증·테스트 8:1:1로 재분할

## 실행 파일

| 파일 | 역할 |
|---|---|
| `data_preprocessing.py` | 라벨 변환 및 데이터 분할 |
| `train.py` | 기본 12층 모델 학습 |
| `train_topdrop.py` | 뒤쪽 Encoder를 지정 개수만큼 제거하고 학습 |
| `test.py` | 테스트 평가와 문장별 예측 결과 저장 |
| `analyze_cka.py` | 층별 CKA 유사도 계산과 제거 후보 분석 |

## 실행

```powershell
python -m pip install torch transformers datasets accelerate scikit-learn wandb matplotlib

git clone https://github.com/kocohub/korean-hate-speech.git korean-hate-speech
python data_preprocessing.py

# 기본 12층 모델 학습
python train.py --epochs 50 --no-wandb

# 뒤쪽 Encoder 10개 제거: 2층으로 학습
python train_topdrop.py --drop-count 10 --epochs 50 --no-wandb

# 기본 모델의 테스트 평가
python test.py --model-dir models/roberta-hate
```

`--drop-count`는 **0~11**이며 최소 1층을 유지합니다. 학습 명령에 `--aeda`를 추가하면 epoch마다 새로 증강합니다.
기본 설정은 batch size **32**, learning rate **2e-5**, 최대 길이 **128**, seed **42**입니다. W&B 기록은 `--no-wandb`를 빼면 활성화됩니다.

## 실험 결과

동일한 설정으로 50 epoch 학습한 결과 일부입니다. Macro F1은 **검증 데이터** 기준이며, 총 시간에는 학습 중 평가·체크포인트 저장이 포함됩니다.

| 남은 Encoder | 검증 Macro F1 | 총 학습 시간 |
|---:|---:|---:|
| 12층 | 0.8086 | 30분 07초 |
| 2층 | 0.7699 | 7분 40초 |
| 1층 | 0.7601 | 4분 47초 |

## 폴더와 결과 파일

| 폴더 | 내용 |
|---|---|
| [runs/](runs/) | `base`, `batch_16`, `epochs_25` 등 조건별 기존 실험 기록 |
| [models/](models/) | `roberta-hate`, `topdrop_*` 등 모델별 실험 기록 |
| [analysis/cka/](analysis/cka/) | 실행별 CKA 수치, 그림, 요약 보고서 |
| [analysis/timing/](analysis/timing/) | 실행별 학습·추론 시간 비교 결과 |
| [tests/](tests/) | 기능 검증 코드 |

`runs/<실험>/`, `models/<실험>/`의 주요 파일:

| 파일 | 내용 |
|---|---|
| `config.json` | 모델 구조와 라벨 설정 |
| `tokenizer.json`, `tokenizer_config.json` | 토크나이저와 설정 |
| `training_metadata.json` | 학습 인자, 최고 epoch, 시간 원본 수치 |
| `training_report.md` | 최고 모델 지표와 총·epoch별 학습 시간 |
| `validation_metrics.json` | 최고 모델의 검증 평가 지표 |

CKA 결과는 모델별 `cka_*.csv`(유사도 행렬), `result.json`(상세 결과), `heatmap.*`(그림)과 실행별 `summary.*`, `overview.*`, `manifest.json`(분석 조건)으로 구성됩니다. `cka_values.md`, `cka_adjacent_values.csv`, `cka_at_least_090.*`에는 수치와 0.9 이상 구간을 정리했습니다. `.matplotlib/`는 자동 생성된 폰트 캐시입니다.

시간 비교 폴더의 `measurements.json`은 측정 조건과 원시값, `summary.csv`와 `summary.md`는 비교표입니다.

`tests/`의 파일:

| 파일 | 검증 대상 |
|---|---|
| `test_augmentation.py` | AEDA 원문·라벨 보존과 재현성 |
| `test_epoch_augmentation.py` | epoch별 증강 갱신 |
| `test_cka.py` | CKA 계산과 후보 선정 |
| `test_topdrop.py` | 층 제거, CLI 인자, 모델 저장·재로딩 |
| `test_training_report.py` | 시간 측정과 보고서 생성 |
| `test_drop_layer2.py` | 원래 2층 제거 |
| `test_drop_layer3_6.py` | 원래 3·6층 제거 |
| `test_drop_layer6.py` | 원래 6층 제거 |

`test_drop_layer*.py` 3개는 Git 업로드에서 제외한 개별 학습 스크립트에 의존하므로, 해당 스크립트가 없으면 실행되지 않습니다.

최고 검증 Macro F1의 가중치를 최종 모델로 저장합니다. **데이터셋과 학습 가중치는 저장소에 포함하지 않습니다.** 평가하려면 로컬에서 학습한 모델 또는 별도로 준비한 가중치가 필요합니다.

## 보조 모듈

직접 실행하지 않고 학습 코드에서 불러옵니다.

| 파일 | 역할 |
|---|---|
| `augmentation.py` | 구두점 삽입 방식의 AEDA 증강 함수 |
| `training_data.py` | epoch마다 AEDA 변형을 갱신하는 학습 데이터셋 |
| `training_report.py` | 학습 시간 측정과 Markdown 보고서 생성 |
