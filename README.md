# Korean Offensive Language Detection

`klue/roberta-base`를 활용한 **한국어 혐오 표현 이진·3분류 및 K-HATERS 4분류** 프로젝트입니다.
AEDA 증강과 Transformer Encoder 층 제거에 따른 성능·학습 시간을 비교합니다.

- **데이터:** [Korean HateSpeech Dataset](https://github.com/kocohub/korean-hate-speech)
- **라벨:** `True` = 원본 `hate`, `False` = 원본 `offensive` 또는 `none`
- **3분류 라벨:** `none=0`, `offensive=1`, `hate=2`
- **데이터 분할:** 라벨이 공개된 train/dev를 합쳐 학습·검증·테스트 8:1:1로 재분할

## 실행 파일

| 파일 | 역할 |
|---|---|
| `preprocessing/data_preprocessing.py` | KHS 이진 라벨 변환 및 데이터 분할 |
| `train.py` | 기본 12층 모델 학습 |
| `train_topdrop.py` | Encoder 층 제거 및 이진 분류 가중치 초기화 비교 학습 |
| `test.py` | 테스트 평가와 문장별 예측 결과 저장 |
| `preprocessing/data_preprocessing_3class.py` | 원본 세 라벨을 유지하며 기존과 동일한 seed·방식으로 별도 분할 |
| `preprocessing/data_preprocessing_khaters.py` | K-HATERS 원본 4클래스·분할·주석을 유지하며 TSV로 변환 |
| `preprocessing/prepare_khs_label_experiments.py` | KHS 다운샘플링, `offensive`·`hate` 병합 실험용 TSV 생성 |
| `train_3class.py` | 3분류 학습, `--drop-count`·`--drop-layers`로 Encoder 제거 |
| `train_4class.py` | K-HATERS 원본 4분류 학습, 동일한 인자로 Encoder 제거 |
| `test_3class.py` | 3분류 평가·혼동행렬·클래스별 확률 및 이진 환산 지표 저장 |
| `analyze_cka.py` | 층별 CKA 유사도 계산과 제거 후보 분석 |

## 실행

```powershell
python -m pip install torch transformers datasets accelerate scikit-learn wandb matplotlib

git clone https://github.com/kocohub/korean-hate-speech.git korean-hate-speech
python -m preprocessing.data_preprocessing

# 기본 12층 모델 학습
python train.py --epochs 50 --no-wandb

# 뒤쪽 Encoder 10개 제거: 2층으로 학습
python train_topdrop.py --drop-count 10 --epochs 50 --no-wandb

# CKA 후보 및 비교층 제거: 원래 12층 중 지정한 층만 제거
python train_topdrop.py --drop-layers 6 --epochs 50 --no-wandb
python train_topdrop.py --drop-layers 7 --epochs 50 --no-wandb
python train_topdrop.py --drop-layers 2 --epochs 50 --no-wandb

# 기존 train_drop_layer3_6.py와 같은 구조
python train_topdrop.py --drop-layers 3 6 --epochs 50 --no-wandb

# 기본 모델의 테스트 평가
python test.py --model-dir models/roberta-hate

# 3분류: 최초 한 번 전처리 후 12층 / 1층 학습
python -m preprocessing.data_preprocessing_3class
python train_3class.py --drop-count 0 --epochs 50 --no-wandb
python train_3class.py --drop-count 11 --epochs 50 --no-wandb

# 학습 완료 메시지에 출력된 모델 폴더로 평가
python test_3class.py --model-dir models/<threeclass_run>
```

`--drop-count`는 뒤쪽에서 제거할 **개수(0~11)**, `--drop-layers`는 제거할 **원래 층 번호(1~12)**입니다. 두 인자는 함께 사용할 수 없으며, 중복 번호·전체 12층 제거는 거부합니다. 나머지 층의 가중치·순서를 유지하고 최소 1층을 남깁니다. 기존 `train_drop_layer2.py`·`train_drop_layer6.py`는 각각 `--drop-layers 2`·`--drop-layers 6`으로 대체할 수 있습니다. 3분류도 같은 인자를 지원합니다. 학습 명령에 `--aeda`를 추가하면 epoch마다 새로 증강합니다.
기본 설정은 batch size **32**, learning rate **2e-5**, 최대 길이 **128**, seed **42**입니다. W&B 기록은 `--no-wandb`를 빼면 활성화됩니다.

이진 분류 `train_topdrop.py`의 `--init-mode`로 사전 학습 효과를 비교합니다. 토크나이저는 모두 동일하며, 가져온 가중치도 학습 중 업데이트합니다. 기본 데이터는 Korean Hate Speech의 `korean-hate-speech/preprocessed/`입니다.

| `--init-mode` | 임베딩 초기값 | 인코더 초기값 | 분류기 초기값 |
|---|---|---|---|
| `pretrained` (기본) | 원본 가중치 | 원본 가중치 | 기존 방식: KLUE base에서는 무작위, 로컬 분류 모델이면 저장값 |
| `random` | 무작위 | 무작위 | 무작위 |
| `embeddings-only` | 원본 가중치 | 무작위 | 무작위 |
| `encoder-only` | 무작위 | 원본 가중치 | 무작위 |

```powershell
# 실험 1: 전체 초기화, 12층 / 1층
python train_topdrop.py --init-mode random --drop-count 0 --epochs 50 --model-dir runs/khs_random_12 --output-dir outputs/khs_random_12
python train_topdrop.py --init-mode random --drop-count 11 --epochs 50 --model-dir runs/khs_random_1 --output-dir outputs/khs_random_1

# 실험 2: 임베딩만 사전 학습 적용, 12층 / 1층
python train_topdrop.py --init-mode embeddings-only --drop-count 0 --epochs 50 --model-dir runs/khs_embeddings_only_12 --output-dir outputs/khs_embeddings_only_12
python train_topdrop.py --init-mode embeddings-only --drop-count 11 --epochs 50 --model-dir runs/khs_embeddings_only_1 --output-dir outputs/khs_embeddings_only_1

# 실험 3: 인코더만 사전 학습 적용, 12층 / 1층
python train_topdrop.py --init-mode encoder-only --drop-count 0 --epochs 50 --model-dir runs/khs_encoder_only_12 --output-dir outputs/khs_encoder_only_12
python train_topdrop.py --init-mode encoder-only --drop-count 11 --epochs 50 --model-dir runs/khs_encoder_only_1 --output-dir outputs/khs_encoder_only_1
```

비교 시 `--model-name`은 기본 `klue/roberta-base`를 사용합니다. `random`은 모델 가중치를 읽지 않고 구조 설정만 사용하며, `embeddings-only`는 토큰·위치·타입 임베딩 및 임베딩 LayerNorm 전체를 복사합니다. `encoder-only`는 인코더의 Attention·FFN·LayerNorm 전체를 복사하고 임베딩 전체와 분류기는 초기화합니다. 세 조건 모두 같은 seed로 12층을 구성한 뒤 제거하므로, 분류기 초기값은 같고 `random`과 `embeddings-only`의 인코더 초기값, `random`과 `encoder-only`의 임베딩 초기값도 각각 같습니다. 모든 파라미터는 동결 없이 학습합니다. 초기화 설정은 W&B·`config.json`·`training_metadata.json`·`training_report.md`에 기록하며, 저장 경로를 생략하면 초기화 방식과 시각을 붙입니다. 이전 결과가 있는 폴더는 덮어쓰지 않습니다. 과거 base와 비교할 때는 아래 Early stopping 등 학습 조건도 맞추세요. 무작위 초기화에 최적인 학습률·epoch는 사전 학습 모델과 다를 수 있습니다.

모든 학습 실행 파일에 Early stopping을 기본 적용합니다(K-HATERS 및 기존 개별 층 제거 코드 포함). `--epochs`는 최대 횟수이며 기본 **50**, `--min-epochs`는 최소 **10**, `--early-stopping-patience`는 **5**입니다. 검증 Macro F1이 이전 최고보다 엄격히 높아야 개선이며, 동점은 카운터를 초기화하지 않습니다. 최고가 2 epoch 이후 갱신되지 않으면 10 epoch, 8 epoch 이후 갱신되지 않으면 13 epoch에서 종료하고 최고 가중치를 복원합니다. `--no-early-stopping`으로 끌 수 있고, 10 epoch 미만의 짧은 확인 실행에도 이 인자가 필요합니다. 종료 이유와 실제 완료 epoch는 JSON·MD 보고서에 저장합니다.

`train.py`·`train_topdrop.py`·`train_3class.py`·`train_4class.py`는 기본적으로 매 epoch 학습 데이터 전체 재평가를 생략합니다. 검증 평가·최고 모델 선정·W&B 검증 지표 기록은 유지하며, 재평가로 계산하던 Train F1 등은 기록하지 않습니다. `--train-eval`을 추가하면 재평가를 켜고, `--no-train-eval`을 명시하면 끕니다. K-HATERS도 같은 학습 코드를 사용하므로 동일하게 적용됩니다. 설정은 `training_metadata.json`과 `training_report.md`에도 남깁니다.

3분류 데이터는 `korean-hate-speech/preprocessed_3class/`, 최종 모델은 `models/threeclass_topdrop_<제거 수>_<시각>/`, 체크포인트는 `outputs/threeclass_topdrop_<제거 수>_<시각>/`에 저장합니다. `--model-dir`·`--output-dir`로 지정할 수 있으며 기존 결과가 있는 폴더는 덮어쓰지 않습니다. 전처리 `--seed`는 분할용, 학습 `--seed`는 훈련용입니다. 기본값 42로 전처리하면 기존 base와 문장 분할이 같습니다. 3분류 Macro F1은 이진 Macro F1과 직접 비교하지 않습니다.

층 번호를 지정하면 이진 결과는 `models/drop_layers_06_<시각>/`, 3분류 결과는 `models/threeclass_drop_layers_06_<시각>/`처럼 저장하고 체크포인트는 같은 이름의 `outputs/` 하위에 둡니다. 실제 제거·유지한 원래 층 번호는 `config.json`·`training_metadata.json`·`training_report.md`에 기록합니다. 과거 50 epoch 완주 조건을 재현하려면 `--no-early-stopping`을, 과거 학습 데이터 전체 재평가도 재현하려면 `--train-eval`을 지정합니다.

3분류 로그는 `macro_f1`(클래스별 F1의 단순 평균), `weighted_f1`(클래스 수에 따른 가중 평균), `f1_none`·`f1_offensive`·`f1_hate`를 터미널·W&B·JSON에 구분해 기록합니다. Precision·Recall 평균은 `macro_precision`·`macro_recall`입니다.

K-HATERS 원본 `data/khaters/raw/{train,val,test}.jsonl`은 다음 명령으로 TSV로 변환합니다. `normal`·`offensive`·`L1_hate`·`L2_hate` 네 라벨을 그대로 유지하며, 빈 댓글을 포함한 모든 행과 공식 분할·순서를 보존합니다.

```powershell
python -m preprocessing.data_preprocessing_khaters
```

`data/khaters/fourclass/`에 `train.tsv`·`validation.tsv`·`test.tsv`·`split_metadata.json`을 저장합니다. `text`·`label` 열 이름만 `comments`·`hate`로 바꾸고, 대상·근거 주석은 각 TSV 셀에 JSON으로 보관합니다.

```powershell
# K-HATERS 4분류: 뒤쪽 Encoder 11개 제거, 1층만 남겨 학습
python train_4class.py --drop-count 11 --epochs 50 --model-dir runs/khaters_4class_topdrop_11 --output-dir outputs/khaters_4class_topdrop_11
```

4분류 라벨은 `normal=0`, `offensive=1`, `L1_hate=2`, `L2_hate=3`이며 기본 데이터 경로는 `data/khaters/fourclass/`입니다. `--drop-count 0`이면 12층으로 학습합니다. 원본 파일은 유지하고 학습 시 빈 댓글 1개를 제외하며, 제외 내역·최고 모델의 검증 지표·4×4 혼동행렬·총/epoch별 시간을 JSON·MD로 저장합니다. Early stopping과 학습 데이터 재평가 설정은 기존 학습 코드와 같습니다. Macro F1·Weighted F1·각 클래스 F1을 구분해 기록합니다.

## 실험 결과

Early stopping 도입 전에 동일한 설정으로 50 epoch를 완주한 결과 일부입니다. Macro F1은 **검증 데이터** 기준이며, 총 시간에는 학습 중 평가·체크포인트 저장이 포함됩니다.

| 남은 Encoder | 검증 Macro F1 | 총 학습 시간 |
|---:|---:|---:|
| 12층 | 0.8086 | 30분 07초 |
| 2층 | 0.7699 | 7분 40초 |
| 1층 | 0.7601 | 4분 47초 |

## 폴더와 결과 파일

| 폴더 | 내용 |
|---|---|
| [runs/](runs/) | `base`, `batch_16`, `epochs_25` 등 조건별 기존 실험 기록 |
| [models/](models/) | `roberta-hate`, `topdrop_*`, `drop_layers_*` 등 모델별 실험 기록 |
| [KHS 추가 실험·분석](analysis/khs/README.md) | 깊이·라벨 실험 결과, CKA, 재실행 방법 |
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
| `validation_details.json` | 3·4분류 모델의 클래스별 검증 지표와 혼동행렬 |

CKA 결과는 모델별 `cka_*.csv`(유사도 행렬), `result.json`(상세 결과), `heatmap.*`(그림)과 실행별 `summary.*`, `overview.*`, `manifest.json`(분석 조건)으로 구성됩니다. `cka_values.md`, `cka_adjacent_values.csv`, `cka_at_least_090.*`에는 수치와 0.9 이상 구간을 정리했습니다. `.matplotlib/`는 자동 생성된 폰트 캐시입니다.

시간 비교 폴더의 `measurements.json`은 측정 조건과 원시값, `summary.csv`와 `summary.md`는 비교표입니다.

`tests/`의 파일:

| 파일 | 검증 대상 |
|---|---|
| `test_augmentation.py` | AEDA 원문·라벨 보존과 재현성 |
| `test_epoch_augmentation.py` | epoch별 증강 갱신 |
| `test_cka.py` | CKA 계산과 후보 선정 |
| `test_topdrop.py` | 층 제거, CLI 인자, 모델 저장·재로딩 |
| `test_initialization.py` | 초기화 범위·임베딩 보존·동일 seed 및 1/12층 실제 학습·저장·재로딩 |
| `test_threeclass.py` | 3분류 분할·지표·실제 학습·층 제거·저장·평가 |
| `test_fourclass.py` | 4분류 지표·빈 댓글 제외·1/12층 실제 학습·저장·재로딩·보고서 |
| `test_khaters.py` | K-HATERS 4클래스·모든 행·주석·공식 분할·원본 보존 |
| `test_training_report.py` | 시간 측정과 보고서 생성 |
| `test_train_eval.py` | 학습 데이터 재평가 ON/OFF와 검증 지표 기록 유지 |
| `test_early_stopping.py` | 최소 epoch·동점·patience 및 실제 종료·최고 가중치 복원 |
| `test_drop_layer2.py` | 원래 2층 제거 |
| `test_drop_layer3_6.py` | 원래 3·6층 제거 |
| `test_drop_layer6.py` | 원래 6층 제거 |

`test_drop_layer*.py`도 통합된 `train_topdrop.py`의 층 제거 함수를 검증하므로, Git에서 제외한 예전 개별 학습 스크립트 없이 실행할 수 있습니다.

최고 검증 Macro F1의 가중치를 최종 모델로 저장합니다. **데이터셋과 학습 가중치는 저장소에 포함하지 않습니다.** 평가하려면 로컬에서 학습한 모델 또는 별도로 준비한 가중치가 필요합니다.

## 보조 모듈

직접 실행하지 않고 학습 코드에서 불러옵니다.

| 파일 | 역할 |
|---|---|
| `augmentation.py` | 구두점 삽입 방식의 AEDA 증강 함수 |
| `training_data.py` | epoch마다 AEDA 변형을 갱신하는 학습 데이터셋 |
| `training_report.py` | 학습 시간 측정과 Markdown 보고서 생성 |
| `early_stopping.py` | 검증 Macro F1 기반 최소 epoch·patience 조기 종료 콜백 |
