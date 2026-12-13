# 실험별 실행 스크립트

저장소 어디에서 실행해도 루트로 이동해 `.venv/Scripts/python`으로 학습합니다. 다른 Python을 쓰려면 `PY=python sh scripts/...`처럼 지정합니다. W&B는 끄고 Hugging Face는 오프라인으로 실행합니다. 결과 폴더에 `validation_metrics.json`이 이미 있으면 그 실행은 건너뜁니다. 중간에 실패한 실행은 결과 폴더와 `outputs/ckpt/...`를 지운 뒤 다시 실행합니다. 공통 설정은 `_common.sh`에 있습니다.

| 담당 | 스크립트 | 실험 | 결과 폴더 | 분석 |
|---|---|---|---|---|
| A | `A/base.sh` | 기본 학습, 12층·1층 | `runs/multiseed/khs_init_pretrained_*` | |
| A | `A/exp1_undersampled.sh` | 실험 1: 1:1 언더샘플링 | `runs/khs_label_experiments/undersampled_*` | |
| A | `A/exp2_offensive_or_hate.sh` | 실험 2: offensive를 hate에 합침 | `runs/khs_label_experiments/offensive_or_hate_*` | |
| A | `A/exp3_khaters_binary.sh` | 실험 3: K-HATERS 2분류 | `runs/khaters_base*`, `runs/khaters_topdrop_11*` | |
| A | `A/exp4_multiclass.sh` | 실험 4-1: KHS 3분류, 4-2: K-HATERS 3·4분류 | `runs/multiseed/khs_3class_*`, `runs/khaters_{3,4}class*` | |
| A | `A/exp5_init.sh` | 실험 5: 사전학습 가중치 제거 | `runs/multiseed/khs_init_*`, `runs/khs_{random,embeddings_only,encoder_only}_*` | |
| A | `A/depth_1to12.sh` | 1~11층 깊이별 성능 (12층은 base) | `runs/khs_depth_multiseed/` | |
| A | `A/explore_single_seed.sh` | 중간 보고서의 단일 seed 탐색 | `runs/{base,batch_*,epochs_*,lr*,...}`, `models/topdrop_*` | |
| B | `B/cka_layer_remove.sh` | CKA로 고른 층 제거 (9·6·3층) | `runs/cka_layer_remove/` | |
| 준현 | `junhyun/baseline_original.sh` | 원래 코드 기준, seed 43~46 | `outputs/baseline_original/` | `experiments/eval_baseline.py` |
| 준현 | `junhyun/e01_depth_ce.sh` | E1: 1층 대 12층 (E2·E4·E5·E7 분석에도 씀) | `experiments/runs/` | `analyze_e1.py`, `analyze_e2.py`, `analyze_rest.py e4/e5/e7` |
| 준현 | `junhyun/e03_weighted_oversample.sh` | E3: 가중 CE, 복제 | 〃 | `analyze_rest.py e3` |
| 준현 | `junhyun/e08_undersample.sh` | E8: 1:1 언더샘플링 | 〃 | `analyze_rest.py e8` |
| 준현 | `junhyun/e09_focal.sh` | E9: focal loss | 〃 | `analyze_rest.py e9` |
| 준현 | `junhyun/e10_3class.sh` | E10: 3분류 | 〃 | `analyze_rest.py e10` |
| 준현 | `junhyun/e11_aeda.sh` | E11: AEDA | 〃 | `analyze_rest.py e11` |
| 준현 | `junhyun/e12_undersample_none.sh` | E12: none만 축소 | 〃 | `analyze_rest.py e12` |
| 준현 | `junhyun/e13_pairwise.sh` | E13: 경계별 전용 모델 | 〃 | `analyze_rest.py e13` |
| 준현 | `junhyun/e14_title.sh` | E14: 기사 제목 함께 입력 | 〃 | `analyze_rest.py e14` |
| 준현 | `junhyun/e16_toxic.sh` | E16: hate+offensive 대 none | 〃 | `analyze_prf.py` |

분석 스크립트는 `experiments/`에 있습니다. P/R/F1 표 전체는 `experiments/analyze_prf.py`가 만듭니다.

**알아 둘 점**
- **A의 설정 출처:** A의 스크립트는 각 실행의 `training_metadata.json`에 기록된 설정으로 다시 만들었습니다. 결과 폴더 이름도 기존 결과와 같습니다.
- **K-HATERS 2·3분류 데이터:** `data/khaters/binary`와 `data/khaters/threeclass`를 만드는 코드가 저장소에 없습니다. 저장소에는 4분류 변환 코드만 있습니다.
- **단일 seed 탐색은 근사 재현:** `explore_single_seed.sh`의 실행은 early stopping이 생기기 전 코드와 지금은 지워진 스크립트로 돌렸습니다. 그래서 설정은 같지만 코드가 완전히 같지는 않습니다.
