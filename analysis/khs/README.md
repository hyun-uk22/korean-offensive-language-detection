# KHS 실험 결과 및 분석 코드

## 저장된 결과

| 자료 | 범위 |
|---|---|
| [인코더 깊이 탐색](../../runs/khs_depth_multiseed) | 1~11층 × seed 42·43·44, 33개 실행 |
| [기존 Early stopping 반복 실행](../../runs/multiseed) | 깊이 탐색과 비교하는 12층 기준 모델 3개 및 KHS 초기화·3분류 반복 실행 |
| [데이터 구성 변경](../../runs/khs_label_experiments) | 다수 클래스 다운샘플링과 offensive·hate 병합, 12개 실행 |
| [1~12층 개별 CKA](../cka/khs_depth_multiseed) | seed별·깊이별 히트맵과 수치 CSV |
| [실험용 데이터셋 생성](../../preprocessing/prepare_khs_label_experiments.py) | 원본 분할에서 두 실험용 TSV 생성 |

각 학습 결과 폴더의 `validation_metrics.json`은 최고 체크포인트의 검증 지표이며, `training_metadata.json`에는 학습 설정과 실제 완료 epoch, 최고 체크포인트 선택 epoch가 들어 있다. `training_report.md`는 해당 실행의 요약이다. 신규 깊이·라벨 실험의 보고서는 로컬 실행 폴더에서 복사한 공개용 사본이다.

## 로컬 재현

프로젝트 루트에서 실행한다.

```powershell
python -m preprocessing.prepare_khs_label_experiments
python analysis/khs/analyze_epoch_volatility.py
python analysis/khs/analyze_khs_decision_scores.py
```

데이터셋 생성에는 기존 KHS 이진·3분류 전처리 TSV가 필요하다. 새 실험용 TSV는 `presentation/khs_label_experiments/data/`에 기록한다.

- **Epoch별 변동폭:** [대상 실행 목록](epoch_runs.csv)의 메타데이터를 읽고, 각 메타데이터의 `output_dir` 아래 가장 최근 체크포인트에 있는 `trainer_state.json`을 사용한다. 결과 Markdown과 CSV는 로컬 `presentation/`에 기록한다.
- **판정 점수:** KHS 이진·3분류 검증 TSV와 기존 base 및 다운샘플링 모델의 가중치·토크나이저가 필요하다. 스크립트가 기존 로컬 저장 경로에서 모델을 불러와 `presentation/`에 검증 점수 CSV를 기록한다.

데이터, 모델 가중치, 학습 체크포인트는 로컬 입력이다. 공개 CKA 폴더는 로컬에서 생성한 그림과 수치의 사본이며, `sources.json`은 분석에 사용한 체크포인트 경로를 기록한다.
