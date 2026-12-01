# 학습 완료 모델의 층별 CKA 분석

- 입력: `D:\project\hate_detection\korean-hate-speech\preprocessed\validation.tsv`; 동일한 32개 문장
- 토큰화 최대 길이: 128; 모델 실행: `cuda`
- 표현: 각 Encoder 층의 첫 번째 [CLS] 벡터. 임베딩과 분류 헤드는 CKA에서 제외.
- 층 번호는 1부터 시작하며, 모든 모델을 eval 모드에서 재학습 없이 분석.
- 원본 모델 폴더의 모든 파일은 분석 전후 SHA-256 일치 확인. 가중치 변경·저장·층 제거 없음.

## 모델별 제거 후보

후보 순위는 전체·False 문장·True 문장 각각에서 계산한 인접 층 debiased CKA의 최솟값을 기준으로 한다.
예를 들어 L11 후보는 H10과 H11이 유사하므로 L11의 변환을 생략해 볼 수 있다는 가설이다.
이는 이 분석의 보수적인 후보 선정 규칙이며, 논문이 보장한 제거 기준이나 예상 F1이 아니다.
L1의 입력 [CLS] 임베딩은 문장 간 일정하므로 인접 CLS CKA로 L1 중요도를 평가하지 않는다.

| 모델 | 검증 Macro F1 | True Recall | 예측 False / True | 후보 1~3 (점수) | 상태 |
|---|---:|---:|---:|---|---|
| base | 0.927273 | 0.900000 | 22 / 10 | L6 (0.9681), L4 (0.9641), L7 (0.9630) | 정상 분석 |

## 여러 모델에서 반복된 후보

정상 분석 모델 1개에서 각 상위 3개 후보의 등장 횟수다. 모델들은 독립적인 seed 반복실험이 아니므로 통계적 신뢰도로 해석하지 않는다.

| 제거 후보 층 | 상위 3개에 포함된 모델 수 |
|---|---:|
| L6 | 1 / 1 |
| L4 | 1 / 1 |
| L7 | 1 / 1 |

## 해석과 다음 검증

- 높은 CKA는 표현 중복의 근거이며, 제거해도 분류 성능이 유지된다는 증명은 아니다.
- 전체 CKA가 높아도 클래스 간 두 군집만 비슷한 것일 수 있어 클래스별 CKA도 함께 계산했다.
- 일반 linear CKA와 U-centered HSIC 기반 debiased CKA를 모두 저장했다. 후자도 완전히 불편인 비율 추정량은 아니며 음수가 가능하다.
- 중심화 전 대비 중심화 후 에너지 비율이 1e-10 이하인 거의 상수 표현은 CKA를 정의하지 않고 NA/null로 저장했다.
- 단일 클래스만 예측하는 모델은 표현 유사도가 높아도 성공적인 압축 근거로 쓰지 않는다.
- 후보 여러 개를 한꺼번에 제거하지 말고, 모델별 후보를 한 층씩 제거한 뒤 검증 Macro F1과 True Recall을 재평가해야 한다.
- 기존 분류기는 원래 마지막 층에 맞춰 학습되었으므로 특히 상위 층 제거 후 성능을 확인하고, 필요하면 재미세조정한다.
- 이번 결과는 검증 데이터에 한정된다. 테스트 데이터는 읽지 않았으며 최종 설정 선택 후 평가에 사용한다.
- 모델 간 같은 층의 CKA를 계산한 것이 아니라, 각 모델 내부의 층 간 CKA를 비교한 결과다.

## 결과 파일

- `overview.png`, `overview.svg`: 모든 모델의 전체 문장 debiased CKA
- `<모델>/heatmap.png`, `heatmap.svg`: 일반/보정 CKA 히트맵
- `<모델>/cka_<all|false|true>_<biased|debiased>.csv`: 클래스별 전체 수치
- `<모델>/result.json`: 지표, CKA 행렬, 에너지 비율, 전체 후보 순위
- `manifest.json`: 입력 해시, 설정, 버전, 분석 전후 모델 파일 해시
- `summary.csv`: 모델별 후보 요약

## 참고

- [CKA 원 논문](https://arxiv.org/abs/1905.00414)
- [저자 제공 CKA 수식·참조 구현](https://colab.research.google.com/github/google-research/google-research/blob/master/representation_similarity/Demo.ipynb)
- [미세조정된 Transformer의 층별 표현 유사도](https://aclanthology.org/2021.blackboxnlp-1.42/)
