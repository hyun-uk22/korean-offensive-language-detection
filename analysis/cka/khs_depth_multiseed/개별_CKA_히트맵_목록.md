# KHS 이진 모델의 개별 실행 CKA 히트맵

## 개별 36개 실행

각 그림은 해당 깊이와 seed의 **단일 체크포인트**에서 계산했다. 같은 검증 문장 837개의 인코더 층별 `[CLS]` 표현을 debiased linear CKA로 비교했다. 1층 모델은 비교할 다른 인코더 층이 없어 자기 유사도 한 칸만 표시된다.

| 깊이 | Seed 42 | Seed 43 | Seed 44 |
|---:|---|---|---|
| 1층 | [PNG](seed42/L01_seed42_within_cka.png) · [CSV](seed42/L01_seed42_within_cka.csv) | [PNG](seed43/L01_seed43_within_cka.png) · [CSV](seed43/L01_seed43_within_cka.csv) | [PNG](seed44/L01_seed44_within_cka.png) · [CSV](seed44/L01_seed44_within_cka.csv) |
| 2층 | [PNG](seed42/L02_seed42_within_cka.png) · [CSV](seed42/L02_seed42_within_cka.csv) | [PNG](seed43/L02_seed43_within_cka.png) · [CSV](seed43/L02_seed43_within_cka.csv) | [PNG](seed44/L02_seed44_within_cka.png) · [CSV](seed44/L02_seed44_within_cka.csv) |
| 3층 | [PNG](seed42/L03_seed42_within_cka.png) · [CSV](seed42/L03_seed42_within_cka.csv) | [PNG](seed43/L03_seed43_within_cka.png) · [CSV](seed43/L03_seed43_within_cka.csv) | [PNG](seed44/L03_seed44_within_cka.png) · [CSV](seed44/L03_seed44_within_cka.csv) |
| 4층 | [PNG](seed42/L04_seed42_within_cka.png) · [CSV](seed42/L04_seed42_within_cka.csv) | [PNG](seed43/L04_seed43_within_cka.png) · [CSV](seed43/L04_seed43_within_cka.csv) | [PNG](seed44/L04_seed44_within_cka.png) · [CSV](seed44/L04_seed44_within_cka.csv) |
| 5층 | [PNG](seed42/L05_seed42_within_cka.png) · [CSV](seed42/L05_seed42_within_cka.csv) | [PNG](seed43/L05_seed43_within_cka.png) · [CSV](seed43/L05_seed43_within_cka.csv) | [PNG](seed44/L05_seed44_within_cka.png) · [CSV](seed44/L05_seed44_within_cka.csv) |
| 6층 | [PNG](seed42/L06_seed42_within_cka.png) · [CSV](seed42/L06_seed42_within_cka.csv) | [PNG](seed43/L06_seed43_within_cka.png) · [CSV](seed43/L06_seed43_within_cka.csv) | [PNG](seed44/L06_seed44_within_cka.png) · [CSV](seed44/L06_seed44_within_cka.csv) |
| 7층 | [PNG](seed42/L07_seed42_within_cka.png) · [CSV](seed42/L07_seed42_within_cka.csv) | [PNG](seed43/L07_seed43_within_cka.png) · [CSV](seed43/L07_seed43_within_cka.csv) | [PNG](seed44/L07_seed44_within_cka.png) · [CSV](seed44/L07_seed44_within_cka.csv) |
| 8층 | [PNG](seed42/L08_seed42_within_cka.png) · [CSV](seed42/L08_seed42_within_cka.csv) | [PNG](seed43/L08_seed43_within_cka.png) · [CSV](seed43/L08_seed43_within_cka.csv) | [PNG](seed44/L08_seed44_within_cka.png) · [CSV](seed44/L08_seed44_within_cka.csv) |
| 9층 | [PNG](seed42/L09_seed42_within_cka.png) · [CSV](seed42/L09_seed42_within_cka.csv) | [PNG](seed43/L09_seed43_within_cka.png) · [CSV](seed43/L09_seed43_within_cka.csv) | [PNG](seed44/L09_seed44_within_cka.png) · [CSV](seed44/L09_seed44_within_cka.csv) |
| 10층 | [PNG](seed42/L10_seed42_within_cka.png) · [CSV](seed42/L10_seed42_within_cka.csv) | [PNG](seed43/L10_seed43_within_cka.png) · [CSV](seed43/L10_seed43_within_cka.csv) | [PNG](seed44/L10_seed44_within_cka.png) · [CSV](seed44/L10_seed44_within_cka.csv) |
| 11층 | [PNG](seed42/L11_seed42_within_cka.png) · [CSV](seed42/L11_seed42_within_cka.csv) | [PNG](seed43/L11_seed43_within_cka.png) · [CSV](seed43/L11_seed43_within_cka.csv) | [PNG](seed44/L11_seed44_within_cka.png) · [CSV](seed44/L11_seed44_within_cka.csv) |
| 12층 | [PNG](seed42/L12_seed42_within_cka.png) · [CSV](seed42/L12_seed42_within_cka.csv) | [PNG](seed43/L12_seed43_within_cka.png) · [CSV](seed43/L12_seed43_within_cka.csv) | [PNG](seed44/L12_seed44_within_cka.png) · [CSV](seed44/L12_seed44_within_cka.csv) |

## Seed별 보기

첫 열의 모음은 각 실행의 지도를 배치한 그림이다. 두 번째 그림은 같은 seed로 학습한 서로 다른 깊이의 **마지막 인코더 층** 표현을 비교한다.

| Seed | 1~12층 모델 내부 CKA 모음 | 모델 간 마지막 층 CKA |
|---:|---|---|
| 42 | [PNG](seed42/within_depth_cka.png) | [PNG](seed42/cross_depth_final_cls_cka.png) · [CSV](seed42/cross_depth_final_cls_cka.csv) |
| 43 | [PNG](seed43/within_depth_cka.png) | [PNG](seed43/cross_depth_final_cls_cka.png) · [CSV](seed43/cross_depth_final_cls_cka.csv) |
| 44 | [PNG](seed44/within_depth_cka.png) | [PNG](seed44/cross_depth_final_cls_cka.png) · [CSV](seed44/cross_depth_final_cls_cka.csv) |

[원본 체크포인트 목록](sources.json) · [분석 자료 및 로컬 입력 안내](../../khs/README.md)
