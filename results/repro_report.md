# 재실행 일치 확인 결과

확인 날짜 2026-12-05. 생성 도구 `src/repro_check.py`.

같은 입력으로 두 번 실행해 산출을 비교한 기록입니다. 두 번째 실행은 조건을 하나 바꿔, `PYTHONHASHSEED` 를 다른 값으로 두고 출력 폴더 경로도 다르게 둡니다.

## 환경

| 항목 | 값 |
| --- | --- |
| python | 3.14.5 |
| numpy | 2.5.0 |
| pandas | 3.0.3 |
| sklearn | 1.9.0 |
| scipy | 1.18.0 |
| matplotlib | 3.11.1 |

## 비교 결과

- check_report_numbers.py 를 두 조건(PYTHONHASHSEED 0/12345, 서로 다른 작업 폴더)으로 돌려 종료 코드 0 와 출력 일치
- 06_report_figures.py 2회 실행 — report_stats.json 415개 항목 일치 (부트스트랩 2,000회·순열검정 2,000회·하위집단·보정곡선 포함)
- 커밋된 results/report_stats.json 과 415개 항목 전부 일치

## 덮지 못한 범위

- 4모델 학습(`02_train_final.py`)은 GPU 로 모델당 1~7시간이고 가중치를 저장소에 올리지 않아 비교 대상이 아닙니다. 학습 당시 torch·transformers 버전 기록도 남아 있지 않습니다.
- 문장 분리(`01_preprocess_kssds.py`)는 KSSDS 가 별도 환경을 요구해 넣지 않습니다.
- 그림 파일(PNG)은 생성 시각이 바이트에 섞여 재실행마다 달라지므로 비교하지 않습니다.
