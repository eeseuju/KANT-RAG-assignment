# RAGAS 정량 평가와 회귀 검증 (`/v1/evaluations`)

추천 시스템의 두 파이프라인을 **같은 평가셋, 같은 지표**로 채점하고 비교합니다.

- **Baseline `vector_only`**: 질문을 그대로 벡터 검색하고, 검색된 문맥만 보고 LLM이 답합니다.
- **Improved `hybrid_rerank`**: 활동 로그 기반 질의 변환 → BM25 + 벡터 가중 RRF → 필터 → LLM 리랭킹 (`recommend/pipeline.py`의 `run_personalized_pipeline`)

채점은 RAGAS 4대 지표(`context_precision`, `context_recall`, `faithfulness`, `answer_relevancy`)를 LLM이 매기는 방식(LLM-as-a-Judge)으로 합니다. 점수 범위는 0–1입니다.

## 실행 방법

`.env`에 `OPENAI_API_KEY`, `DATABASE_URL`을 설정하고, 상품 카탈로그를 먼저 적재(`/v1/recommend/catalog/sync`)한 뒤 `src` 폴더에서 서버를 띄웁니다.

```powershell
cd src
uv run uvicorn main:app
```

`http://127.0.0.1:8000/docs`에서 **평가셋 조회 → 단일 평가(`/run`) → 회귀 비교(`/regression`)** 순서로 호출합니다.  
LLM 호출이 많아 `/run`은 모드당 약 45–90초, `/regression`은 약 3분 걸립니다.

## 파일 구성

| 파일                    | 역할                                                                            |
| ----------------------- | ------------------------------------------------------------------------------- |
| `schemas.py`            | 평가 문항 `EvalQAItem`, 요청 `RunEvaluationRequest`, `RegressionCompareRequest` |
| `dataset_builder.py`    | 평가셋 로드, 모드별 파이프라인을 돌려 문항마다 `contexts`/`answer` 수집         |
| `metrics_runner.py`     | RAGAS 4대 지표 채점 (`@experiment`, 동시 채점 최대 4문항, NaN은 해당 문항 제외) |
| `failure_analyzer.py`   | 점수가 기준 미만인 지표에 실패 유형과 처방 부여                                 |
| `regression_service.py` | 평균 집계, 두 모드 비교, 통과 판정                                              |
| `router.py`             | API 3개                                                                         |

## API

| 메서드 | 경로                         | 설명                                                                            |
| ------ | ---------------------------- | ------------------------------------------------------------------------------- |
| GET    | `/v1/evaluations/dataset`    | Golden QA 평가셋 조회                                                           |
| POST   | `/v1/evaluations/run`        | 파이프라인 하나를 4대 지표로 채점하고 문항별 실패 진단                          |
| POST   | `/v1/evaluations/regression` | `vector_only` 대 `hybrid_rerank` 비교, `improvement_delta`, `regression_passed` |

## 평가셋

문항 6개(`exact_keyword` 4, `single_hop` 1, `multi_hop` 1)이고 정답은 모두 `korean_products.json`에서 가져왔습니다.

![평가셋 조회](../../docs/images/dataset.png)

**평가셋 구성 보완**

- 처음 3문항(QA-001–003)은 설명형 질문이 많았는데, 이 3문항만으로는 두 방식의 검색 지표 차이가 거의 없었습니다. (6번씩 측정한 평균 기준 precision +0.03, recall +0.00) 하이브리드는 모델코드 같은 정확한 키워드에 강하게 설계됐는데 모델코드 질문이 1개뿐이었기 때문입니다.
- 그래서 **모델코드 질문 3개(QA-004–006)를 추가**했습니다. 하이브리드가 유리한 문항을 일부러 더한 것이므로, 아래 결과는 이 구성에 맞춘 비교임을 감안해서 읽어야 합니다.

## 실패 진단

문항별로 점수가 `failure_threshold`(기본 0.7) **미만**인 지표에 실패 유형과 처방을 붙입니다.

| 낮은 지표           | 실패 유형           | 처방                                               |
| ------------------- | ------------------- | -------------------------------------------------- |
| `context_recall`    | `RETRIEVAL_FAILURE` | BM25 가중치 상향, 카테고리·예산 Pre-filtering 점검 |
| `context_precision` | `RANKING_FAILURE`   | 후보를 넉넉히 가져온 뒤 2단계 리랭킹               |
| `faithfulness`      | `HALLUCINATION`     | 프롬프트의 근거 제한과 출력 스키마 강화            |
| `answer_relevancy`  | `RELEVANCE_FAILURE` | 답변 프롬프트 수정                                 |

## 실행 결과

### 단일 평가 — `/v1/evaluations/run`

`vector_only`의 이 실행 평균은 precision 0.58, recall 0.51, faithfulness 0.93, relevancy 0.47입니다.  
문항마다 `diagnosis`가 붙고, 실패가 없으면 빈 목록입니다.

![vector_only 평가](../../docs/images/run-vector-only.png)

`hybrid_rerank`의 이 실행 평균은 precision 1.00, recall 0.85, faithfulness 0.93, relevancy 0.51입니다.  
파이프라인의 BM25 가중치를 0.9로 올린 뒤의 실행입니다. 올리기 전에는 같은 방식의 실행에서 recall이 0.55–0.64 근처였습니다.

![hybrid_rerank 평가](../../docs/images/run-hybrid-rerank.png)

두 번의 `/run`은 서로 다른 시점의 실행이라 `/regression` 결과와 값이 다릅니다. 같은 입력도 채점할 때마다 점수가 달라지기 때문입니다.

### 회귀 비교 — `/v1/evaluations/regression`

**통과 규칙**: 검색 지표(`context_precision`, `context_recall`)는 **둘 다 올라야** 하고, 생성 지표(`faithfulness`, `answer_relevancy`)는 baseline보다 **허용 오차(0.25) 이내로만** 떨어져도 통과입니다. 두 모드가 같은 문항을 모두 채점했을 때(`comparable: true`)만 비교합니다.

파이프라인의 BM25 가중치를 0.9로 조정한 뒤 `/regression`을 3번 호출했고, **3번 모두 `regression_passed: true`**였습니다.  
아래 캡처는 그 첫 번째 호출입니다. (precision +0.42, recall +0.35, faithfulness -0.06, relevancy -0.05)

![회귀 비교: 통과](../../docs/images/regression.png)

| 호출 (U16 반영 후) | precision 차이 | recall 차이 | faithfulness 차이 | relevancy 차이 | `regression_passed` |
| ------------------ | -------------- | ----------- | ----------------- | -------------- | ------------------- |
| 1 (위 캡처)        | +0.4167        | +0.3524     | -0.0559           | -0.0535        | true                |
| 2                  | +0.4445        | +0.3326     | -0.0408           | +0.0332        | true                |
| 3                  | +0.4445        | +0.3167     | +0.0243           | +0.1829        | true                |

2, 3번 호출의 평균 점수는 `hybrid_rerank`가 precision 1.00(두 번 모두), recall 0.84/0.82, faithfulness 0.85/0.93, relevancy 0.52/0.57이고, `vector_only`는 precision 0.56, recall 0.51/0.50, faithfulness 0.89/0.90, relevancy 0.48/0.38입니다.

**파이프라인의 BM25 가중치 수정 전의 같은 `/regression` 호출 3번은 통과 1번, 실패 2번**이었습니다.

| 호출 (수정 전) | precision 차이 | recall 차이 | faithfulness 차이 | relevancy 차이 | `regression_passed`             |
| -------------- | -------------- | ----------- | ----------------- | -------------- | ------------------------------- |
| 1              | +0.250         | +0.218      | -0.008            | +0.067         | true                            |
| 2              | +0.167         | **-0.033**  | -0.159            | +0.129         | **false**                       |
| 3              | +0.111         | +0.033      | **-0.291**        | -0.073         | **false** (허용 오차 0.25 초과) |

반복 측정한 평균은 다음과 같습니다. (6문항 평균, 수정 전 `hybrid_rerank` 5번 대 수정 후 3번, 임시 복사본에서 같은 방식으로 측정)

| 지표                | `vector_only` | `hybrid_rerank` 수정 전 | `hybrid_rerank` 수정 후 |
| ------------------- | ------------- | ----------------------- | ----------------------- |
| `context_precision` | 0.56          | 0.77                    | **1.00**                |
| `context_recall`    | 0.50          | 0.64                    | **0.89**                |
| `faithfulness`      | 0.90          | 0.79                    | 0.85                    |
| `answer_relevancy`  | 0.47          | 0.51                    | 0.51                    |

### 문항 유형별로 보면

`regression_passed` 한 줄보다 문항별 결과가 더 많은 걸 보여 줍니다. (3문항 평가셋에서 이미 확인한 것과 6문항 실행들의 관찰입니다.)

- **모델코드 질문(QA-004, QA-005)에서 차이가 가장 컸습니다.**
  - `vector_only`는 일련번호만 넣은 질문에서 정답 상품을 거의 찾지 못했고(재현율 0.0), 하이브리드는 BM25 덕분에 찾았습니다.
  - 검색만 따로 시험했을 때도 일련번호 질문 20건 중 벡터 0건, 하이브리드 20건이 상위 3개 안에 정답을 넣었습니다. (전체 모델코드 질문은 벡터 2건, 하이브리드 16건)

- **설명형 질문(QA-001–003)은 `vector_only`도 비교적 잘 풉니다.** 하이브리드의 이점은 질문 유형에 따라 크게 달라집니다.

- **BM25 가중치 수정 전, QA-006(외장SSD `MU-PG2T0B-KR0575`)은 하이브리드가 더 좋지 않았습니다.**
  - 4번 모두 `vector_only`는 정답을 찾았고(recall 1.0), 하이브리드는 찾지 못했습니다(precision 0.0).
  - QA-004는 4번 중 1번 놓쳤고 그 한 번이 평균 recall을 약 0.17 깎았습니다.
  - 원인은 두 가지가 겹친 것이었습니다.
    - ① **RRF가 "두 검색기에 모두 나온 문서"를 유리하게 합니다.** 정답은 BM25 1위인데 벡터 검색 쪽에는 없어서 점수가 낮고, 두 검색기에 모두 걸린 문서 9개가 후보를 채우면 정답이 후보에서 밀려납니다. (BM25 단독 검색에서는 두 문항 모두 정답이 1위였습니다.
    - ② **그렇게 되는 조건을 질의 변환이 만듭니다.** QA-004는 LLM이 키워드 질의에 `마우스`를 덧붙인 실행에서만(4번 중 2번) 정답이 후보에서 빠졌고 `KR0460`만 남긴 실행에서는 1위로 골랐습니다. QA-006은 변환된 의미 질의(`외장 SSD 상품의 가격과 …`)에서 모델코드가 사라져 벡터 순위가 84위였고 같은 라인업의 비슷한 상품이 후보를 채웠습니다. 원본 질문을 그대로 쓰는 `vector_only`는 모델코드가 질의에 남아 있어서 맞혔습니다.
  - **BM25 가중치를 0.9로 올린 뒤에는** 2, 3번 호출과 `/run` 모두에서 QA-004–006의 `RETRIEVAL_FAILURE`와 `RANKING_FAILURE` 진단이 나오지 않았고 QA-006의 recall이 1.0이었습니다. 다만 이 변경이 설명형 질문이 많은 환경에 미치는 영향은 확인하지 못했습니다.

- **설명형 질문 QA-002, QA-003은 BM25 가중치 수정 이후에도 `RETRIEVAL_FAILURE`(recall 0.7 안팎)가 남습니다.**
  - 정답 상품이 둘인데 최종 추천이 3개이고 리랭커가 조건에 맞는 것만 고르기 때문으로 보이며, 직접 확인하지는 못했습니다.

> 측정 이력과 원인 추적, 수정안 시험의 전체 기록은 [실험 보고서](../../docs/rag-evaluation-report.md)에 있습니다.

## 한계 관찰

- **평가셋이 6문항뿐입니다.** 한 문항의 점수 변화가 평균을 크게 움직이고, 같은 코드의 `regression_passed`도 실행마다 달라질 수 있습니다.

- **평가셋 일부는 하이브리드에 유리하게 골랐습니다.** 위 "평가셋 구성" 참고. 설명형 질문만 있는 평가셋이라면 개선폭은 훨씬 작게 나옵니다.

- **통과 기준의 허용 오차 0.25는 측정한 데이터에 맞춰 정한 값**입니다. 처음에는 "모든 지표 개선"으로 하려 했지만 같은 데이터에서 통과율이 22%였습니다. 허용 오차는 생성 지표의 실행 간 흔들림(처음 측정한 faithfulness 최대-최소 약 0.21)을 덮도록 잡았는데, 이후 실제 `/regression` 호출에서 faithfulness 차이가 -0.29까지 나와 **이 값이 흔들림을 충분히 덮지 못했습니다.** 값을 더 키우면 기준이 결과에 맞춰지는 것이라 키우지 않았습니다. BM25 가중치 수정 후 3번에서는 faithfulness 하락이 가장 큰 경우에도 -0.056이었지만 표본이 3번뿐입니다.

- **faithfulness 하락의 큰 부분은 "추천 상품 없음" 답변 때문이었습니다.** 허용 오차를 벗어난 실행(-0.29)에서 하이브리드는 QA-004와 QA-006에 후보가 비어 `조건에 맞는 추천 상품이 없습니다.`라고 답했고 두 문항의 faithfulness가 0.0이었습니다. 같은 문항에서 `vector_only`는 "문맥에 없다"는 답으로 0.67–1.0을 받았습니다. 나머지 문항은 `hybrid_rerank`가 0.78–0.96이었습니다. 결국 이 하락은 위 검색 누락의 결과이고 활동 로그 문장이 근거 없다고 깎인 효과는 이 실행에서는 주된 원인이 아니었습니다. (그 가설은 문맥에 활동 로그를 넣어 시험했을 때 0.83에서 0.86으로 흔들림 안의 변화에 그쳤습니다.) BM25 가중치 수정 후에는 이런 "추천 상품 없음" 답변이 관찰되지 않았고 faithfulness가 0.85–0.93이 됐습니다.

- **`answer_relevancy`는 이 설정에서 0.7을 넘기기 어렵습니다.** 평균이 0.45–0.52라서 실패 기준 0.7로는 거의 모든 문항이 `RELEVANCE_FAILURE`로 진단됩니다. 진단 오류가 아니라 이 지표의 점수대가 낮은 것이고 이 지표의 점수만으로는 두 방식을 가르기 어렵습니다. 하이브리드의 `answer`는 질문에 대한 직접 답이 아니라 "추천 상품 목록 + 사유" 형태인 점도 영향을 줄 수 있겠지만 실제로 확인하지는 못했습니다. (3문항 평가셋에서 사유를 빼 보면 오히려 낮아졌습니다: 0.56 → 0.48)

- RAGAS의 익명 사용 통계 전송은 `RAGAS_DO_NOT_TRACK=true`로 꺼 두었습니다.
