# RAG 통합 시스템 구현 및 정량 평가

사내 규정 챗봇, 고객 활동 로그 기반 상품 추천, RAGAS 정량 평가를 하나의 FastAPI 서비스로 만들었습니다.  
기능별 상세 설명과 실행 결과는 도메인별 README에 있습니다.

| 영역           | 내용                                                                      | 상세                                 |
| -------------- | ------------------------------------------------------------------------- | ------------------------------------ |
| 공통 인프라    | LLM · 임베딩 · 벡터스토어 팩토리, `APIResponse[T]`, 예외 처리기, lifespan |                                      |
| 사내 규정 챗봇 | 청킹 비교, SHA-256 증분 인덱싱, 부서 필터 + 출처 표기 답변                | [👾README](src/chatbot/README.md)    |
| 고객 상품 추천 | 1,000건 배치 적재, BM25 + 벡터 가중 RRF, 질의 변환 + LLM 리랭킹           | [🛒README](src/recommend/README.md)  |
| RAGAS 정량평가 | Golden QA, 4대 지표, 실패 진단, 회귀 검증                                 | [🧪README](src/evaluation/README.md) |

<br>

> **개발환경**
>
> - Python 3.13 · uv · FastAPI · LangChain · PGVector(langchain-postgres, Neon) · rank_bm25 · RAGAS 0.4 · LLM(gpt-6-luna)
> - `LangchainLLMWrapper` + `Dataset` + `evaluate()` 대신 `@experiment`, `llm_factory`, `ragas.metrics.collections` 사용

<br>

## 폴더 구조

```text
src/
├─ main.py            # lifespan, 라우터 등록
├─ shared/core/       # 설정, 로거, 팩토리, APIResponse, 예외 처리
├─ chatbot/           # 사내 규정 챗봇
├─ recommend/         # 상품 추천
├─ evaluation/        # RAGAS 평가
├─ extras/            # 추가 예제 5개 적용·확장
└─ data/              # 샘플 문서, 상품 카탈로그, 평가셋
docs/
├─ images/            # README용 캡처
├─ rag-evaluation-report.md  # 실험 보고서
└─ run-logs.txt       # 서버 실행 로그
```

<br>

## 실행 방법

1. 의존성 설치

   ```powershell
   uv sync
   ```

2. `.env.example`을 `.env`로 복사하고 값을 채웁니다.
3. 서버 실행

   ```powershell
   cd src
   uv run uvicorn main:app
   ```

4. `http://127.0.0.1:8000/docs`(Swagger)에서 호출합니다.  
   추천과 평가는 `/v1/recommend/catalog/sync`로 상품을 먼저 적재해야 합니다.

<br>

## 공통 인프라

서버를 시작하면 lifespan이 샘플 데이터 파일과 PGVector 컬렉션을 준비합니다.  
모든 응답은 `APIResponse` 형식(`success`, `code`, `message`, `errors`, `data`, `responded_at`)이고,  
비즈니스 예외, 422 검증 실패(필드별 에러), 예상하지 못한 500을 각각 전역 핸들러가 같은 형식으로 돌려줍니다.

**서버 시작 로그**

![서버 시작 로그](docs/images/server-start-log.png)

<details>
<summary>422 검증 실패 응답 (<code>small_chunk_size</code>가 너무 작은 경우)</summary>
<br>
<a href="docs/images/chunks-preview-422.png"><img src="docs/images/chunks-preview-422.png" alt="422 응답" width="440"></a>

</details>

<br>

## 사내 규정 챗봇

문서를 청킹하고 SHA-256 해시로 바뀐 부분만 다시 적재하며 필터로 검색한 근거 안에서만 출처를 붙여 답합니다.  
근거가 없으면 지어내지 않고 모른다고 답합니다.

<details>
<summary>Swagger (청킹 미리보기 / 증분 인덱싱 1·2차 / 근거 있는 답변 / 근거 없는 답변)</summary>

<br>

| 청킹 미리보기                                                                      |     |
| ---------------------------------------------------------------------------------- | --- |
| [![청킹 미리보기](docs/images/chunks-preview.png)](docs/images/chunks-preview.png) |     |

| 1차 인덱싱                                                            | 2차 인덱싱: 바뀐 부분 없어 스킵                                                            |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [![1차 인덱싱](docs/images/index-1st.png)](docs/images/index-1st.png) | [![2차 인덱싱: 바뀐 부분 없어 스킵](docs/images/index-2nd.png)](docs/images/index-2nd.png) |

| 근거 있는 답변                                                            | 근거 없는 답변                                                                  |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| [![근거 있는 답변](docs/images/ask-found.png)](docs/images/ask-found.png) | [![근거 없는 답변](docs/images/ask-notfound.png)](docs/images/ask-notfound.png) |

</details>

<br>

## 고객 상품 추천

상품 1,000건을 100건씩 배치로 적재하고(재호출하면 모두 스킵)  
모델코드에 강한 BM25와 의미에 강한 벡터 검색을 가중 RRF로 합친 뒤, 활동 로그로 질의를 바꾸고 LLM으로 리랭킹합니다.

<details>
<summary>Swagger (1 · 2차 적재 / 하이브리드 검색 / 개인화 추천)</summary>

<br>

| 1차 적재                                                                          | 2차 적재: 전부 스킵                                                                          |
| --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| [![1차 적재](docs/images/catalog-sync-1st.png)](docs/images/catalog-sync-1st.png) | [![2차 적재: 전부 스킵](docs/images/catalog-sync-2nd.png)](docs/images/catalog-sync-2nd.png) |

| 하이브리드 검색: 모델코드 1위                                                                    | 개인화 추천                                                                  |
| ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| [![하이브리드 검색: 모델코드 1위](docs/images/hybrid-search.png)](docs/images/hybrid-search.png) | [![개인화 추천](docs/images/personalized.png)](docs/images/personalized.png) |

</details>

<br>

## RAGAS 정량평가

`vector_only`(baseline)와 `hybrid_rerank`(improved)를 같은 평가셋 6문항, 같은 4대 지표(`context_precision`, `context_recall`, `faithfulness`, `answer_relevancy`)로 비교합니다.

<details>
<summary>Swagger (회귀 비교)</summary>
<br>
<a href="docs/images/regression.png"><img src="docs/images/regression.png" alt="회귀 비교" width="720"></a>

</details>

<br>

## 실행 로그

영상 대신 서버 실행 로그를 텍스트로 첨부합니다.

- [docs/run-logs.txt](docs/run-logs.txt)

<br>

## 추가 예제

관련 의존성을 `src/extras/`에 따로 두어 필수 코드(`shared`, `chatbot`, `recommend`, `evaluation`)는 이 라이브러리들을 import하지 않습니다. 그래서 이 폴더가 깨져도 서버와 평가는 그대로 돌아갑니다.

| 예제                                                        | 하는 일                                                    |
| ----------------------------------------------------------- | ---------------------------------------------------------- |
| [langfuse_tracing.py](src/extras/langfuse_tracing.py)       | 질의 변환 · 검색 · 리랭킹 호출을 Langfuse로 추적           |
| [langgraph_recommend.py](src/extras/langgraph_recommend.py) | 후보가 적으면 예산을 30%씩 풀어 최대 2번 재검색하는 그래프 |
| [dspy_rewriter.py](src/extras/dspy_rewriter.py)             | 질의 변환을 DSPy로 선언하고 `BootstrapFewShot`으로 최적화  |
| [fastmcp_server.py](src/extras/fastmcp_server.py)           | 검색 · 추천을 MCP 툴 2개로 노출                            |
| [mem0_memory.py](src/extras/mem0_memory.py)                 | 대화에서 사용자별 선호를 뽑아 저장 · 검색                  |

기본 `uv sync`에는 이 그룹이 들어 있지 않습니다. 실행은 `extras` 의존성 그룹을 설치한 뒤 `src`에서 합니다.

```powershell
uv sync --group extras
cd src
$env:PYTHONPATH = "."
uv run --group extras python extras/dspy_rewriter.py
```

자세한 측정과 한계는 [보고서 부록](docs/rag-evaluation-report.md#부록-추가-실험-extras)에 있습니다.  
Mem0는 로컬 저장 폴더(`src/extras/.mem0_qdrant/`)를 만들며 `.gitignore`에 제외돼 있습니다.

<br>

## 아쉬운 점

- 평가셋이 적어 정량 결과의 근거가 약합니다. 하이브리드가 모델코드 질문에 강하다는 것은 확인했지만 설명형 질문에서는 벡터 검색만으로도 비슷합니다.

- 모델코드 질문에서 하이브리드가 정답을 놓치던 원인(RRF가 두 검색기에 모두 나온 문서를 유리하게 합치는 방식과 질의 변환)은 BM25 가중치 조정으로 해소했지만, 쉬운 설명형 질문에서는 차이가 없었고 일상 표현으로 묻는 어려운 질문에서는 최종 추천 정밀도가 더 낮았습니다.

- OpenAI 비동기 클라이언트를 직접 닫지 않으면 가비지 컬렉션 시점에 닫힌 이벤트 루프에서 클라이언트가 정리되는 상황으로 인해 오류가 발생합니다.

- LLM 채점과 리랭킹, 그리고 `regression_passed`는 실행마다 달라질 수 있습니다.

- 한국어 BM25는 공백 기준 토큰화라 조사가 붙은 질의에 약합니다. 형태소 분석기(kiwi)는 4개 질의로 사전 측정을 시도했지만, Golden QA 정답 순위가 뚜렷하게 나아지지 않았고 색인 시간이 0.2초에서 약 24초로 120배가 되는 현상이 있어 실제 도입하지는 않았습니다.
