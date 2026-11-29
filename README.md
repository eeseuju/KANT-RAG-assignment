# KANT RAG 통합 시스템 구축 및 정량 평가

사내 규정 챗봇, 고객 활동 로그 기반 상품 추천, RAGAS 정량 평가를 하나의 FastAPI 서비스로 만들었습니다. 기능별 상세 설명과 실행 결과는 도메인별 README에 있습니다.

| 영역           | 내용                                                                  | 상세                                                 |
| -------------- | --------------------------------------------------------------------- | ---------------------------------------------------- |
| 공통 인프라    | LLM·임베딩·벡터스토어 팩토리, `APIResponse[T]`, 예외 처리기, lifespan | 아래                                                 |
| 사내 규정 챗봇 | 청킹 비교, SHA-256 증분 인덱싱, 부서 필터 + 출처 표기 답변            | [src/chatbot/README.md](src/chatbot/README.md)       |
| 상품 추천      | 1,000건 배치 적재, BM25 + 벡터 가중 RRF, 질의 변환 + LLM 리랭킹       | [src/recommend/README.md](src/recommend/README.md)   |
| RAGAS 평가     | Golden QA, 4대 지표, 실패 진단, 회귀 검증                             | [src/evaluation/README.md](src/evaluation/README.md) |

## 발제와 다르게 진행한 내용

- **LLM은 `gpt-6-luna`를 사용했습니다.** 과제 문구의 모델명은 이 환경에서 맞지 않았습니다.
- **RAGAS는 신형 API로 구현했습니다.** 과제 문구의 `LangchainLLMWrapper` + HuggingFace `Dataset` + `evaluate()` 대신 `@experiment`, `llm_factory`, `ragas.metrics.collections`를 썼습니다. 구형 방식도 설치된 버전(ragas 0.4.4)에서 import는 되지만, 신형 구조를 직접 써 보려고 선택했습니다. 구형 `evaluate()` 경로의 vertexai 참조 에러 방지 패치는 신형 경로에서 필요하지 않아 넣지 않았습니다.
- **평가 문항 3개(QA-004~006)를 추가했습니다.** 하이브리드 검색이 강한 모델코드 질문을 시험하려고 더한 것이고, 이 때문에 비교 결과가 하이브리드에 유리하게 나올 수 있습니다. 자세한 내용은 [평가 README](src/evaluation/README.md)에 있습니다.

## 기술 스택

Python 3.13, uv, FastAPI, LangChain, PGVector(`langchain-postgres`, Neon), `rank_bm25`, RAGAS 0.4

## 실행 방법

1. 의존성 설치
   ```powershell
   uv sync
   ```
2. `.env.example`을 `.env`로 복사하고 값을 채웁니다. (`OPENAI_API_KEY`, `DATABASE_URL`은 직접 입력합니다. `.env`는 저장소에 올라가지 않습니다.)
3. 서버 실행
   ```powershell
   cd src
   uv run uvicorn main:app
   ```
4. `http://127.0.0.1:8000/docs`(Swagger)에서 호출합니다. 추천과 평가는 `/v1/recommend/catalog/sync`로 상품을 먼저 적재해야 합니다.

## 공통 인프라

서버를 시작하면 lifespan이 샘플 데이터 파일과 PGVector 컬렉션을 준비합니다. 모든 응답은 `APIResponse` 형식(`success`, `code`, `message`, `errors`, `data`, `responded_at`)이고, 비즈니스 예외, 422 검증 실패(필드별 에러), 예상하지 못한 500을 각각 전역 핸들러가 같은 형식으로 돌려줍니다.

서버 시작 로그:

![서버 시작 로그](docs/images/server-start-log.png)

422 검증 실패 응답(`small_chunk_size`가 너무 작은 경우):

![422 응답](docs/images/chunks-preview-422.png)

## 사내 규정 챗봇

문서를 청킹하고 SHA-256 해시로 바뀐 부분만 다시 적재하며, 부서 필터로 검색한 근거 안에서만 출처를 붙여 답합니다. 근거가 없으면 지어내지 않고 모른다고 답합니다.

청킹 미리보기:

![청킹 미리보기](docs/images/chunks-preview.png)

증분 인덱싱 1차와 2차(바뀐 부분이 없으면 다시 적재하지 않음):

![1차 인덱싱](docs/images/index-1st.png)
![2차 인덱싱](docs/images/index-2nd.png)

근거가 있는 질문과 근거가 없는 질문:

![근거가 있는 답변](docs/images/ask-found.png)
![근거가 없는 답변](docs/images/ask-notfound.png)

## 상품 추천

상품 1,000건을 100건씩 배치로 적재하고(재호출하면 모두 스킵), 모델코드에 강한 BM25와 의미에 강한 벡터 검색을 가중 RRF로 합친 뒤, 활동 로그로 질의를 바꾸고 LLM으로 리랭킹합니다.

![1차 적재](docs/images/catalog-sync-1st.png)
![2차 적재: 전부 스킵](docs/images/catalog-sync-2nd.png)
![하이브리드 검색: 모델코드 1위](docs/images/hybrid-search.png)
![개인화 추천](docs/images/personalized.png)

## RAGAS 평가

`vector_only`(baseline)와 `hybrid_rerank`(improved)를 같은 평가셋 6문항, 같은 4대 지표(`context_precision`, `context_recall`, `faithfulness`, `answer_relevancy`)로 비교합니다.

![회귀 비교](docs/images/regression.png)

위 실행은 `regression_passed: true`였습니다. U16(파이프라인의 BM25 가중치를 0.9로 조정)을 반영한 뒤 `/regression`을 3번 호출해 3번 모두 통과했습니다. 반영 전에는 같은 호출 3번 중 1번만 통과했습니다. (실패한 경우의 값과 원인은 [실험 보고서](docs/rag-evaluation-report.md)에 있습니다.) 6문항이고 반영 후도 3번뿐이라 "항상 통과"라고 말할 수는 없습니다. 통과 기준의 한계는 [평가 README](src/evaluation/README.md)의 "알려진 한계"에 정리했습니다. 측정 이력, 원인 추적, 수정안 시험도 [실험 보고서](docs/rag-evaluation-report.md)에 있습니다.

## 실행 로그

영상 대신 서버 실행 로그를 텍스트로 첨부합니다. [docs/run-logs.txt](docs/run-logs.txt)에 서버 시작, `/v1/evaluations/run`, `/v1/evaluations/regression` 3번(각 약 2분), `/v1/recommend/personalized`(약 13초) 호출 구간의 로그가 있습니다. OpenAI 호출 줄(533줄, 모두 200 OK)과 오류 traceback 본문(경로에 컴퓨터 사용자명이 들어 있어 생략)은 줄였고, 나머지는 원문 그대로입니다. (`LOGGING_MODE=info`로 받았습니다.)

## 추가 학습 실험 (선택)

과제 필수는 아니고, 실습 때 써 본 5개 라이브러리를 이 프로젝트의 검색·추천 코드에 붙여 본 예제입니다. `src/extras/`에 따로 두었고 **필수 코드(`shared`, `chatbot`, `recommend`, `evaluation`)는 이 라이브러리들을 import하지 않습니다.** 그래서 이 폴더가 깨져도 서버와 평가는 그대로 돌아갑니다.

| 예제 | 하는 일 | 확인한 것 |
| --- | --- | --- |
| [langfuse_tracing.py](src/extras/langfuse_tracing.py) | 질의 변환·검색·리랭킹 호출을 Langfuse로 추적 | 키 없이도 오류 없이 실행됨. **대시보드는 확인하지 못함** |
| [langgraph_recommend.py](src/extras/langgraph_recommend.py) | 후보가 적으면 예산을 30%씩 풀어 최대 2번 재검색하는 그래프 | 재검색 경로 동작. 리랭커에 "예산을 풀었다"는 안내가 없으면 추천 0개, 있으면 3개 |
| [dspy_rewriter.py](src/extras/dspy_rewriter.py) | 질의 변환을 DSPy로 선언하고 `BootstrapFewShot`으로 최적화 | 점수가 오르지 않음(기본 실행이 항상 실패해 쓸 예시가 없음) |
| [fastmcp_server.py](src/extras/fastmcp_server.py) | 검색·추천을 MCP 툴 2개로 노출 | 툴 호출과 stdio 서버 접속 동작. **Claude Code 연결은 해 보지 못함** |
| [mem0_memory.py](src/extras/mem0_memory.py) | 대화에서 사용자별 선호를 뽑아 저장·검색 | 저장, 검색, `user_id` 격리 동작 |

실행은 `extras` 의존성 그룹을 설치한 뒤 `src`에서 합니다. (기본 `uv sync`에는 이 그룹이 들어 있지 않습니다. LangGraph는 LangChain이 이미 포함해서 그룹이 필요 없습니다.)

```powershell
uv sync --group extras
cd src
$env:PYTHONPATH = "."
uv run --group extras python extras/dspy_rewriter.py
```

자세한 측정과 한계는 [보고서 부록 A](docs/rag-evaluation-report.md#부록-a-추가-학습-실험-extras)에 있습니다. Mem0는 로컬 저장 폴더(`src/extras/.mem0_qdrant/`)를 만들며 `.gitignore`에 제외돼 있습니다.

## 알려진 한계

- 평가셋이 6문항뿐이라 정량 결과의 근거가 약합니다. 하이브리드가 모델코드 질문에 강하다는 것은 확인했지만, 설명형 질문에서는 벡터 검색만으로도 비슷합니다.
- `regression_passed`는 실행마다 달라질 수 있습니다. U16 반영 전에는 실제 호출 3번 중 1번, 반영 후에는 3번 중 3번 통과했습니다.
- 모델코드 질문에서 하이브리드가 정답을 놓치던 원인(RRF가 두 검색기에 모두 나온 문서를 유리하게 합치는 방식과 질의 변환)은 BM25 가중치 조정으로 해소했지만, 쉬운 설명형 질문에서는 0.5와 차이가 없었지만([E13](docs/rag-evaluation-report.md)), 일상 표현으로 묻는 어려운 질문 12개에서는 최종 추천 정밀도가 0.9에서 더 낮았습니다(0.59 대 0.74, 한 질문이 차이의 거의 절반이라 확정할 수 없음, E16). 가중치를 0.5~0.95로 훑어 보니 모델코드 질문은 높을수록, 어려운 설명형 질문은 낮을수록 좋아 두 유형에 모두 최선인 값은 없었고(E17), 현재 0.9를 유지했습니다. RAGAS 지표 기준의 영향은 확인하지 못했습니다. 설명형 질문(QA-002, QA-003)은 recall이 0.7 안팎에 머뭅니다.
- [실행 로그](docs/run-logs.txt)에 `Task exception was never retrieved`(Event loop is closed) 오류 5건이 있는데, 원인(OpenAI 비동기 클라이언트를 닫지 않아 가비지 컬렉션 시점에 닫힌 이벤트 루프에서 정리됨)을 확인해 클라이언트를 직접 닫도록 고쳤습니다. 고친 뒤 `/regression` 3번에서 오류는 0건이었지만 3번뿐이라 "다시 나오지 않는다"고 단정하지는 않으며, 로그 파일은 고치기 전 기록입니다. ([E12](docs/rag-evaluation-report.md))
- LLM 채점과 리랭킹은 실행마다 결과가 조금씩 달라집니다.
- 한국어 BM25는 공백 기준 토큰화라 조사가 붙은 질의에 약합니다. (형태소 분석기 비교는 하지 못했습니다.)

도메인별 한계는 각 README에 있습니다.

## 폴더 구조

```text
src/
├─ main.py            # lifespan, 라우터 등록
├─ shared/core/       # 설정, 로거, 팩토리, APIResponse, 예외 처리
├─ chatbot/           # 사내 규정 챗봇
├─ recommend/         # 상품 추천
├─ evaluation/        # RAGAS 평가
├─ extras/            # (선택) 추가 학습 예제 5개
└─ data/              # 샘플 문서, 상품 카탈로그, 평가셋
docs/
├─ images/            # README용 캡처
├─ rag-evaluation-report.md  # 실험 보고서
└─ run-logs.txt       # 서버 실행 로그
```
