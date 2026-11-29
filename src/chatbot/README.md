# 사내 규정 챗봇 (`/v1/chatbot`)

사내 규정 문서를 청킹해 PGVector에 **증분 적재**하고, 질문에 **출처가 달린 답변**을 돌려주는 RAG 챗봇입니다.

## 실행 방법

`.env`에 `OPENAI_API_KEY`, `DATABASE_URL`(Neon 등 PGVector가 켜진 PostgreSQL)을 설정한 뒤 `src` 폴더에서 서버를 띄웁니다.

```powershell
cd src
uv run uvicorn main:app --reload
```

`http://127.0.0.1:8000/docs`(Swagger)에서 아래 순서로 호출합니다. **청킹 비교 → 문서 적재 → 질의**

## 파일 구성

| 파일           | 역할                                                                                                    |
| -------------- | ------------------------------------------------------------------------------------------------------- |
| `schemas.py`   | 요청 스키마, 메타데이터 `PolicyMetadata`, LLM 구조화 출력 `CitedAnswerOutput`                           |
| `chunker.py`   | 문서 로드(`data` 폴더 안만 허용), `RecursiveCharacterTextSplitter` 청킹, SHA-256 해시와 메타데이터 부여 |
| `indexer.py`   | 해시 대조 증분 적재, 문서에서 사라진 청크 삭제                                                          |
| `retriever.py` | 부서 Pre-filtering + 유사도 임계치 검색                                                                 |
| `generator.py` | 번호 붙은 문맥으로 구조화 답변 생성, 실제 인용 출처 역매핑, 환각 방어                                   |
| `router.py`    | API 3개                                                                                                 |

## API

| 메서드 | 경로                          | 설명                                                  |
| ------ | ----------------------------- | ----------------------------------------------------- |
| POST   | `/v1/chatbot/chunks/preview`  | small/large 청크 크기별 분할 결과(청크 수, 샘플) 비교 |
| POST   | `/v1/chatbot/documents/index` | SHA-256 해시 대조로 신규·변경 청크만 적재             |
| POST   | `/v1/chatbot/ask`             | 부서 필터 검색 + 출처 표기 답변                       |

모든 응답은 `APIResponse` 형식(`success`, `code`, `message`, `errors`, `data`, `responded_at`)입니다.

## 설계 포인트

- **청킹**: 구분자를 `['\n\n', '\n', '. ', ' ', '']` 순으로 시도해 조항이 한 청크에 온전히 남도록 했습니다. `chunk_overlap`이 크기보다 크면 500 오류 대신 422로 응답합니다.
- **증분 적재**: 청크 본문의 SHA-256을 `content_hash` 메타데이터로 저장하고, 재적재 시 DB의 기존 해시와 대조해 **바뀐 청크만 임베딩**합니다. 문서에서 사라진 청크는 삭제해 옛 규정이 검색되지 않게 합니다. 저장을 먼저 하고 삭제를 나중에 해서, 저장이 실패해도 기존 데이터가 남습니다.
- **검색 오염 방지**: 청크 ID를 `{doc_id}_{chunk_index}_{content_hash[:8]}`로 고정해 같은 문서가 중복 적재되어 Top-K가 왜곡되는 것을 막습니다.
- **검색**: `department`는 JSONB 메타데이터 필터(`$eq`)로 유사도 계산 **전에** 적용하고, `score_threshold`(기본 0.35) 미만 청크는 버립니다.
- **출처**: 검색된 전체를 출처로 내보내지 않고, LLM이 **실제로 인용한 번호**(`cited_numbers`)에 해당하는 문서의 `doc_id`, `department`, `page`만 반환합니다. 범위 밖 번호와 중복 번호는 제거합니다.
- **환각 방어 (3중)**: ① 임계치를 넘는 근거가 없으면 LLM을 호출하지 않고 고별 문구 반환 ② 프롬프트로 근거 없으면 고별 문구 지시 ③ 유효한 인용이 하나도 없으면 LLM 답변을 고별 문구로 교체. 고별 문구는 `제공된 사내 규정에서 관련 내용을 찾을 수 없습니다.`이고 `citations`는 `[]`입니다.
- **보안**: `file_path`는 `data` 폴더 안의 파일만 허용합니다. (`../.env` 같은 경로는 400 `INVALID_FILE_PATH`)

## 실행 결과

### 서버 시작 — lifespan 초기화 로그

서버가 켜질 때 샘플 문서 준비와 PGVector 컬렉션 초기화가 실행되고, `Application startup complete` 후 요청을 받습니다.

![서버 시작 로그](../../docs/images/server-start-log.png)

### 청킹 전략 비교 — `/v1/chatbot/chunks/preview`

`hr_policy.txt`(114자)를 small(100)과 large(500)로 나눈 결과입니다. small은 2개 조각, large는 1개 조각입니다.

![청킹 전략 비교](../../docs/images/chunks-preview.png)

### 입력값 검증 실패(422) — `small_chunk_size`가 최솟값(50) 미만

필드별 에러가 `APIResponse.fail` 형식으로 반환됩니다.

![422 응답](../../docs/images/chunks-preview-422.png)

### 증분 적재 — `/v1/chatbot/documents/index`

1차 호출에서는 청크 2개가 모두 새로 적재됩니다. (`inserted_chunks: 2`)

![1차 적재: inserted_chunks 2](../../docs/images/index-1st.png)

같은 조건으로 다시 호출하면 `inserted_chunks`가 0, `skipped_chunks`가 2로 나옵니다. 해시가 같은 청크는 임베딩 API를 호출하지 않고 건너뜁니다.

![재호출: skipped_chunks 2](../../docs/images/index-2nd.png)

### 출처 기반 답변 — `/v1/chatbot/ask`

인사팀 문서에서 `10:00`–`16:00`을 찾아 답하고, 실제 인용한 청크 1건만 출처로 반환합니다.

![출처가 달린 답변](../../docs/images/ask-found.png)

보안 규정 질문을 `인사팀` 필터로 호출하면 근거가 없어 고별 문구와 빈 `citations`를 반환합니다. (같은 질문을 `department: null`로 호출하면 보안팀 문서가 출처로 나옵니다.)

![근거 없음: 고별 문구와 빈 출처](../../docs/images/ask-notfound.png)

## 직접 확인한 케이스

| 요청                                        | 결과                                                                 |
| ------------------------------------------- | -------------------------------------------------------------------- |
| 기본 질문(재택근무 코어타임), 부서 `인사팀` | 답변에 `10:00`–`16:00`과 `[1]`, `citations` 1건, `retrieved_count` 1 |
| VPN 질문, 부서 `인사팀`                     | 고별 문구, `citations: []`, `retrieved_count` 0                      |
| 같은 VPN 질문, 부서 `null`                  | VPN 사용 안내와 `[1]`, 출처 `security_guide_2026`(보안팀)            |
| 규정과 무관한 질문(점심 메뉴)               | 고별 문구, `citations: []`                                           |
| `top_k: 0`                                  | 422, `top_k` 필드 에러                                               |
| `file_path: ../.env`                        | 400, `INVALID_FILE_PATH`                                             |

## 한계 관찰

- 본문이 같고 `department`만 바뀐 문서를 다시 적재하면 해시가 같아 건너뛰므로 부서가 갱신되지 않습니다.
- 문서 안에 같은 문장이 여러 번 있을 때 그 개수 변화는 감지하지 못합니다.
- 앞쪽에 청크가 끼어들어 순서(`chunk_index`)만 밀린 청크는 건너뛰어져, 저장된 `chunk_index`가 옛 값으로 남습니다.
- 유사도 임계치(0.35)는 위 샘플 질문에서는 의도대로 동작했지만, 문서와 질문 유형에 따라 조정이 필요할 수 있습니다.
