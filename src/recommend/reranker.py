from langchain_core.prompts import ChatPromptTemplate

from shared.core.vector_store import get_llm

from recommend.schemas import RerankedItem, RerankOutput, UserActivityLog


RERANK_PROMPT = '''
당신은 상품 리랭커(재정렬)이자 맥락 압축기입니다. [후보 상품]을 [고객 요청]과 [구매 의도]에 맞는 순서로 골라 재정렬하세요.

[수행 규칙]
1. 후보는 번호([1], [2] ...)로 주어집니다. doc_index에는 반드시 그 번호만 쓰세요.
2. 같은 라인업(모델명 앞부분이 같은 상품)에 CPU·GPU·RAM·무게·가격이 다른 파생 모델이 여럿이면, 고객이 요구한 세부 조건(스펙, 예산)과 하나씩 대조해서 가장 잘 맞는 모델을 1위로 두세요.
3. 고객 조건에 안 맞는 상품(예산 초과, 요구 스펙 미달)은 선택하지 마세요.
4. compressed_spec에는 핵심 하드웨어(무게/CPU/GPU/RAM/저장장치)만 한 줄로 요약하세요. 설명 문구는 넣지 마세요.
5. recommend_reason에는 [고객 활동 로그]의 검색·클릭 이력과 구매자 리뷰 내용을 근거로 왜 이 상품인지 쓰세요. 후보에 없는 내용은 지어내지 마세요.
6. relevance_score는 0.0~1.0 입니다.
'''


# LLM이 고른 번호를 실제 후보 상품으로 매핑 
# -> 범위 밖·중복 번호는 건너뛰고 건너뛴 뒤에 top_k로 자른다.
# 유효한 번호가 없으면 빈 목록을 반환하고 1차 검색 순서로 대체하는 로직 활용
def _map_selected_items(selected: list[RerankedItem], candidates: list[dict], top_k: int) -> list[dict]:
    final_items: list[dict] = []
    seen: set[int] = set()

    for sel in selected:
        idx = sel.doc_index - 1
        if not 0 <= idx < len(candidates) or idx in seen:
            continue
        seen.add(idx)

        cand = candidates[idx]
        meta = cand['document'].metadata
        final_items.append({
            # 상품 기본 정보는 DB 메타데이터 값을 그대로 사용
            # 나머지는 LLM 결과로 채움
            **{k: meta.get(k) for k in ('product_id', 'model_code', 'title', 'brand', 'category', 'price')},
            'relevance_score': sel.relevance_score,
            'rrf_score': cand['rrf_score'],
            'compressed_spec': sel.compressed_spec,
            'recommend_reason': sel.recommend_reason,
        })
        if len(final_items) == top_k:
            break

    return final_items


# 후보 상품을 리랭킹하고 스펙 압축과 개인화 추천 사유 생성
def rerank_and_compress_candidates(
    user_request: str,
    intent_summary: str,
    hybrid_candidates: list[dict],
    top_k: int = 3,
    activity_log: UserActivityLog | None = None,
) -> list[dict]:
    if not hybrid_candidates:
        return []

    formatted = []
    for idx, item in enumerate(hybrid_candidates, start=1):
        doc = item['document']
        meta = doc.metadata
        formatted.append(
            f"[{idx}] 상품명: {meta.get('title')} | 모델코드: {meta.get('model_code')} | "
            f"가격: {(meta.get('price') or 0):,}원\n{doc.page_content}"
        )

    # 활동 로그가 없거나 비어 있으면 '없음'으로 표시
    searches = ', '.join(activity_log.recent_searches) if activity_log else ''
    clicks = ', '.join(activity_log.clicked_products) if activity_log else ''

    prompt = ChatPromptTemplate.from_messages([
        ('system', RERANK_PROMPT),
        (
            'human',
            '[고객 요청]: {user_request}\n'
            '[구매 의도]: {intent_summary}\n'
            '[고객 활동 로그]\n- 최근 검색어: {recent_searches}\n- 최근 클릭 상품: {clicked_products}\n\n'
            '[후보 상품]\n{candidates_text}'
        ),
    ])
    chain = prompt | get_llm().with_structured_output(RerankOutput)

    reranked: RerankOutput = chain.invoke({
        'user_request': user_request,
        'intent_summary': intent_summary,
        'recent_searches': searches or '없음',
        'clicked_products': clicks or '없음',
        'candidates_text': '\n\n'.join(formatted),
    })

    return _map_selected_items(reranked.selected_items, hybrid_candidates, top_k)