from langchain_core.prompts import ChatPromptTemplate

from shared.core.vector_store import get_llm

from recommend.schemas import RewrittenQueryOutput, UserActivityLog


REWRITE_PROMPT = '''
당신은 한국어 IT·가전 이커머스 검색 최적화 AI입니다.
고객의 [현재 요청]과 [최근 쇼핑 활동 로그]를 종합 분석해 서로 다른 두 검색기에 넣을 질의를 만드세요.

[작성 규칙]
1. keyword_query: BM25(키워드) 검색기용입니다. 활동 로그에 나온 모델코드(예: 16ZD90SP-KR0193)와 그 베이스 모델명, 브랜드, 핵심 하드웨어 스펙(RTX4070, 64GB, 1.19kg 등)만 공백으로 구분해 나열하세요. 조사와 서술어는 쓰지 마세요.
2. semantic_query: 벡터(의미) 검색기용입니다. 고객이 원하는 사용 시나리오와 느낌(예: 출장용 가벼운 무게, 도커 여러 개 구동, 저소음)을 자연스러운 한 문장으로 쓰세요. 모델코드는 넣지 마세요.
3. intent_summary: 활동 로그와 현재 요청을 합친 구매 의도를 한 줄로 요약하세요.
4. 활동 로그와 현재 요청에 없는 모델코드나 스펙을 지어내지 마세요.
'''


# 고객 활동 로그를 반영해 검색 질의를 키워드용/의미용으로 이원화
def rewrite_query_from_activity(user_request: str, activity_log: UserActivityLog) -> RewrittenQueryOutput:
    prompt = ChatPromptTemplate.from_messages([
        ('system', REWRITE_PROMPT),
        (
            'human',
            '[현재 요청]: {user_request}\n'
            '[최근 검색어]: {recent_searches}\n'
            '[최근 클릭상품]: {clicked_products}\n'
            '[관심 카테고리]: {preferred_category}\n'
            '[최대 예산]: {max_budget}원'
        ),
    ])
    chain = prompt | get_llm().with_structured_output(RewrittenQueryOutput)

    return chain.invoke({
        'user_request': user_request,
        'recent_searches': ', '.join(activity_log.recent_searches) or '없음',
        'clicked_products': ', '.join(activity_log.clicked_products) or '없음',
        'preferred_category': activity_log.preferred_category or '전체',
        'max_budget': activity_log.max_budget or '제한 없음',
    })