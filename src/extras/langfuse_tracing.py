from dotenv import load_dotenv

# langfuse는 환경변수를 import 시점에 읽으므로 미리 불러오기
load_dotenv()


from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langfuse import get_client, observe
from langfuse.langchain import CallbackHandler

from recommend.hybrid_rrf import hybrid_rrf_search
from recommend.pipeline import BM25_WEIGHT, VECTOR_WEIGHT
from recommend.query_rewriter import rewrite_query_from_activity
from recommend.reranker import rerank_and_compress_candidates
from recommend.schemas import UserActivityLog
from shared.core.vector_store import get_llm


@observe(name='1-query-rewrite')
def traced_rewrite(user_request: str, log: UserActivityLog):
    return rewrite_query_from_activity(user_request, log)


@observe(name='2-hybrid-search')
def traced_search(keyword_query: str, semantic_query: str, top_k: int, log: UserActivityLog):
    # run_personalized_pipeline과 같은 가중치로 흐름 파악
    results = hybrid_rrf_search(
        keyword_query=keyword_query,
        semantic_query=semantic_query,
        bm25_weight=BM25_WEIGHT,
        vector_weight=VECTOR_WEIGHT,
        top_k=top_k * 3,
        category=log.preferred_category,
        max_budget=log.max_budget,
    )
    # 검색 결과를 그대로 기록하지 않고 요약
    get_client().update_current_span(
        output=[
            {'product_id': r['document'].metadata['product_id'], 'rrf_score': r['rrf_score']}
            for r in results
        ]
    )
    return results


@observe(name='3-rerank')
def traced_rerank(user_request: str, intent_summary: str, candidates: list[dict], top_k: int, log: UserActivityLog):
    return rerank_and_compress_candidates(user_request, intent_summary, candidates, top_k, activity_log=log)


# 바깥 함수에 데코레이션을 붙여 위 세 단계가 trace 안에 트리로 묶음
@observe(name='personalized-recommend')
def traced_personalized_recommend(user_request: str, log: UserActivityLog, top_k: int=3) -> list[dict]:
    rewritten = traced_rewrite(user_request, log)
    candidates = traced_search(rewritten.keyword_query, rewritten.semantic_query, top_k, log)
    return traced_rerank(user_request, rewritten.intent_summary, candidates, top_k, log)


@observe(name='demo-callback-handler')
def demo_callback_handler() -> str:
    handler = CallbackHandler()   # 현재 trace에 자동으로 붙음
    chain = (
        ChatPromptTemplate.from_template('다음 문장을 한 줄로 요약해줘.: {text}') | get_llm() | StrOutputParser()
    )

    # config={'callbacks': [handler]} : 모델, 토큰, 비용 기록
    return chain.invoke(
        {'text': 'RAG는 검색한 문서를 LLM 프롬프트에 넣어 답변의 근거를 보강하는 방식이다.'}, config={'callbacks': [handler]},
    )


if __name__ == '__main__':
    log = UserActivityLog()
    items = traced_personalized_recommend('백팩에 넣고 다닐 가벼운 고사양 노트북 추천해줘.', log, top_k=2)
    print('추천 결과:', [i['model_code'] for i in items])
    print('요약 결과:', demo_callback_handler())

    # 짧게 끝나는 스크립트는 백그라운드 전송이 끝나기 전에 종료될 수 있어서 flush로 밀어냄
    get_client().flush()
    print('flush end')