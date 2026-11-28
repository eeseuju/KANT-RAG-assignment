from recommend.hybrid_rrf import hybrid_rrf_search
from recommend.query_rewriter import rewrite_query_from_activity
from recommend.reranker import rerank_and_compress_candidates
from recommend.schemas import RewrittenQueryOutput, UserActivityLog


BM25_WEIGHT = 0.9
VECTOR_WEIGHT = 0.1


# 개인화 추천 파이프라인 (질의 변환 -> 하이브리드 검색 -> 리랭킹)
def run_personalized_pipeline(
    user_request: str,
    activity_log: UserActivityLog,
    top_k: int = 3,
) -> tuple[RewrittenQueryOutput, list[dict], list[dict]]:
    rewritten = rewrite_query_from_activity(user_request, activity_log)

    # 파생 모델이 많아 후보를 넉넉히(top_k의 3배) 가져와 리랭커가 대조하게 함
    candidates = hybrid_rrf_search(
        keyword_query=rewritten.keyword_query,
        semantic_query=rewritten.semantic_query,
        bm25_weight=BM25_WEIGHT,
        vector_weight=VECTOR_WEIGHT,
        top_k=top_k * 3,
        category=activity_log.preferred_category,
        max_budget=activity_log.max_budget,
    )

    recommendations = rerank_and_compress_candidates(
        user_request=user_request,
        intent_summary=rewritten.intent_summary,
        hybrid_candidates=candidates,
        top_k=top_k,
        activity_log=activity_log,
    )

    return rewritten, candidates, recommendations