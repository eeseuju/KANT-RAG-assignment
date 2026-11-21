from fastapi import APIRouter

from shared.core.schemas import APIResponse

from recommend.catalog_loader import sync_korean_products
from recommend.schemas import CatalogSyncRequest, HybridSearchRequest, PersonalizedRecommendRequest
from recommend.hybrid_rrf import hybrid_rrf_search
from recommend.pipeline import run_personalized_pipeline


router = APIRouter(prefix='/v1/recommend', tags=['고객 활동 로그 기반 하이브리드 상품 추천'])


# data/korean_products.json을 배치 단위로 PGVector에 증분 적재
@router.post('/catalog/sync', response_model=APIResponse[dict])
def sync_catalog_endpoint(req: CatalogSyncRequest):
    data = sync_korean_products(req.file_path, req.batch_size)
    return APIResponse.ok(data=data, message='상품 카탈로그 동기화 완료.')


# BM25(키워드)와 PGVector(의미) 검색을 가중 RRF로 결합
@router.post('/search/hybrid', response_model=APIResponse[dict])
def hybrid_search_endpoint(req: HybridSearchRequest):
    results = hybrid_rrf_search(
        keyword_query=req.query,
        semantic_query=req.query,
        bm25_weight=req.bm25_weight,
        vector_weight=req.vector_weight,
        rrf_k=req.rrf_k,
        top_k=req.top_k,
        category=req.category,
        max_budget=req.max_budget,
    )
    formatted = [
        {
            'rank': rank,
            'product_id': r['document'].metadata.get('product_id'),
            'model_code': r['document'].metadata.get('model_code'),
            'title': r['document'].metadata.get('title'),
            'price': r['document'].metadata.get('price'),
            'bm25_rank': r['bm25_rank'],
            'vector_rank': r['vector_rank'],
            'rrf_score': r['rrf_score'],
        }
        for rank, r in enumerate(results, start=1)
    ]
    return APIResponse.ok(data={'query': req.query, 'results': formatted}, message='하이브리드 검색 완료.')


# 활동 로그 기반 질의 변환 -> 하이브리드 검색 -> 리랭킹으로 개인화 추천
@router.post('/personalized', response_model=APIResponse[dict])
def personalized_recommend_endpoint(req: PersonalizedRecommendRequest):
    rewritten, candidates, recommendations = run_personalized_pipeline(req.user_request, req.activity_log, req.top_k)

    return APIResponse.ok(
        data={
            'rewritten_queries': rewritten.model_dump(),
            'candidate_count': len(candidates),
            'recommendations': recommendations,
        },
        message='활동 로그 기반 개인화 추천 완료.',
    )