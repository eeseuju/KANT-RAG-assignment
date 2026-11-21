from langchain_core.documents import Document

from shared.core.config import settings
from shared.core.vector_store import get_vector_store

from recommend.bm25_retriever import search_bm25_catalog


# PGVector에서 JSONB 카테고리·예산 Pre-filtering을 걸고 코사인 유사도 검색
def search_vector_catalog(
    query: str,
    top_k: int = 8,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[tuple[Document, float]]:
    store = get_vector_store(settings.RECOMMEND_COLLECTION)

    conditions: list[dict] = []
    if category:
        conditions.append({'category': {'$eq': category}})
    if max_budget is not None:
        conditions.append({'price': {'$lte': max_budget}})

    if len(conditions) == 1:
        filter_dict = conditions[0]
    elif len(conditions) > 1:
        filter_dict = {'$and': conditions}
    else:
        filter_dict = None

    return store.similarity_search_with_relevance_scores(query, k=top_k, filter=filter_dict)


# BM25와 벡터 검색 순위를 가중 RRF로 합쳐 상위 top_k 반환
def hybrid_rrf_search(
    keyword_query: str,
    semantic_query: str,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
    rrf_k: int = 60,
    top_k: int = 5,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[dict]:
    # 두 검색기의 후보를 넉넉히(top_k의 3배) 가져와 합친 뒤 top_k로 자름
    pool = top_k * 3

    # 검색기별 가중치, 검색 결과
    # 질의도 각각에 맞게 따로 받음 (키워드 / 의미)
    sources = {
        'bm25': (bm25_weight, search_bm25_catalog(keyword_query, pool, category, max_budget)),
        'vector': (vector_weight, search_vector_catalog(semantic_query, pool, category, max_budget)),
    }

    # product_id별로 두 검색기의 순위·원점수를 모으고 가중 RRF 점수를 누적
    registry: dict[str, dict] = {}
    for name, (weight, hits) in sources.items():
        for rank, (doc, raw_score) in enumerate(hits, start=1):
            item = registry.setdefault(doc.metadata['product_id'], {
                'document': doc, 'rrf_score': 0.0,
                'bm25_rank': None, 'bm25_raw_score': 0.0,
                'vector_rank': None, 'vector_raw_score': 0.0,
            })
            item[f'{name}_rank'] = rank
            item[f'{name}_raw_score'] = round(float(raw_score), 4)
            item['rrf_score'] += weight / (rrf_k + rank)  # RRF: 가중치 / (k + 순위)

    ranked = sorted(registry.values(), key=lambda x: x['rrf_score'], reverse=True)[:top_k]
    for item in ranked:
        item['rrf_score'] = round(item['rrf_score'], 6)

    return ranked
