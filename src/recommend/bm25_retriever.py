import re
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection


logger = get_logger(__name__)


# 카탈로그 전체의 BM25 색인 캐시 (프로세스 메모리 캐시)
# -> 카탈로그를 적재하면 clear_bm25_cache()로 비운다.
# -> 워커가 여러 개면 다른 워커의 캐시는 안 비워짐
# -> 워커를 늘리면 색인을 외부 저장소로 옮길 것
_INDEX: tuple[list[Document], BM25Okapi] | None = None


def clear_bm25_cache() -> None:
    global _INDEX
    _INDEX = None


# 한국어 상품 글을 BM25용 토큰으로 분리
# 조사가 붙은 단어는 매칭 약하기 때문에 한국어는 공백 기준으로만 자름
# -> 필요해지면 형태소 분석기로 교체 (이 프로젝트에서는 색인 생성이 오래 걸림)
def tokenize_korean_catalog(text: str) -> list[str]:
    cleaned = re.sub(r'[^\w\s\-/]', ' ', text.lower())
    tokens: list[str] = []
    for raw_token in cleaned.split():
        if len(raw_token) > 1:
            tokens.append(raw_token)
            # 하이픈·슬래시로 결합된 모델코드를 베이스 모델명, 일련번호로도 매칭
            if '-' in raw_token or '/' in raw_token:
                tokens.extend(part for part in re.split(r'[-/]', raw_token) if len(part) > 1)
    return tokens


# 상품 컬렉션의 모든 문서를 DB에서 읽기
def _fetch_catalog_docs() -> list[Document]:
    query = '''
        SELECT e.document, e.cmetadata
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s
    '''

    with get_raw_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (settings.RECOMMEND_COLLECTION,))
            return [Document(page_content=content, metadata=meta or {}) for content, meta in cur.fetchall()]


# 색인은 처음 필요할 때 한 번만 만들고 재사용 (비어 있으면 캐시하지 않음)
def _get_index() -> tuple[list[Document], BM25Okapi] | None:
    global _INDEX

    if _INDEX is None:
        docs = _fetch_catalog_docs()
        if not docs:
            return None
        _INDEX = (docs, BM25Okapi([tokenize_korean_catalog(d.page_content) for d in docs]))
        logger.info('BM25 색인 생성: %d건', len(docs))

    return _INDEX


# 카테고리(일치)와 최대 예산(이하) 조건을 통과하는지 점검
def _passes_filter(metadata: dict, category: str | None, max_budget: int | None) -> bool:
    if category and metadata.get('category') != category:
        return False
    if max_budget is not None and metadata.get('price', 0) > max_budget:
        return False
    return True


# BM25로 모델코드·스펙 키워드가 맞는 상위 상품 검색
# -> 필터는 Top-K로 자르기 전에 적용한다.
def search_bm25_catalog(
    query: str,
    top_k: int = 8,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[tuple[Document, float]]:
    index = _get_index()
    if index is None:
        return []

    docs, bm25 = index
    scores = bm25.get_scores(tokenize_korean_catalog(query))
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    # 점수 0은 단어가 하나도 안 맞은 것이므로 제외
    hits = [(doc, float(score)) for doc, score in ranked if score > 0 and _passes_filter(doc.metadata, category, max_budget)]

    return hits[:top_k]
