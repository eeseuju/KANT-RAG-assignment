import json
from pathlib import Path
from langchain_core.documents import Document
from psycopg.errors import UndefinedTable
from pydantic import ValidationError

from shared.core.config import settings
from shared.core.exceptions import BadRequestException, NotFoundException
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection, get_vector_store

from recommend.schemas import KoreanProductMetadata
from recommend.bm25_retriever import clear_bm25_cache


logger = get_logger(__name__)


# 서버를 src 폴더에서 띄우므로 data는 src/data를 가리킨다.
DATA_DIR = Path('data').resolve()


# 상품 컬렉션에 이미 저장된 product_id 집합 조회
def _fetch_existing_product_ids() -> set[str]:
    query = '''
        SELECT e.cmetadata->>'product_id'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s
    '''

    try:
        with get_raw_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (settings.RECOMMEND_COLLECTION,))
                return {row[0] for row in cur.fetchall() if row[0]}
    except UndefinedTable:
        # 첫 적재 전에는 PGVector 테이블이 없으므로 기존 데이터 없음으로 처리
        return {}


# 상품 한 건을 검색용 본문 + 메타데이터를 가진 Document로 변환
def _item_to_document(item: dict) -> Document:
    page_content = (
        f"[상품코드: {item['product_id']} | 모델코드: {item['model_code']}] {item['title']}\n"
        f"브랜드: {item['brand']} | 카테고리: {item['category']} | 가격: {item['price']:,}원\n"
        f"상세스펙: {item['specs']}\n"
        f"상품설명: {item['description']}\n"
        f"구매자리뷰: {item['reviews']}"
    )
    # 메타데이터 스키마에 없는 항목은 pydantic이 무시하고 price는 int로 검증
    meta = KoreanProductMetadata(**item)

    return Document(page_content=page_content, metadata=meta.model_dump())


# data 폴더 안의 JSON만 읽도록 경로 검사
def _resolve_catalog_path(file_path: str) -> Path:
    path = Path(file_path).resolve()

    if not path.is_relative_to(DATA_DIR):
        raise BadRequestException('data 폴더 안의 파일만 사용할 수 있습니다.', error_code='INVALID_FILE_PATH')
    if not path.exists():
        raise NotFoundException(f'상품 데이터셋 파일을 찾을 수 없습니다: {file_path}')

    return path


# JSON을 읽어 중복 ID는 건너뛰고 새 상품만 배치 단위로 PGVector에 적재
def sync_korean_products(file_path: str = 'data/korean_products.json', batch_size: int = 100) -> dict:
    path = _resolve_catalog_path(file_path)

    # 전부 먼저 변환해서, 형식 오류가 있으면 DB에 아무것도 쓰기 전에 중단
    try:
        raw_items = json.loads(path.read_text(encoding='utf-8'))
        docs = [_item_to_document(item) for item in raw_items]
    except (json.JSONDecodeError, KeyError, TypeError, ValidationError) as e:
        raise BadRequestException(f'상품 데이터 형식이 올바르지 않습니다: {e}', error_code='INVALID_CATALOG') from e

    # 이미 저장된 ID와 파일 안에서 먼저 나온 ID는 건너뜀
    seen = _fetch_existing_product_ids()
    new_docs: list[Document] = []
    for doc in docs:
        product_id = doc.metadata['product_id']
        if product_id not in seen:
            seen.add(product_id)
            new_docs.append(doc)
    skipped_count = len(docs) - len(new_docs)

    if new_docs:
        store = get_vector_store(settings.RECOMMEND_COLLECTION)

        for start in range(0, len(new_docs), batch_size):
            batch = new_docs[start:start + batch_size]
            store.add_documents(batch, ids=[d.metadata['product_id'] for d in batch])
            clear_bm25_cache()
            logger.info('상품 카탈로그 배치 적재 진행: %d / %d건 완료', start + len(batch), len(new_docs))

    logger.info('카탈로그 동기화 완료: 신규 %d건, 스킵 %d건', len(new_docs), skipped_count)

    return {
        'file_path': file_path,
        'total_in_json': len(docs),
        'newly_inserted_count': len(new_docs),
        'skipped_existing_count': skipped_count,
    }