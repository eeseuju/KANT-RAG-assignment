from psycopg.errors import UndefinedTable

from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection, get_vector_store

from chatbot.chunker import split_and_enrich


logger = get_logger(__name__)


# 이 문서(doc_id)로 이미 저장된 {청크 id: content_hash} 조회
def _fetch_existing_hashes(doc_id: str) -> dict[str, str]:
    query = '''
        SELECT e.id, e.cmetadata->>'content_hash'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s AND e.cmetadata->>'doc_id' = %s
    '''

    try:
        with get_raw_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (settings.CHATBOT_COLLECTION, doc_id))
                return {row[0]: row[1] for row in cur.fetchall() if row[1]}
    except UndefinedTable:
        # 첫 적재 전에는 PGVector 테이블이 없으므로 기존 데이터 없음으로 처리
        return {}


# SHA-256 해시 대조로 바뀐 청크만 적재하고, 문서에서 사라진 옛 청크는 삭제
# 본문이 같고 부서만 바뀌면 건너뜀, 부서 변경이 잦으면 해시와 함께 부서도 비교
# 같은 문장이 문서 안에 여러 번 있을 때는 해시 대신 id 집합으로 개수 비교
def index_policy_document(
    file_path: str,
    doc_id: str,
    department: str,
    chunk_size: int = 100,
    chunk_overlap: int = 50,
) -> dict:
    chunks = split_and_enrich(file_path, doc_id, department, chunk_size, chunk_overlap)
    existing = _fetch_existing_hashes(doc_id)

    existing_hashes = set(existing.values())
    current_hashes = {c.metadata['content_hash'] for c in chunks}

    new_chunks = [c for c in chunks if c.metadata['content_hash'] not in existing_hashes]
    skipped_count = len(chunks) - len(new_chunks)
    # 개정으로 문서에서 사라진 청크는 지워야 옛 규정이 검색되지 않음
    stale_ids = [cid for cid, h in existing.items() if h not in current_hashes]

    store = get_vector_store(settings.CHATBOT_COLLECTION)

    # 저장 먼저, 삭제 나중: 저장이 실패해도 옛 데이터는 남도록
    if new_chunks:
        custom_ids = [f"{doc_id}_{c.metadata['chunk_index']}_{c.metadata['content_hash'][:8]}" for c in new_chunks]
        store.add_documents(new_chunks, ids=custom_ids)
    if stale_ids:
        store.delete(ids=stale_ids)

    logger.info('[%s] 신규 %d건 적재, 삭제 %d건 (스킵: %d건)', doc_id, len(new_chunks), len(stale_ids), skipped_count)

    return {
        'doc_id': doc_id,
        'department': department,
        'total_chunks': len(chunks),
        'inserted_chunks': len(new_chunks),
        'skipped_chunks': skipped_count,
        'deleted_chunks': len(stale_ids),
    }
