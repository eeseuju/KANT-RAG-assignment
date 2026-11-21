from fastapi import APIRouter

from shared.core.schemas import APIResponse

from chatbot.chunker import preview_chunking
from chatbot.schemas import ChunkPreviewRequest, IndexDocumentRequest
from chatbot.indexer import index_policy_document


router = APIRouter(prefix='/v1/chatbot', tags=['사내 규정 챗봇'])


# 청킹 사이즈 전략별 분할 결과 비교
@router.post('/chunks/preview', response_model=APIResponse[dict])
def preview_chunks_endpoint(req: ChunkPreviewRequest):
    data = preview_chunking(req.file_path, req.small_chunk_size, req.large_chunk_size, req.chunk_overlap)
    return APIResponse.ok(data=data, message='청킹 전략 비교 실험 완료.')


# 문서 청킹 후 SHA-256 해시 기반 PGVector 증분 적재
@router.post('/documents/index', response_model=APIResponse[dict])
def index_document_endpoint(req: IndexDocumentRequest):
    data = index_policy_document(req.file_path, req.doc_id, req.department, req.chunk_size, req.chunk_overlap)
    return APIResponse.ok(data=data, message='사내 규정 문서 증분 인덱싱 완료.')
