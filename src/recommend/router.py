from fastapi import APIRouter

from shared.core.schemas import APIResponse

from recommend.catalog_loader import sync_korean_products
from recommend.schemas import CatalogSyncRequest


router = APIRouter(prefix='/v1/recommend', tags=['고객 활동 로그 기반 하이브리드 상품 추천'])


# data/korean_products.json을 배치 단위로 PGVector에 증분 적재
@router.post('/catalog/sync', response_model=APIResponse[dict])
def sync_catalog_endpoint(req: CatalogSyncRequest):
    data = sync_korean_products(req.file_path, req.batch_size)
    return APIResponse.ok(data=data, message='상품 카탈로그 동기화 완료.')
