from pydantic import BaseModel, Field


# PGVector JSONB 컬럼에 저장할 상품 표준 메타데이터
class KoreanProductMetadata(BaseModel):
    product_id: str = Field(description='상품 고유 SKU')
    model_code: str = Field(description='제조사 세부 모델코드')
    title: str = Field(description='한국어 상품명 전체')
    brand: str = Field(description='브랜드명')
    category: str = Field(description='카테고리')
    price: int = Field(description='판매가격(원)')


# 카탈로그 적재 요청
class CatalogSyncRequest(BaseModel):
    file_path: str = Field(default='data/korean_products.json', description='적재할 상품 JSON 경로 (data 폴더 안)')
    batch_size: int = Field(default=100, ge=10, le=500, description='한 번에 임베딩·저장할 상품 수')