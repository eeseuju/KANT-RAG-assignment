from pydantic import BaseModel, Field, model_validator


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


# 하이브리드 검색 요청
class HybridSearchRequest(BaseModel):
    query: str = Field(default='16ZD90SP-KR0193 코어 울트라7 64GB 노트북', min_length=1, description='검색 질의')
    category: str | None = Field(default='노트북', description='카테고리 필터. 비우거나 null이면 전체')
    max_budget: int | None = Field(default=None, ge=0, description='최대 예산(원). 이 가격 이하만 검색')
    bm25_weight: float = Field(default=0.6, ge=0.0, le=1.0, description='BM25 가중치')
    vector_weight: float = Field(default=0.4, ge=0.0, le=1.0, description='벡터 가중치')
    rrf_k: int = Field(default=60, ge=1, le=100, description='RRF 완충상수 k')
    top_k: int = Field(default=5, ge=1, le=10)

    # 두 가중치가 모두 0이면 모든 점수가 0이라 순위가 무의미하다
    @model_validator(mode='after')
    def _check_weights(self):
        if self.bm25_weight + self.vector_weight <= 0:
            raise ValueError('bm25_weight와 vector_weight 중 하나는 0보다 커야 합니다.')
        return self