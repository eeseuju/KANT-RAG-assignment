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


# 고객의 최근 쇼핑 활동 로그
class UserActivityLog(BaseModel):
    recent_searches: list[str] = Field(
        default=['16ZD90SP-KR0193', 'RTX4070 가벼운 노트북', '64GB 램 랩탑'],
        description='최근 검색 키워드 목록',
    )
    clicked_products: list[str] = Field(
        default=['LG전자 그램 프로 16 [16ZD90SP-KR0193]', 'ASUS ROG 제피러스 G16 [GU605MV-KR0057]'],
        description='최근 클릭해 상세페이지를 조회한 상품명 목록',
    )
    preferred_category: str | None = Field(default='노트북', description='관심 카테고리. 비우거나 null이면 전체')
    max_budget: int | None = Field(default=1800000, ge=0, description='고객이 선호하는 최대 예산(원)')


# 개인화 추천 요청
class PersonalizedRecommendRequest(BaseModel):
    user_request: str = Field(
        default='외부 미팅과 출장이 잦은데 백팩에 넣고 다니면서 도커 컨테이너 여러 개랑 로컬 LLM 돌릴 노트북 추천해줘.',
        min_length=1,
        description='고객의 현재 자연어 요청',
    )
    activity_log: UserActivityLog = Field(default_factory=UserActivityLog)
    top_k: int = Field(default=3, ge=1, le=5)


# LLM 구조화 출력: 검색 질의 이원화 변환 결과
class RewrittenQueryOutput(BaseModel):
    keyword_query: str = Field(description='BM25 검색에 최적화된 모델코드/브랜드/스펙 중심 공백 구분 키워드')
    semantic_query: str = Field(description='벡터 검색에 최적화된 사용 목적 중심 서술형 질의')
    intent_summary: str = Field(description='활동 로그와 현재 요청을 통합한 핵심 구매 의도 1줄 요약')


class RerankedItem(BaseModel):
    doc_index: int = Field(description='후보 상품 번호 (1부터 시작)')
    relevance_score: float = Field(description='고객 구매 의도와의 적합도 점수 (0.0 ~ 1.0)')
    compressed_spec: str = Field(description='핵심 하드웨어 스펙 1줄 요약')
    recommend_reason: str = Field(description='고객 활동 로그 및 리뷰와 연결된 맞춤형 추천 사유')


# LLM 구조화 출력: 리랭킹과 맥락 압축 결과
class RerankOutput(BaseModel):
    selected_items: list[RerankedItem] = Field(description='적합도 순으로 재정렬된 상품 목록')