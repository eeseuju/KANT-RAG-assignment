from typing import Literal
from pydantic import BaseModel, Field


# Golden QA 평가셋의 질문 하나
class EvalQAItem(BaseModel):
    question_id: str = Field(description='평가 문항 고유 ID')
    query_type: Literal['exact_keyword', 'single_hop', 'multi_hop'] = Field(
        description='질의 유형 (정확한 모델코드 / 단일 조건 / 복합 조건 추론)'
    )
    question: str = Field(description='평가용 사용자 질문')
    ground_truth: str = Field(description='korean_products.json 기반 정답')
    category: str | None = Field(default=None, description='카테고리')
    max_budget: int | None = Field(default=None, description='최대 예산(원)')
    activity_keywords: list[str] = Field(default_factory=list, description='가상 고객의 최근 검색어')


# 단일 파이프라인 평가 요청
class RunEvaluationRequest(BaseModel):
    pipeline_mode: Literal['vector_only', 'hybrid_rerank'] = Field(
        default='hybrid_rerank',
        description='평가할 파이프라인 (vector_only: 벡터 검색만 / hybrid_rerank: 하이브리드 + 리랭킹)',
    )
    top_k: int = Field(default=3, ge=1, le=5, description='검색·추천 상위 개수')