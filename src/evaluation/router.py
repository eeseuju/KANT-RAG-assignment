from fastapi import APIRouter

from shared.core.schemas import APIResponse

from evaluation.dataset_builder import load_golden_dataset

router = APIRouter(prefix='/v1/evaluations', tags=['RAGAS 정량 평가 및 회귀 검증'])


# korean_products.json 기반 Golden QA 평가 데이터셋 조회
@router.get('/dataset', response_model=APIResponse[list])
def get_golden_dataset_endpoint():
    dataset = [item.model_dump() for item in load_golden_dataset()]
    return APIResponse.ok(data=dataset, message='Golden QA 평가셋 조회 완료.')