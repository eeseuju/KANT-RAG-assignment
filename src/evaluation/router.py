from fastapi import APIRouter

from shared.core.schemas import APIResponse

from evaluation.dataset_builder import load_golden_dataset
from evaluation.regression_service import evaluate_single_pipeline, run_regression_comparison
from evaluation.schemas import RegressionCompareRequest, RunEvaluationRequest


router = APIRouter(prefix='/v1/evaluations', tags=['RAGAS 정량 평가 및 회귀 검증'])


# korean_products.json 기반 Golden QA 평가 데이터셋 조회
@router.get('/dataset', response_model=APIResponse[list])
def get_golden_dataset_endpoint():
    dataset = [item.model_dump() for item in load_golden_dataset()]
    return APIResponse.ok(data=dataset, message='Golden QA 평가셋 조회 완료.')


# 단일 파이프라인을 RAGAS 4대 지표로 평가
# 이미 돌고 있는 이벤트 루프와 충돌 방지를 위해 def로 선언
@router.post('/run', response_model=APIResponse[dict])
def run_evaluation_endpoint(req: RunEvaluationRequest):
    data = evaluate_single_pipeline(req.pipeline_mode, req.top_k, req.failure_threshold)
    return APIResponse.ok(data=data, message='RAGAS 정량 평가 완료.')


# vector_only vs hybrid_rerank 회귀 비교 (두 파이프라인을 모두 평가)
@router.post('/regression', response_model=APIResponse[dict])
def regression_endpoint(req: RegressionCompareRequest):
    data = run_regression_comparison(req.top_k, req.failure_threshold, req.generation_tolerance)
    return APIResponse.ok(data=data, message='회귀 검증 완료.')