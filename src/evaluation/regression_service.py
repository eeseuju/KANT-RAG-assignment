from evaluation.dataset_builder import collect_pipeline_outputs
from evaluation.failure_analyzer import diagnose_sample_failure
from evaluation.metrics_runner import run_ragas_metrics


METRICS = ('context_precision', 'context_recall', 'faithfulness', 'answer_relevancy')
RETRIEVAL_METRICS = ('context_precision', 'context_recall')
GENERATION_METRICS = ('faithfulness', 'answer_relevancy')


# 문항별 점수의 지표별 평균 (평가된 문항이 하나도 없으면 에러)
def summarize_averages(results: list[dict]) -> dict[str, float]:
    if not results:
        raise RuntimeError('RAGAS 평가가 모든 문항에서 실패했습니다. 서버 로그를 확인하세요.')

    return {m: round(sum(r[m] for r in results) / len(results), 4) for m in METRICS}


# 한 파이프라인을 수집 -> 채점 -> 실패 진단해서 평균과 문항별 점수를 반환
def evaluate_single_pipeline(pipeline_mode: str, top_k: int = 3, failure_threshold: float = 0.7) -> dict:
    samples = collect_pipeline_outputs(pipeline_mode, top_k=top_k)
    scored = run_ragas_metrics(samples, experiment_name=pipeline_mode)

    return {
        'pipeline_mode': pipeline_mode,
        'total_samples': len(samples),
        'evaluated_rows': len(scored),
        'average_metrics': summarize_averages(scored),
        'sample_details': [
            {
                **{k: r[k] for k in ('question_id', 'query_type', 'question', 'answer', *METRICS)},
                'diagnosis': diagnose_sample_failure({m: r[m] for m in METRICS}, failure_threshold),
            }
            for r in scored
        ],
    }


# 통과 규칙: 검색 지표는 모두 증가, 생성 지표는 허용 오차 안에서만 떨어져야 함
def decide_regression(delta: dict[str, float], generation_tolerance: float) -> bool:
    return (
        all(delta[m] > 0 for m in RETRIEVAL_METRICS)
        and all(delta[m] >= -generation_tolerance for m in GENERATION_METRICS)
    )


# baseline(vector_only)과 improved(hybrid_rerank)를 같은 평가셋으로 비교
def run_regression_comparison(top_k: int = 3, failure_threshold: float = 0.7, generation_tolerance: float = 0.25) -> dict:
    baseline = evaluate_single_pipeline('vector_only', top_k, failure_threshold)
    improved = evaluate_single_pipeline('hybrid_rerank', top_k, failure_threshold)

    delta = {m: round(improved['average_metrics'][m] - baseline['average_metrics'][m], 4) for m in METRICS}
    # 두 모드가 같은 문항을 모두 채점했을 때만 비교가 공정하다.
    comparable = baseline['evaluated_rows'] == improved['evaluated_rows'] == baseline['total_samples']

    return {
        'baseline_vector_only': baseline,
        'improved_hybrid_rerank': improved,
        'improvement_delta': delta,
        'generation_tolerance': generation_tolerance,
        'comparable': comparable,
        'regression_passed': comparable and decide_regression(delta, generation_tolerance),
    }