from evaluation.dataset_builder import collect_pipeline_outputs
from evaluation.metrics_runner import run_ragas_metrics

METRICS = ('context_precision', 'context_recall', 'faithfulness', 'answer_relevancy')


# 문항별 점수의 지표별 평균 (평가된 문항이 하나도 없으면 에러)
def summarize_averages(results: list[dict]) -> dict[str, float]:
    if not results:
        raise RuntimeError('RAGAS 평가가 모든 문항에서 실패했습니다. 서버 로그를 확인하세요.')

    return {m: round(sum(r[m] for r in results) / len(results), 4) for m in METRICS}


# 한 파이프라인을 수집 -> 채점해서 평균과 문항별 점수를 반환
def evaluate_single_pipeline(pipeline_mode: str, top_k: int = 3) -> dict:
    samples = collect_pipeline_outputs(pipeline_mode, top_k=top_k)
    scored = run_ragas_metrics(samples, experiment_name=pipeline_mode)

    return {
        'pipeline_mode': pipeline_mode,
        'total_samples': len(samples),
        'evaluated_rows': len(scored),
        'average_metrics': summarize_averages(scored),
        'sample_details': [
            {k: r[k] for k in ('question_id', 'query_type', 'question', 'answer', *METRICS)}
            for r in scored
        ],
    }