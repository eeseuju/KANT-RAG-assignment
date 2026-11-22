# 지표 -> (실패 유형, 처방)
FAILURE_RULES = {
    'context_recall': ('RETRIEVAL_FAILURE', '정답 상품이 검색에서 누락됨: BM25 가중치를 올리거나 카테고리·예산 Pre-filtering을 점검하세요.'),
    'context_precision': ('RANKING_FAILURE', '관련 없는 문맥이 위쪽에 섞임: 후보를 넉넉히 가져온 뒤 리랭킹을 2단계로 하세요.'),
    'faithfulness': ('HALLUCINATION', '문맥에 없는 내용을 답함: 시스템 프롬프트의 근거 제한과 구조화 출력 스키마를 강화하세요.'),
    'answer_relevancy': ('RELEVANCE_FAILURE', '질문과 어긋난 답변: 질문 의도를 먼저 요약하게 하는 등 답변 프롬프트를 고치세요.'),
}


# 문항 하나의 점수에서 threshold 미만인 지표를 실패로 진단 (성공은 빈 리스트)
def diagnose_sample_failure(scores: dict[str, float], threshold: float = 0.7) -> list[dict]:
    return [
        {'metric': metric, 'score': scores[metric], 'failure_type': failure_type, 'prescription': prescription}
        for metric, (failure_type, prescription) in FAILURE_RULES.items()
        if scores[metric] < threshold
    ]