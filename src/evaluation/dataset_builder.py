import json
from pathlib import Path
from pydantic import ValidationError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from shared.core.exceptions import BadRequestException, NotFoundException
from shared.core.vector_store import get_llm

from recommend.hybrid_rrf import search_vector_catalog
from recommend.pipeline import run_personalized_pipeline
from recommend.schemas import UserActivityLog

from evaluation.schemas import EvalQAItem


EVAL_DATASET_PATH = Path('data/eval_golden_dataset.json')
NO_CONTEXT = '검색된 문맥 없음'


# Golden QA 평가셋 JSON 로드 (파일이 없거나 형식이 틀리면 에러)
def load_golden_dataset() -> list[EvalQAItem]:
    if not EVAL_DATASET_PATH.exists():
        raise NotFoundException(f'평가셋 파일을 찾을 수 없습니다.: {EVAL_DATASET_PATH}')

    try:
        return [EvalQAItem(**item) for item in json.loads(EVAL_DATASET_PATH.read_text(encoding='utf-8'))]
    except (json.JSONDecodeError, TypeError, ValidationError) as e:
        raise BadRequestException(f'평가셋 형식이 올바르지 않습니다: {e}', error_code='INVALID_DATASET') from e


# [Baseline] 질문을 그대로 벡터 검색 + 문맥만 보고 LLM이 답변
def _collect_vector_only(item: EvalQAItem, top_k: int) -> tuple[list[str], str]:
    hits = search_vector_catalog(item.question, top_k=top_k)
    contexts = [doc.page_content for doc, _ in hits]

    prompt = ChatPromptTemplate.from_template(
        '아래 [상품 문맥]만 참고해 질문에 답변하세요.\n\n[상품 문맥]\n{context}\n\n[질문]: {question}'
    )
    answer = (prompt | get_llm() | StrOutputParser()).invoke({
        'context': '\n\n'.join(contexts) or NO_CONTEXT,
        'question': item.question,
    })

    return contexts, answer


# [Improved] 개인화 파이프라인(질의 변환 + 하이브리드 RRF + 필터 + 리랭킹)
def _collect_hybrid_rerank(item: EvalQAItem, top_k: int) -> tuple[list[str], str]:
    log = UserActivityLog(
        recent_searches=item.activity_keywords,
        clicked_products=[],
        preferred_category=item.category,
        max_budget=item.max_budget,
    )
    _, candidates, recommendations = run_personalized_pipeline(item.question, log, top_k)

    # 답은 리랭커가 고른 상품 기준이므로, 문맥도 같은 상품의 본문만 넣는다.
    # 후보 전체를 넣으면 답에 없는 상품까지 문맥으로 잡혀 신뢰도가 부당하게 낮아진다.
    by_id = {c['document'].metadata['product_id']: c for c in candidates}
    contexts = [by_id[r['product_id']]['document'].page_content for r in recommendations]

    answer = '\n'.join(
        f"- {r['title']} (모델코드: {r['model_code']}, 가격: {r['price']:,}원): {r['compressed_spec']} / 추천사유: {r['recommend_reason']}"
        for r in recommendations
    ) or '조건에 맞는 추천 상품이 없습니다.'

    return contexts, answer


COLLECTORS = {
    'vector_only': _collect_vector_only,
    'hybrid_rerank': _collect_hybrid_rerank,
}


# 평가셋의 모든 질문을 지정한 파이프라인에 통과시켜 검색 문맥과 생성 답변 수집
def collect_pipeline_outputs(pipeline_mode: str, top_k: int = 3) -> list[dict]:
    collect = COLLECTORS.get(pipeline_mode)
    if collect is None:
        raise BadRequestException(f'알 수 없는 파이프라인 모드입니다: {pipeline_mode}', error_code='INVALID_PIPELINE_MODE')

    collected: list[dict] = []
    for item in load_golden_dataset():
        contexts, answer = collect(item, top_k)
        collected.append({
            'question_id': item.question_id,
            'query_type': item.query_type,
            'question': item.question,
            'contexts': contexts or [NO_CONTEXT],
            'answer': answer,
            'ground_truth': item.ground_truth,
        })

    return collected
