import asyncio
import math
from datetime import datetime

from openai import AsyncOpenAI
from pydantic import BaseModel
from ragas import Dataset, experiment
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from shared.core.config import settings
from shared.core.logger import get_logger


logger = get_logger(__name__)

# 동시에 채점할 문항 수 (OpenAI 요청 제한과 속도의 균형)
MAX_CONCURRENCY = 4


# 평가 입력 한 건
class SampleRow(BaseModel):
    question_id: str
    query_type: str
    question: str
    contexts: list[str]
    answer: str
    ground_truth: str


# 평가 결과 한 건 (입력 + 4개 지표 점수)
class ScoredRow(SampleRow):
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float


# 지표 점수를 숫자로 변환. NaN은 계산 실패이므로 예외를 올려 그 문항을 실패 처리
def _value(result) -> float:
    value = float(result.value)
    if math.isnan(value):
        raise ValueError('지표 점수가 NaN입니다.')
    return round(value, 4)


# 문항 하나를 4개 지표로 동시에 채점
@experiment(ScoredRow)
async def score_row(row: SampleRow, metrics: dict, sem: asyncio.Semaphore) -> ScoredRow:
    async with sem:
        cp, cr, fa, ar = await asyncio.gather(
            metrics['context_precision'].ascore(
                user_input=row.question, reference=row.ground_truth, retrieved_contexts=row.contexts),
            metrics['context_recall'].ascore(
                user_input=row.question, retrieved_contexts=row.contexts, reference=row.ground_truth),
            metrics['faithfulness'].ascore(
                user_input=row.question, response=row.answer, retrieved_contexts=row.contexts),
            metrics['answer_relevancy'].ascore(
                user_input=row.question, response=row.answer),
        )

    return ScoredRow(
        **row.model_dump(),
        context_precision=_value(cp),
        context_recall=_value(cr),
        faithfulness=_value(fa),
        answer_relevancy=_value(ar),
    )


async def _run(samples: list[dict], experiment_name: str) -> list[dict]:
    # 클라이언트와 지표는 호출할 때마다 새로 생성 (비동기식이므로 재사용 불가)
    client = AsyncOpenAI(api_key=settings.API_KEY)
    llm = llm_factory(settings.LLM_MODEL, client=client, max_tokens=4096)
    embeddings = OpenAIEmbeddings(client=client, model=settings.EMBEDDING_MODEL)

    metrics = {
        'context_precision': ContextPrecision(llm=llm),
        'context_recall': ContextRecall(llm=llm),
        'faithfulness': Faithfulness(llm=llm),
        'answer_relevancy': AnswerRelevancy(llm=llm, embeddings=embeddings),
    }

    dataset = Dataset(
        name='ragas_samples',
        backend='local/jsonl',
        root_dir='data/ragas',
        data_model=SampleRow,
        data=[SampleRow(**s) for s in samples],
    )

    # 실행 시각으로 이름을 구분해 결과 파일을 저장
    name = f'{experiment_name}-{datetime.now():%Y%m%d-%H%M%S}'
    try:
        result = await score_row.arun(dataset, name=name, metrics=metrics, sem=asyncio.Semaphore(MAX_CONCURRENCY))
    finally:
        await client.close()  # 루프가 닫히기 전에 연결을 직접 닫는다 (가비지 컬렉션에 맡기면 Event loop is closed)

    # arun은 먼저 끝난 문항부터 모으므로 원래 질문 순서로 되돌림
    scored = {r.question_id: r.model_dump() for r in result}
    ordered = [scored[s['question_id']] for s in samples if s['question_id'] in scored]
    if len(ordered) != len(samples):
        logger.warning('RAGAS 평가 문항 누락: %d / %d건만 점수 계산됨 (%s)', len(ordered), len(samples), name)

    return ordered


# 수집된 샘플을 RAGAS 4대 지표로 채점해 문항별 점수 반환 (실패한 문항은 빠짐)
def run_ragas_metrics(collected_samples: list[dict], experiment_name: str = 'eval') -> list[dict]:
    return asyncio.run(_run(collected_samples, experiment_name))