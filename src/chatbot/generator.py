from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from shared.core.logger import get_logger
from shared.core.vector_store import get_llm

from chatbot.retriever import retrieve_policy_chunks
from chatbot.schemas import CitedAnswerOutput


logger = get_logger(__name__)


# 근거가 없을 때 돌려줄 고별 문구
NOT_FOUND_MESSAGE = '제공된 사내 규정에서 관련 내용을 찾을 수 없습니다.'

SYSTEM_PROMPT = f'''
당신은 사내 규정을 안내하는 AI 어시스턴트입니다.
반드시 아래 제공된 [참고 규정 문맥]에 포함된 사실만을 근거로 답변하세요.

[작성 규칙]
1. 문맥에 근거가 전혀 없다면 추측하지 말고 answer에 "{NOT_FOUND_MESSAGE}"라고 작성하고 cited_numbers는 빈 리스트([])로 반환하세요.
2. 답변 문장 끝에는 반드시 근거가 된 문맥 번호(예: [1], [2])를 표기하세요.
3. 실제 인용한 문맥 번호만 cited_numbers에 정수로 포함하세요.

[참고 규정 문맥]
{{context}}
'''


# 각 청크에 문맥 번호를 붙여 LLM에게 줄 문맥 문자열로 만들기
def _format_numbered_context(docs: list[Document]) -> str:
    blocks = []

    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata
        header = f"[{idx}] 문서ID: {meta.get('doc_id')} | 부서: {meta.get('department')} | 페이지: {meta.get('page')}p"
        blocks.append(f'{header}\n{doc.page_content}')

    return '\n\n---\n\n'.join(blocks)


# 검색 -> 문맥 주입 -> 구조화 생성 -> 실제 인용한 출처만 역매핑
def ask_policy_chatbot(
    question: str,
    department: str | None = None,
    top_k: int = 4,
    score_threshold: float = 0.35,
) -> dict:
    docs = retrieve_policy_chunks(question, department, top_k, score_threshold)

    # 1차 방어: 임계치를 넘는 근거가 없으면 LLM을 부르지 않고 바로 고별 문구
    if not docs:
        return {'question': question, 'answer': NOT_FOUND_MESSAGE, 'citations': [], 'retrieved_count': 0}

    prompt = ChatPromptTemplate.from_messages([
        ('system', SYSTEM_PROMPT),
        ('human', '{question}'),
    ])
    chain = prompt | get_llm().with_structured_output(CitedAnswerOutput)

    result: CitedAnswerOutput = chain.invoke({
        'context': _format_numbered_context(docs),
        'question': question,
    })

    # 역매핑: LLM이 실제 인용한 번호의 문서 메타데이터만 출처로 매핑
    citations = [
        {'ref_number': n, **{k: docs[n - 1].metadata.get(k) for k in ('doc_id', 'department', 'page')}}
        for n in dict.fromkeys(result.cited_numbers)
        if 1 <= n <= len(docs)
    ]

    # 3차 방어: 유효한 인용이 하나도 없으면 근거 없는 답 -> 고별 문구로 교체
    answer = result.answer if citations else NOT_FOUND_MESSAGE

    return {'question': question, 'answer': answer, 'citations': citations, 'retrieved_count': len(docs)}