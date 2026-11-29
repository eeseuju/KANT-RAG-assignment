from dotenv import load_dotenv

load_dotenv()

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from recommend.hybrid_rrf import hybrid_rrf_search
from recommend.pipeline import BM25_WEIGHT, VECTOR_WEIGHT
from recommend.query_rewriter import rewrite_query_from_activity
from recommend.reranker import rerank_and_compress_candidates
from recommend.schemas import RewrittenQueryOutput, UserActivityLog

# 재시도 상한 (상한이 없으면 무한루프에 빠진다.)
MAX_ATTEMPTS = 2

# 재시도마다 예산 상한을 30%씩 올린다.
BUDGET_STEP = 1.3


# 1) State: 노드들이 공유하는 데이터. 모든 키를 초기 입력에 넣어준다.
class RecommendState(TypedDict):
    user_request: str
    log: UserActivityLog
    top_k: int
    max_budget: int | None
    attempts: int
    rewritten: RewrittenQueryOutput | None
    candidates: list[dict]
    recommendations: list[dict]


# 2) Node : 반환한 키만 State에 병합하고 나머지는 그대로 유지한다.
def rewrite_node(state: RecommendState) -> dict:
    return {'rewritten': rewrite_query_from_activity(state['user_request'], state['log'])}


def search_node(state: RecommendState) -> dict:
    rewritten = state['rewritten']

    # run_personalized_pipeline과 같은 가중치와 top_k 사용
    candidates = hybrid_rrf_search(
        keyword_query=rewritten.keyword_query,
        semantic_query=rewritten.semantic_query,
        bm25_weight=BM25_WEIGHT,
        vector_weight=VECTOR_WEIGHT,
        top_k=state['top_k'] * 3,
        category=state['log'].preferred_category,
        max_budget=state['max_budget'],
    )
    return {'candidates': candidates}


def relax_node(state: RecommendState) -> dict:
    budget = state['max_budget']

    # 예산 조건을 풀고 재시도 횟수를 올려 검색기로 돌아간다.
    # LLM 호출을 절약하기 위해 rewrite는 다시 하지 않는다.
    return {
        'max_budget': int(budget * BUDGET_STEP) if budget else budget,
        'attempts': state['attempts'] + 1,
    }


def rerank_node(state: RecommendState) -> dict:
    intent = state['rewritten'].intent_summary

    # 예산이 풀려있지 않으면 리랭커가 예산초과로 후보를 버린다.
    if state['attempts'] > 0:
        intent += (
            f' (참고: 원래 예산 {state['log'].max_budget:,}원 이하 상품이 없어 상한을 '
            f'{state['max_budget']:,}원까지 완화해 검색했습니다. 이 후보 중 가장 가까운 상품을 고르세요.)'
        )

    items = rerank_and_compress_candidates(
        user_request=state['user_request'],
        intent_summary=intent,
        hybrid_candidates=state['candidates'],
        top_k=state['top_k'],
        activity_log=state['log'],
    )
    return {'recommendations': items}


# 3) Conditional edge: 반환값(문자열)이 다음 노드 이름이 된다.
def route_after_search(state: RecommendState) -> str:
    enough = len(state['candidates']) >= state['top_k']
    if enough or state['max_budget'] is None or state['attempts'] >= MAX_ATTEMPTS:
        return 'rerank'
    return 'relax'


def build_graph():
    graph = StateGraph(RecommendState)
    graph.add_node('rewrite', rewrite_node)
    graph.add_node('search', search_node)
    graph.add_node('relax', relax_node)
    graph.add_node('rerank', rerank_node)

    graph.add_edge(START, 'rewrite')
    graph.add_edge('rewrite', 'search')
    graph.add_conditional_edges('search', route_after_search, {'rerank': 'rerank', 'relax': 'relax'})
    graph.add_edge('relax', 'search')    # 되돌아가는 루프
    graph.add_edge('rerank', END)
    return graph.compile()    # invoke로 실행할 수 있게 컴파일


def recommend_with_graph(user_request: str, log: UserActivityLog, top_k: int = 3) -> RecommendState:
    return build_graph().invoke({
        'user_request': user_request,
        'log': log,
        'top_k': top_k,
        'max_budget': log.max_budget,
        'attempts': 0,
        'rewritten': None,
        'candidates': [],
        'recommendations': [],
    })


if __name__ == '__main__':

    # 예산을 임의로 올려 후보가 생기는 경로 확인
    tight = UserActivityLog(max_budget=900_000)
    result = recommend_with_graph('가볍고 성능 좋은 노트북 추천해줘.', tight, top_k=3)
    
    print('재시도 횟수:', result['attempts'], '| 최종 예산 상한:', result['max_budget'])
    print('후보군 개수:', len(result['candidates']))

    for r in result['recommendations']:
        print(' -', r['model_code'], f'{r['price']:,}원')

    # 그래프 모양을 Mermaid로 변환
    print(build_graph().get_graph().draw_mermaid())