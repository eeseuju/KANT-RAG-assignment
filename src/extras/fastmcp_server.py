import asyncio
import sys

from fastmcp import Client, FastMCP

from recommend.hybrid_rrf import hybrid_rrf_search
from recommend.pipeline import BM25_WEIGHT, VECTOR_WEIGHT, run_personalized_pipeline
from recommend.schemas import UserActivityLog


mcp = FastMCP('reg-products')


# fastMCP 사용 시 docstring를 잘 작성해두면 AI 판단의 정확도를 높일 수도 있다. (프롬프트 역할)
@mcp.tool
def search_products(
    query: str, 
    category: str | None=None,
    max_budget: int | None=None,
    top_k: int = 5,
) -> list[dict]:

    '''
    한국어 IT·가전 상품 카탈로그(노트북, 모니터, 키보드 등)를 검색한다.
    모델코드(예: 16ZD90SP-KR0193)나 스펙(RTX4070, 64GB)이 들어간 구체적인 질의에 쓴다.
    category는 '노트북'처럼 정확한 카테고리명, max_budget은 원 단위 예산 상한이다.
    '''
    
    results = hybrid_rrf_search(
        keyword_query=query, semantic_query=query,
        bm25_weight=BM25_WEIGHT, 
        vector_weight=VECTOR_WEIGHT,
        top_k=top_k,
        category=category,
        max_budget=max_budget,
    )

    # Document 객체는 JSON으로 보낼 수 없어서 필요한 필드만 뽑는다.
    return [
        {
            'product_id': r['document'].metadata['product_id'],
            'model_code': r['document'].metadata['model_code'],
            'title': r['document'].metadata['title'],
            'price': r['document'].metadata['price'],
            'rrf_score': r['rrf_score'],
        }
        for r in results
    ]


@mcp.tool
def recommend_products(
    user_request: str,
    recent_searches: list[str] | None=None,
    preferred_category: str | None=None,
    max_budget: int | None=None,
    top_k: int = 3,
) -> list[dict]:

    '''
    고객의 자연어 요청과 최근 검색어로 상품을 추천하고 추천 사유까지 설명한다.
    "출장이 잦아서 가벼운 노트북 추천해줘."처럼 용도가 담긴 요청에 사용한다.
    LLM을 2번 호출하므로 search_products보다 느리다.
    '''

    log = UserActivityLog(
        recent_searches=recent_searches or [], 
        clicked_products=[],
        preferred_category=preferred_category,
        max_budget=max_budget
    )
    # FastAPI 기준 /personalized와 같은 파이프라인
    _, _, recommendations = run_personalized_pipeline(user_request, log, top_k)
    return recommendations


async def demo() -> None:
    # Client(mcp)는 서버를 같은 프로세스 안에서 직접 부른다. (툴 동작만 확인)
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print('등록된 툴:', [t.name for t in tools])
        print('search_products 인자:', list(next(t for t in tools if t.name == 'search_products').input_schema['properties']))

        found = await client.call_tool(
            'search_products', {'query': '16ZD90SP-KR0193 RTX4070 64GB', 'category': '노트북', 'top_k': 3}
        )
        for item in found.data:
            print(' -', item['model_code'], f"{item['price']:,}원", item['rrf_score'])

        recs = await client.call_tool(
            'recommend_products',
            {'user_request': '출장이 잦아서 가벼운 노트북 추천해줘.', 'recent_searches': ['가벼운 노트북'],
             'preferred_category': '노트북', 'max_budget': 1800000},
        )
        print('추천 개수:', len(recs.data))
        for item in recs.data:
            print(' -', item)


if __name__ == '__main__':
    if '--serve' in sys.argv:
        mcp.run()   # 기본은 studio, HTTP로 열려면 mcp.run(transport='http', port=8001)
    else:
        asyncio.run(demo())