import re
import dspy

from shared.core.config import settings

# DSPy 모델 호출 : litellm
# DSPy는 프롬프트르 손으로 쓰지 않고 입출력과 채점 기준만 정의한다.
# 추론(reasoning) 계열은 temperature=1.0, max_tokens를 넉넉히 줘야 DSPy가 거부하지 않는다.
lm = dspy.LM(
    f'openai/{settings.LLM_MODEL}',
    api_key=settings.API_KEY,
    temperature=1.0,
    max_tokens=16000,
)
dspy.configure(lm=lm)


# 1) Signature
class RewriteQuery(dspy.Signature):

    user_request: str = dspy.InputField(desc='고객의 현재 자연어 요청')
    recent_searches: str = dspy.InputField(desc='최근 검색어')
    clicked_products: str = dspy.InputField(desc='최근 클릭한 상품명')
    
    keyword_query: str = dspy.OutputField(
        desc='BM25적용: 활동 로그에 나온 모델, 브랜드, 스펙 핵심 명사만 공백으로 구분'
    )
    semantic_query: str = dspy.OutputField(
        desc='벡터검색용: 사용 시나리오를 서술형 문장으로 반환'
    )
    intent_summary: str = dspy.OutputField(
        desc='활동 로그와 요청을 합친 구매의도 1줄 요약'
    )


# 2) Module
rewriter = dspy.Predict(RewriteQuery)


# 3) Metric: (예시, 예측, trace) 형태로 출력
MODEL_CODE = re.compile(r'[A-Z0-9]{4,}[A-Z0-9\-]*-KR\d{4}')

def metric(example, pred, trace=None) -> float:
    wanted = set(MODEL_CODE.findall(example.recent_searches + ' ' + example.clicked_products))
    code_score = sum(c in pred.keyword_query for c in wanted) / len(wanted) if wanted else 1.0

    # 키워드 질의에 분류어가 섞이면 같은 분류의 비슷한 상품이 후보를 채워 정답이 밀린다.
    category_score = 0.0 if example.category in pred.keyword_query else 1.0
    return 0.5 * code_score + 0.5 * category_score


# 학습 예시
def _ex(request: str, searches: str, clicked: str, category: str) -> dspy.Example:
    return dspy.Example(
        user_request=request, recent_searches=searches, clicked_products=clicked, category=category
        ).with_inputs('user_request', 'recent_searched', 'clicked_products')

TRAINSET = [
    _ex('가벼운 노트북 추천해줘', '16ZD90SP-KR0193, 그램 프로', 'LG전자 그램 프로 16 [16ZD90SP-KR0193]', '노트북'),
    _ex('게이밍도 되는 얇은 노트북', 'GU605MV-KR0057', 'ASUS ROG 제피러스 G16 [GU605MV-KR0057]', '노트북'),
    _ex('4K 모니터 추천', '27UQ850V-KR0002, 피벗 모니터', 'LG전자 울트라파인 4K [27UQ850V-KR0002]', '모니터'),
    _ex('도킹스테이션 추천', 'TS4-US-AMZ-KR0008', '칼디짓 TS4 [TS4-US-AMZ-KR0008]', '도킹스테이션'),
]

TEST = _ex(
    '백팩에 넣고 다닐 고사양 노트북 추천해줘',
    '16ZD90SP-KR0193, RTX4070 64GB 노트북, UX3405MA-KR0089',
    'LG전자 그램 프로 16 [16ZD90SP-KR0193], ASUS 젠북 14 OLED [UX3405MA-KR0089]',
    '노트북',
)

def run_once(module, example) -> dspy.Prediction:
    return module(
        user_request=example.user_request,
        recent_searches=example.recent_searches,
        clicked_products=example.clicked_products,
    )


if __name__ == '__main__':
    before = run_once(rewriter, TEST)
    print('[최적화 전] keyword_query:', before.keyword_query)
    print('[최적화 후] score:', metric(TEST, before))

    # 4) Optimizer
    optimizer = dspy.BootstrapFewShot(
        metric=metric, metric_threshold=1.0, max_bootstrapped_demos=2, max_labeled_demos=0)
    optimized = optimizer.compile(rewriter, trainset=TRAINSET)

    after = run_once(optimized, TEST)
    print('[최적화 후] keyword_query:', after.keyword_query)
    print('[최적화 후] 점수:', metric(TEST, after))
    print('프롬프트에 들어간 few-shot 예시 수:', len(optimized.demos))