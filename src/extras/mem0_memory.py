import os
from pathlib import Path

# mem0 import 전에 설정해야 익명 통계 전송이 꺼진다.
os.environ.setdefault('MEM0_TELEMETRY', 'False')
from mem0 import Memory

from shared.core.config import settings


STORE_DIR = Path(__file__).parent / '.mem0_qdrant'

config = {
    'llm': {
        'provider': 'openai',
        # mem0는 모델 이름으로 "추론 모델인지"를 추측하는데 이 프로젝트의 모델명은 목록에 없다.
        # 그대로 두면 추론 모델이 거부하는 max_tokens를 보내 400 에러가 나서 직접 알려줘야 한다.
        'config': {'model': settings.LLM_MODEL, 'api_key': settings.API_KEY, 'is_reasoning_model': True},
    },
    'embedder': {
        'provider': 'openai',
        'config': {'model': settings.EMBEDDING_MODEL, 'api_key': settings.API_KEY},
    },
    'vector_store': {
        'provider': 'qdrant',
        'config': {
            'collection_name': 'user_memories', 
            'path': str(STORE_DIR),
            'embedding_model_dims': 1536,   # 임베딩 모델과 맞춘다. (text-embedding-3-small=1536)
            'on_disk': True
        },
    }
}

memory = Memory.from_config(config)

def result_texts(res: dict) -> list[str]:
    return [r['memory'] for r in res.get('results', [])]


if __name__ == '__main__':
    user, other = 'demo-user-a', 'demo-user-b'

    # 1) 대화를 통째로 넣으면 LLM이 저장할만한 사실만 골라낸다.
    memory.add(
        [
            {'role': 'user', 'content': '출장이 잦아서 백팩에 넣고 다니니까 1.2kg 이하 노트북이 좋아. 예산은 180만 원이야.'},
            {'role': 'assistant', 'content': '알겠습니다. 가벼운 노트북 위주로 찾아볼게요.'},
            {'role': 'user', 'content': '그리고 로컬 LLM이랑 도커를 돌려서 RAM은 64GB 이상이면 좋겠어.'},
        ],
        user_id=user,
    )

    # 2) 같은 사용자로 검색하면 방금 말한 선호하는 내용이 나온다.
    mine = result_texts(memory.search('이 사용자가 선호하는 노트북 조건', filters={'user_id': user}))
    print('[user-a 기억]')
    for t in mine:
        print(' -', t)

    # 3) 다른 사용자로 검색하면 비어 있어야 한다. (user_id 기억 격리 확인용)
    others = result_texts(memory.search('이 사용자가 선호하는 노트북 조건', filters={'user_id': other}))
    print('[user-b 기억]', others)
    assert mine and not others, '기억 저장/격리 확인 실패'
    memory.vector_store.client.close()  # 닫지 않으면 종료 시 에러 로그 발생