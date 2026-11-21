import os
from dotenv import load_dotenv


load_dotenv()


# 환경변수 누락 시 작업 중단
def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f'환경변수 {name}가 설정되지 않았습니다.')
    return value


class Settings:

    # LLM 모델 설정
    API_KEY: str = _require('OPENAI_API_KEY')
    EMBEDDING_MODEL: str = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small')
    LLM_PROVIDER: str = os.getenv('LLM_PROVIDER', 'openai')
    LLM_MODEL: str = os.getenv('LLM_MODEL', 'gpt-6-luna')
    REASONING_EFFORT: str = os.getenv('REASONING_EFFORT', 'low')

    # PostgreSQL (PGVector) 접속 정보
    DATABASE_URL: str = _require('DATABASE_URL')

    # 도메인별 컬렉션 분리
    CHATBOT_COLLECTION: str = os.getenv('CHATBOT_COLLECTION', 'company_policies')
    RECOMMEND_COLLECTION: str = os.getenv('RECOMMEND_COLLECTION', 'product_catalog')


settings = Settings()