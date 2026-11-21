from typing import Any, Protocol
import psycopg

from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy

from shared.core.config import settings
from shared.core.logger import get_logger


logger = get_logger(__name__)


# 설정된 프로바이더에 맞는 채팅 모델을 추상 타입으로 반환
def get_llm() -> BaseChatModel:
    return init_chat_model(
        model=settings.LLM_MODEL,
        model_provider=settings.LLM_PROVIDER,
        api_key=settings.API_KEY,
        reasoning_effort=settings.REASONING_EFFORT,
    )


# 임베딩 모델을 공통 인터페이스로 반환
def get_embeddings() -> Embeddings:
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.API_KEY,
    )


# 지정한 컬렉션의 벡터 스토어를 공통 인터페이스로 반환 (코사인 유사도, 메타데이터는 JSONB)
def get_vector_store(collection_name: str) -> VectorStore:
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=settings.DATABASE_URL,
        distance_strategy=DistanceStrategy.COSINE,
        use_jsonb=True,
    )


# DB 연결 객체가 갖춰야 할 최소 모양 (특정 드라이버에 묶이지 않음)
class DBConnection(Protocol):
    def __enter__(self) -> 'DBConnection': ...
    def __exit__(self, *args: Any) -> None: ...
    def cursor(self) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


# SQL을 직접 보내기 위한 연결 반환 (증분 해시 조회, BM25 코퍼스 로드에서 사용)
def get_raw_db_connection() -> DBConnection:
    # psycopg는 SQLAlchemy 방식 접두사(postgresql+psycopg://)를 모르므로 변환
    raw_dsn = settings.DATABASE_URL.replace('postgresql+psycopg://', 'postgresql://')
    return psycopg.connect(raw_dsn)
