from pydantic import BaseModel, Field, model_validator


# 청킹 전략 비교 요청
class ChunkPreviewRequest(BaseModel):
    file_path: str = Field(default='data/hr_policy.txt', description='대상 문서 경로')
    small_chunk_size: int = Field(default=100, ge=50, le=1000)
    large_chunk_size: int = Field(default=500, ge=100, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)

    # 필드끼리의 관계 검사: 어기면 splitter가 500 오류를 내기 전에 422로 방어
    @model_validator(mode='after')
    def _check_sizes(self):
        if self.small_chunk_size >= self.large_chunk_size:
            raise ValueError('small_chunk_size는 large_chunk_size보다 작아야 합니다.')
        if self.chunk_overlap >= self.large_chunk_size:
            raise ValueError('chunk_overlap은 large_chunk_size보다 작아야 합니다.')
        return self


# PGVector JSONB 컬럼에 저장할 사내 규정 표준 메타데이터
class PolicyMetadata(BaseModel):
    doc_id: str = Field(description='원본 문서 고유 식별자')
    department: str = Field(description='소관 부서')
    page: int = Field(default=1, description='원본 문서 페이지 번호')
    chunk_index: int = Field(description='문서 내 청크 순번')
    content_hash: str = Field(description='증분 인덱싱 판별을 위한 SHA-256 해시값')


# 문서 증분 인덱싱 요청
class IndexDocumentRequest(BaseModel):
    file_path: str = Field(default='data/hr_policy.txt', description='인덱싱할 문서 경로')
    doc_id: str = Field(default='hr_policy_2026', min_length=1, description='문서 고유 식별자')
    department: str = Field(default='인사팀', min_length=1, description='소관 부서명')
    chunk_size: int = Field(default=100, ge=100, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)

    @model_validator(mode='after')
    def _check_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError('chunk_overlap은 chunk_size보다 작아야 합니다.')
        return self