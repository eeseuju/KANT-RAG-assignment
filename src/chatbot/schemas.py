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
