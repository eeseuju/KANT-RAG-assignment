from typing import Generic, TypeVar
from fastapi import status


# 예외에 실리는 errors의 타입을 예외마다 다르게 지정하기 위해 제네릭 사용
# 실행에는 영향이 없고, IDE 자동완성과 정적 타입 검사에서 타입 오용을 잡는다.
T = TypeVar('T')


# 모든 애플리케이션 예외의 공통 부모 클래스
class SharedException(Exception, Generic[T]):
    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = 'BAD_REQUEST',
        errors: T | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.errors: T | None = errors


# errors 타입(T)을 호출하는 쪽이 정할 수 있게 열어 둔다.
class BadRequestException(SharedException[T]):
    def __init__(self, message: str, error_code: str = 'BAD_REQUEST', errors: T | None = None):
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=error_code,
            errors=errors,
        )


# 404는 부가 정보가 필요 없으므로 errors를 None으로 고정한다.
class NotFoundException(SharedException[None]):
    def __init__(self, message: str = '리소스를 찾을 수 없습니다.', error_code: str = 'NOT_FOUND'):
        super().__init__(
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code=error_code,
            errors=None,
        )
