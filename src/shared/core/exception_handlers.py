from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from shared.core.exceptions import SharedException
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse


logger = get_logger(__name__)


# APIResponse를 JSON 응답으로 바꾸는 공통 도우미
def _json(status_code: int, dto: APIResponse) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=dto.model_dump(mode='json'))


def register_exception_handlers(app: FastAPI) -> None:

    # 1단계: 의도적으로 던진 비즈니스 예외
    @app.exception_handler(SharedException)
    async def shared_exception_handler(request: Request, exc: SharedException):
        logger.warning('비즈니스 예외 [%s]: %s (path: %s)', exc.error_code, exc.message, request.url.path)
        return _json(exc.status_code, APIResponse.fail(code=exc.error_code, message=exc.message, errors=exc.errors))

    # 2단계: 요청 입력값 검증 실패 -> 필드별 에러로 정리해서 422
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        errors_map: dict[str, list[str]] = {}

        for err in exc.errors():
            loc = '.'.join(str(item) for item in err['loc'] if item != 'body')
            errors_map.setdefault(loc or 'non_field_errors', []).append(err['msg'])

        return _json(
            422,
            APIResponse.fail(
                code='REQUEST_VALIDATION_ERROR',
                message='요청 입력값 검증에 실패했습니다.',
                errors=errors_map,
            ),
        )

    # 3단계: 없는 주소(404), 미허용 메서드(405) 같은 기본 에러도 표준 변환
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        return _json(exc.status_code, APIResponse.fail(code=f'HTTP_{exc.status_code}', message=str(exc.detail)))

    # 3단계: 예상 못 한 시스템 오류 -> 상세는 로그에만 남기고 500
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception('미처리 시스템 오류 발생 (path: %s): %s', request.url.path, exc)
        return _json(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            APIResponse.fail(
                code='INTERNAL_SERVER_ERROR',
                message='서버 내부 오류가 발생했습니다. 관리자에게 문의해주세요.',
            ),
        )
