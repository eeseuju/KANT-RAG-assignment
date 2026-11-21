import os
import logging
from dotenv import load_dotenv


load_dotenv()


log_mode = os.getenv('LOGGING_MODE', 'info').lower()
log_level = logging.DEBUG if log_mode == 'debug' else logging.INFO


LOG_FORMAT = '%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d) - %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'


# force=True: 다른 라이브러리가 먼저 로깅을 설정했어도 이 설정으로 덮어씀
logging.basicConfig(
    level=log_level,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    force=True,
)


# 이름을 주면 그 이름의 로거, 안 주면 LOGGER_NAME 환경변수의 로거 반환
def get_logger(name: str | None = None) -> logging.Logger:
    logger_name = name or os.getenv('LOGGER_NAME', 'rag-api')
    return logging.getLogger(logger_name)


logger = get_logger()
