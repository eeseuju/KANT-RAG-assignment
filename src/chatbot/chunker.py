from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from shared.core.exceptions import BadRequestException, NotFoundException


# 서버를 src 폴더에서 띄우므로 data는 src/data를 가리킨다
DATA_DIR = Path('data').resolve()


# 조항이 한 청크에 온전히 남도록 하기 위해
# 문단 -> 줄바꿈 -> 문장 -> 어절 -> 글자 순으로 분할
SEPARATORS = ['\n\n', '\n', '. ', ' ', '']


# 확장자에 따라 PDF/텍스트 로더를 골라 문서 로드 (data 폴더 밖의 파일은 거부)
def load_document(file_path: str) -> list[Document]:
    path = Path(file_path).resolve()

    if not path.is_relative_to(DATA_DIR):
        raise BadRequestException('data 폴더 안의 문서만 사용할 수 있습니다.', error_code='INVALID_FILE_PATH')
    if not path.exists():
        raise NotFoundException(f'지정한 문서 파일을 찾을 수 없습니다.: {file_path}')

    loader = PyPDFLoader(str(path)) if path.suffix.lower() == '.pdf' else TextLoader(str(path), encoding='utf-8')

    return loader.load()


# 동일한 분할 규칙을 적용하는 단일 진입점
def _split(docs: list[Document], size: int, overlap: int) -> list[Document]:
    return RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS
    ).split_documents(docs)


# 청킹 사이즈(small/large)에 따른 분할 결과 비교
def preview_chunking(file_path: str, small_size: int, large_size: int, overlap: int) -> dict:
    raw_docs = load_document(file_path)
    result = {}

    # small은 청크가 작으니 overlap도 20자로 제한
    for name, size, ov in (('small', small_size, min(20, overlap)), ('large', large_size, overlap)):
        chunks = _split(raw_docs, size, ov)
        result[f'{name}_strategy'] = {
            'chunk_size': size,
            'count': len(chunks),
            'sample': chunks[0].page_content if chunks else '',
        }

    return result
