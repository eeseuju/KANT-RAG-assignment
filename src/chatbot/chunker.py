import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from shared.core.exceptions import BadRequestException, NotFoundException

from chatbot.schemas import PolicyMetadata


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


# 청크 본문의 SHA-256 해시 (증분 인덱싱에서 변경 여부를 판별하는 키)
def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# 문서를 청킹하고 표준 메타데이터(문서ID/부서/페이지/순번/해시)를 붙여 반환
def split_and_enrich(file_path: str, doc_id: str, department: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    chunks = _split(load_document(file_path), chunk_size, chunk_overlap)
    enriched: list[Document] = []

    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        meta = PolicyMetadata(
            doc_id=doc_id,
            department=department,
            page=chunk.metadata.get('page', 0) + 1,  # PDF 페이지는 0부터 시작, 텍스트는 page가 없어 1
            chunk_index=idx,
            content_hash=compute_sha256(text),
        )
        enriched.append(Document(page_content=text, metadata=meta.model_dump()))

    return enriched
