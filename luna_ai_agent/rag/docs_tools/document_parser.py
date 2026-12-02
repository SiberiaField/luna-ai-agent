from pathlib import Path
from multiprocessing import pool

import pymupdf

from luna_ai_agent.core.config.rag.document_parser import DocumentParserSettings


_PDF_DOCUMENT = None


def _init_pdf_worker(path: str) -> None:
    """Opens PDF document in each worker process."""
    global _PDF_DOCUMENT
    _PDF_DOCUMENT = pymupdf.open(path)


def _parse_pdf_page(page_number: int) -> tuple[int, str]:
    """Extracts text from a PDF page."""
    page = _PDF_DOCUMENT.load_page(page_number)
    return page_number, page.get_text()


class DocumentParser:

    SUPPORTED_TEXT_EXTENSIONS = {
        "",
        ".txt",
        ".md",
        ".rst",
        ".csv",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".html",
        ".htm",
        ".py",
        ".js",
        ".ts",
        ".java",
        ".go",
        ".sql",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".fa"
    }

    PDF_EXTENSIONS = {".pdf"}

    WORD_EXTENSIONS = {".doc", ".docx"}

    def __init__(self, settings: DocumentParserSettings):
        self._settings = settings

    def parse_docs(self, path: str | Path) -> list[str]:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(file for file in path.rglob("*") if file.is_file())
        else:
            raise ValueError(f"Unsupported path: {path}")

        documents = []

        for file in files:
            extension = file.suffix.lower()

            if extension in self.SUPPORTED_TEXT_EXTENSIONS:
                documents.append(self._parse_text(file))

            elif extension in self.PDF_EXTENSIONS:
                documents.append(self._parse_pdf(file))

            elif extension in self.WORD_EXTENSIONS:
                # Skip word files because they are not supported yet
                # TODO: documents.append(self._parse_word(file))
                continue

            else:
                # Skip unsupported file formats.
                continue

        return documents

    @staticmethod
    def _parse_text(path: Path) -> str:
        """Reads a text document."""
        return path.read_text(encoding="utf-8")

    def _parse_pdf(self, path: Path) -> str:
        """
        Extracts text from a PDF file using multiprocessing if number of pages in pdf >= self._multiprocessing_pages_threshold.

        Returns:
            Extracted text from all PDF pages in their original order.
        """
        with pymupdf.open(path) as doc:
            page_count = doc.page_count

        if page_count == 0:
            return ""
        elif page_count >= self._settings.multiprocessing_pages_threshold:
            with pool.Pool(
                processes=self._settings.pdf_parsing_workers,
                initializer=_init_pdf_worker,
                initargs=(str(path),)
            ) as process_pool:
                results = process_pool.map(_parse_pdf_page, range(page_count))

            return "\n".join(text for _, text in results)
        else:
            return "\n".join([page.get_text() for page in doc])

    @staticmethod
    def _parse_word(path: Path) -> str:
        """Placeholder for Word document parsing."""
        raise NotImplementedError("Word parsing is not implemented yet.")
