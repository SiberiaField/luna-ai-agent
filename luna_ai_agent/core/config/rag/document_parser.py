from pydantic import BaseModel, Field


class DocumentParserSettings(BaseModel):
    pdf_parsing_workers: int | None = Field(
        default=None,
        ge=1,
        description="Number of worker processes for PDF parsing.",
    )

    multiprocessing_pages_threshold: int = Field(
        default=100,
        ge=0,
        description="Minimum number of document (.doc, .docx, .pdf) pages required to enable multiprocessing.",
    )
