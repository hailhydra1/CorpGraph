import asyncio
import hashlib
from pathlib import Path

from corpgraph.ch import CompaniesHouseClient
from corpgraph.filings.history import fetch_filing
from corpgraph.models import DocumentFormat, DocumentInfo, FilingDocument

PDF = "application/pdf"
# Accounts filed as inline XBRL are served as XHTML.
XHTML = "application/xhtml+xml"
FORMATS = {"pdf": PDF, "xhtml": XHTML}
_SUFFIX = {PDF: ".pdf", XHTML: ".xhtml"}


class NoDocumentError(Exception):
    """The filing exists but has no document (e.g. an annotation entry)."""


class FormatUnavailableError(Exception):
    """The document exists but not in the requested format."""

    def __init__(self, requested: str, available: list[str]) -> None:
        super().__init__(f"No {requested} version; available: {', '.join(available) or 'none'}")
        self.requested = requested
        self.available = available


async def fetch_document_info(client: CompaniesHouseClient, document_id: str) -> DocumentInfo:
    """Document API metadata. Raises NotFoundError if Companies House has no such document."""
    raw = await client.get_document_json(document_id)
    return DocumentInfo(
        document_id=document_id,
        company_number=raw.get("company_number"),
        category=raw.get("category"),
        pages=raw.get("pages"),
        significant_date=raw.get("significant_date"),
        created_at=raw.get("created_at"),
        formats=[
            DocumentFormat(content_type=content_type, content_length=detail.get("content_length"))
            for content_type, detail in (raw.get("resources") or {}).items()
        ],
    )


async def fetch_filing_document(
    client: CompaniesHouseClient, company_number: str, transaction_id: str
) -> FilingDocument:
    """A filing together with its document's metadata.

    Raises ValueError for a malformed number or id, NotFoundError if the filing (or its document)
    does not exist, and NoDocumentError if the filing has no document.
    """
    filing = await fetch_filing(client, company_number, transaction_id)
    if filing.document_id is None:
        raise NoDocumentError(f"Filing {transaction_id} has no document.")
    return FilingDocument(
        filing=filing, document=await fetch_document_info(client, filing.document_id)
    )


class DocumentStore:
    """Downloaded documents on disk. A filing never changes, so a document is fetched once and
    kept; there is no expiry.

    Files are named by a hash of the document id: ids are case-sensitive base64, which would
    collide on a case-insensitive file system such as Windows'.
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._locks: dict[Path, asyncio.Lock] = {}

    def path_for(self, document_id: str, content_type: str) -> Path:
        name = hashlib.sha256(document_id.encode()).hexdigest()[:40]
        return self._root / f"{name}{_SUFFIX[content_type]}"

    def is_cached(self, document_id: str, content_type: str) -> bool:
        return self.path_for(document_id, content_type).exists()

    async def get(self, client: CompaniesHouseClient, info: DocumentInfo, fmt: str) -> Path:
        """The local file for one format of a document, downloading it first if needed.

        `fmt` is a key of FORMATS. Raises FormatUnavailableError (without calling Companies House)
        if the metadata says the document has no such format.
        """
        content_type = FORMATS[fmt]
        if not info.has_format(content_type):
            raise FormatUnavailableError(fmt, _available(info))
        path = self.path_for(info.document_id, content_type)
        # One download per file at a time: a second request for the same document waits for it.
        lock = self._locks.setdefault(path, asyncio.Lock())
        async with lock:
            if not path.exists():
                await client.download_document(info.document_id, content_type, path)
        return path


def _available(info: DocumentInfo) -> list[str]:
    return [name for name, content_type in FORMATS.items() if info.has_format(content_type)]
