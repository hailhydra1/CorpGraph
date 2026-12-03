"""Page triage: which pages of an accounts PDF are worth extracting for a question.

Extraction (Docling, 6.3) is slow, and reading a whole 200-page annual report to find one note
is wasteful. Triage ranks the pages first, cheapest evidence first, behind one interface
(`TriageStrategy.rank`):

    (a) outline    bookmarks name the section (free). In a document of more than
                   CONTENTS_LOOKUP_OVER_PAGES pages a printed contents page may name it too (for a
                   scan the first pages are read by OCR to find it)
    (b) text_layer keyword scan of the pages that already have a text layer (free)
    (c) fast_ocr   low-resolution OCR of image-only pages, scored on the same keywords (slow)

The chain runs them in that order and stops at the first one that is *confident*. When (a) names a
section of more than a few pages ("Notes to the financial statements"), (b) and (c) look only
inside it, which is what keeps OCR to a handful of pages instead of all of them; if they find
nothing in the section they widen to the whole document. Neighbouring pages are added to the
result, since notes and tables run across page breaks. (d), a vision model classifying page
thumbnails, is optional in the plan and is not built.

The one number that shapes all of this: OCR costs seconds per page (see ocr.py), so (c) reads
at most `max_ocr_pages` pages and stops at the first strong hit.
"""

import argparse
import asyncio
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pypdfium2 as pdfium

from corpgraph.filings.inventory import (
    inventory_pdf,
    parse_contents_page,
    parse_scanned_contents,
)
from corpgraph.models.inventory import ContentsEntry, ContentsPage, PageInventory
from corpgraph.models.qa import Period, QuestionPlan
from corpgraph.models.triage import PageCandidate, StrategyName, StrategyRun, TriageOutcome
from corpgraph.qa.cancel import check
from corpgraph.qa.ocr import OCR_SCALE, OcrEngine, crop_header, default_engine, render_page
from corpgraph.qa.targets import TriageTarget, collapse, heading_hit, score_page, target_for
from corpgraph.tracing import traced_step

DEFAULT_MAX_OCR_PAGES = 40
# The contents page is used to find a section only in documents longer than this. On 21 scanned
# filings of 7-66 pages the 8.3 ablation found it cost pages (fast OCR alone found 64 of 66
# answer pages, the chain that used it 54); on one 236-page scan it saved about ten minutes of
# OCR (EVALS.md 6.2). Nothing in between was measured, so where the line sits is a judgement.
CONTENTS_LOOKUP_OVER_PAGES = 100
# A scan's contents page is looked for by OCR in this many first pages: annual reports start with
# a cover and a highlights page, so the contents can be on page 6 (Tesco PLC 2026).
CONTENTS_OCR_PAGES = 8
# A section this short or shorter is taken as the answer; a longer one only narrows the search.
SMALL_SECTION = 3
# A contents line with no end page and nothing after it: assume the section runs this long.
LAST_SECTION_PAGES = 10
# Printed page numbers are shifted from PDF positions by a cover, an auditor's page, ...
MAX_OFFSET = 8
MAX_OCR_VERIFY = 4
# A section's heading is looked for in the first lines of its first page.
HEADING_LINES = 15
MAX_CANDIDATES = 10
# A header strip costs about a quarter of a full page of OCR, so this many strips may be read
# per full page of budget when the pages do not fit in the budget (see OcrStrategy).
HEADER_STRIPS_PER_PAGE = 6
# Enough budget left to be worth a header scan instead of just reading the first pages.
MIN_HEADER_BUDGET = 8


class OcrCache(Protocol):
    """OCR results of ONE document saved across triage runs, each with what it cost to make.
    `kind` is "page" (the whole page) or "strip" (its title strip)."""

    def get(self, kind: str, page: int) -> tuple[str, float] | None: ...

    def put(self, kind: str, page: int, text: str, seconds: float) -> None: ...


class PageReader:
    """Text of the pages of one PDF: the text layer where there is one, otherwise OCR (if there
    is an engine). Reads are cached, so a page OCR'd by one strategy is free for the next, and
    `ocr_seconds` says what OCR cost.

    With a `cache`, a page read in an earlier run is not OCR'd again, and is charged the seconds
    it took then: the 8.3 ablation compares strategies on the same text at the same cost."""

    def __init__(
        self,
        path: str | Path,
        inventory: PageInventory,
        engine: OcrEngine | None = None,
        *,
        scale: float = OCR_SCALE,
        cancel: threading.Event | None = None,
        cache: OcrCache | None = None,
    ) -> None:
        self._document = pdfium.PdfDocument(str(path))
        self._cancel = cancel
        self._cache = cache
        self._inventory = inventory
        self.engine = engine
        self._scale = scale
        self._text: dict[int, str] = {}
        self._header: dict[int, str] = {}
        self.ocr_seconds: dict[int, float] = {}
        self.header_seconds: dict[int, float] = {}

    def close(self) -> None:
        self._document.close()

    def __enter__(self) -> "PageReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def can_ocr(self) -> bool:
        return self.engine is not None

    def has_text_layer(self, page: int) -> bool:
        return self._inventory.pages[page - 1].has_text_layer

    def header(self, page: int) -> str | None:
        """The text of the top of an image-only page (its title lines), read by OCR on the cropped
        strip: cheaper than the whole page. A page already read whole answers from that."""
        if page in self._text:
            return self._text[page]
        if page in self._header:
            return self._header[page]
        if self.engine is None:
            return None
        self._header[page], self.header_seconds[page] = self._ocr("strip", page)
        return self._header[page]

    def _ocr(self, kind: str, page: int) -> tuple[str, float]:
        """OCR a page or its title strip: the text and the seconds it took (render included)."""
        check(self._cancel)
        if self._cache and (saved := self._cache.get(kind, page)) is not None:
            return saved
        assert self.engine is not None
        started = time.perf_counter()
        image = render_page(self._document, page, self._scale)
        text = self.engine.read(crop_header(image) if kind == "strip" else image)
        seconds = time.perf_counter() - started
        if self._cache:
            self._cache.put(kind, page, text, seconds)
        return text, seconds

    def text(self, page: int) -> str | None:
        """The page's text, or None when it has no text layer and there is no OCR engine."""
        if page in self._text:
            return self._text[page]
        if self.has_text_layer(page):
            pdf_page = self._document[page - 1]
            try:
                textpage = pdf_page.get_textpage()
                try:
                    text = textpage.get_text_range()
                finally:
                    textpage.close()
            finally:
                pdf_page.close()
        elif self.engine is not None:
            text, self.ocr_seconds[page] = self._ocr("page", page)
        else:
            return None
        self._text[page] = text
        return text


@dataclass
class TriageContext:
    inventory: PageInventory
    reader: PageReader
    target: TriageTarget
    # Pages the scanning strategies are limited to (set by the chain after the outline found a
    # section), None for the whole document.
    scope: frozenset[int] | None = None
    # Pages never scored: contents pages mention every heading and would outrank the real ones.
    skip: set[int] = field(default_factory=set)
    max_ocr_pages: int = DEFAULT_MAX_OCR_PAGES

    def candidates_pool(self, pages: list[int]) -> list[int]:
        return [p for p in pages if p not in self.skip and (self.scope is None or p in self.scope)]


class TriageStrategy(Protocol):
    name: StrategyName
    # True for a strategy that finds where a section is rather than the answer page itself.
    narrows: bool

    def rank(self, ctx: TriageContext) -> StrategyRun: ...


def _timed(ctx: TriageContext, name: StrategyName, body) -> StrategyRun:  # type: ignore[no-untyped-def]
    started = time.perf_counter()
    before = set(ctx.reader.ocr_seconds)
    headers_before = len(ctx.reader.header_seconds)
    run = StrategyRun(strategy=name)
    body(run)
    run.seconds = round(time.perf_counter() - started, 3)
    run.pages_ocrd = sorted(set(ctx.reader.ocr_seconds) - before)
    run.headers_read = len(ctx.reader.header_seconds) - headers_before
    run.scope = None if ctx.scope is None else sorted(ctx.scope)
    run.candidates = run.candidates[:MAX_CANDIDATES]
    return run


def _first_lines(text: str, count: int = HEADING_LINES) -> str:
    return " ".join([line for line in text.splitlines() if line.strip()][:count])


# --- (a) outline / contents -------------------------------------------------------------------


@dataclass
class _Section:
    title: str
    first: int
    last: int
    specific: bool


def _title_match(title: str, target: TriageTarget) -> bool | None:
    """True for a specific section, False for a broad one, None when the title is neither."""
    collapsed = collapse(title)
    if any(collapse(t) in collapsed for t in target.titles):
        return True
    if any(collapse(t) in collapsed for t in target.generic_titles):
        return False
    return None


class OutlineStrategy:
    """Bookmarks first. Then, only in a long document (see CONTENTS_LOOKUP_OVER_PAGES), the
    printed contents page, which for a scan is read by OCR from the first pages. Finds a section,
    not a page: the pages of the section are the candidates, first page best."""

    name: StrategyName = "outline"
    narrows = True

    def rank(self, ctx: TriageContext) -> StrategyRun:
        return _timed(ctx, self.name, lambda run: self._rank(ctx, run))

    def _rank(self, ctx: TriageContext, run: StrategyRun) -> None:
        sections = self._from_bookmarks(ctx)
        verified = True
        source = "bookmarks"
        if not sections and ctx.inventory.page_count > CONTENTS_LOOKUP_OVER_PAGES:
            source = "contents page"
            sections, verified = self._from_contents(ctx, run)
        elif not sections and ctx.inventory.contents_page:
            # Not used to find a section, but it names every heading, so it is never scored.
            ctx.skip.add(ctx.inventory.contents_page.page)
        if not sections:
            run.notes.append("No bookmark or contents entry names a section for this question.")
            if ctx.inventory.page_count <= CONTENTS_LOOKUP_OVER_PAGES:
                run.notes.append(
                    "A contents page is only used to find a section in documents of more than "
                    f"{CONTENTS_LOOKUP_OVER_PAGES} pages."
                )
            return
        # Specific sections beat broad ones; a broad one is only used when there is no specific.
        if any(s.specific for s in sections):
            sections = [s for s in sections if s.specific]
        best: dict[int, PageCandidate] = {}
        for section in sections:
            for page in range(section.first, section.last + 1):
                score = (2.0 if section.specific else 1.0) - 0.01 * (page - section.first)
                if page not in best or score > best[page].score:
                    best[page] = PageCandidate(
                        page=page,
                        score=round(score, 2),
                        reason=f"in the '{section.title}' section ({source})",
                    )
        run.candidates = sorted(best.values(), key=lambda c: (-c.score, c.page))
        run.section_pages = sorted(best)
        run.confident = verified
        if not verified:
            run.notes.append(
                "The contents page's printed page numbers could not be matched to PDF pages, so "
                "these pages are a guess (printed number taken as the PDF page)."
            )

    def _from_bookmarks(self, ctx: TriageContext) -> list[_Section]:
        inventory = ctx.inventory
        entries = [e for e in inventory.outline if e.page]
        sections = []
        for i, entry in enumerate(entries):
            specific = _title_match(entry.title, ctx.target)
            if specific is None:
                continue
            last = inventory.page_count
            for later in entries[i + 1 :]:
                if later.level <= entry.level:  # the next bookmark at this level or above
                    last = max(entry.page, later.page - 1)  # type: ignore[type-var,operator]
                    break
            sections.append(_Section(entry.title, entry.page, last, specific))  # type: ignore[arg-type]
        return sections

    def _from_contents(self, ctx: TriageContext, run: StrategyRun) -> tuple[list[_Section], bool]:
        inventory = ctx.inventory
        contents = inventory.contents_page or self._read_contents_by_ocr(ctx, run)
        if contents is None:
            run.notes.append("No bookmarks and no contents page that could be read.")
            return [], False
        ctx.skip.add(contents.page)
        entries = contents.entries
        matched = [(i, _title_match(e.title, ctx.target)) for i, e in enumerate(entries)]
        matched = [(i, specific) for i, specific in matched if specific is not None]
        if not matched:
            return [], False
        first_entry = entries[matched[0][0]]
        offset = self._find_offset(ctx, contents, first_entry)
        verified = offset is not None
        shift = offset or 0
        if offset is not None:
            run.notes.append(
                f"Contents entry '{first_entry.title}' (printed page {first_entry.printed_page}, "
                f"listed on PDF page {contents.page}) matched to PDF page "
                f"{first_entry.printed_page + offset}."
            )
        sections = []
        for i, specific in matched:
            entry = entries[i]
            first = entry.printed_page + shift
            if first > inventory.page_count:
                continue
            last = self._printed_end(entries, i) + shift
            sections.append(
                _Section(
                    entry.title, first, min(max(last, first), inventory.page_count), bool(specific)
                )
            )
        return sections, verified and bool(sections)

    @staticmethod
    def _printed_end(entries: list[ContentsEntry], i: int) -> int:
        entry = entries[i]
        if entry.printed_end_page:
            return entry.printed_end_page
        if i + 1 < len(entries):
            return max(entry.printed_page, entries[i + 1].printed_page - 1)
        return entry.printed_page + LAST_SECTION_PAGES - 1

    @staticmethod
    def _read_contents_by_ocr(ctx: TriageContext, run: StrategyRun) -> ContentsPage | None:
        """A scan has no text for the inventory to find a contents page in, so read the first
        pages by OCR until one parses. Costs a few pages of OCR, and pays off by turning a
        whole-document search into a section."""
        pages = ctx.inventory.pages[:CONTENTS_OCR_PAGES]
        front = [p.number for p in pages if not p.has_text_layer]
        if not front or not ctx.reader.can_ocr:
            return None
        titles = (*ctx.target.titles, *ctx.target.generic_titles)
        for number in front:
            text = ctx.reader.text(number) or ""
            parsed = parse_contents_page(number, text) or parse_scanned_contents(
                number, text, titles
            )
            if parsed:
                return parsed
        run.notes.append(
            f"No contents page among the first {len(front)} scanned pages (read by OCR)."
        )
        return None

    @staticmethod
    def _find_offset(
        ctx: TriageContext, contents: ContentsPage, entry: ContentsEntry
    ) -> int | None:
        """How far the PDF's page numbers sit from the printed ones, found by looking for the
        entry's title in the first lines of the page it should be on. Tries 0, 1, 2, ...; None
        when it is not found (or, for a scan, after MAX_OCR_VERIFY pages of OCR)."""
        wanted = collapse(entry.title)
        ocr_tries = 0
        for offset in range(MAX_OFFSET + 1):
            page = entry.printed_page + offset
            if page > ctx.inventory.page_count:
                break
            if page == contents.page:
                continue
            if not ctx.reader.has_text_layer(page):
                if not ctx.reader.can_ocr:
                    continue
                if page not in ctx.reader.ocr_seconds:
                    if ocr_tries >= MAX_OCR_VERIFY:
                        break
                    ocr_tries += 1
            text = ctx.reader.text(page)
            if text and wanted in collapse(_first_lines(text)):
                return offset
        return None


# --- (b) text-layer keyword scan --------------------------------------------------------------


class TextLayerStrategy:
    name: StrategyName = "text_layer"
    narrows = False

    def rank(self, ctx: TriageContext) -> StrategyRun:
        return _timed(ctx, self.name, lambda run: self._rank(ctx, run))

    def _rank(self, ctx: TriageContext, run: StrategyRun) -> None:
        pages = ctx.candidates_pool(ctx.inventory.text_pages)
        if not pages:
            run.notes.append("No pages with a text layer to scan.")
            return
        run.candidates = _scored(ctx, pages)
        _judge(ctx, run, f"Scanned {len(pages)} pages with a text layer.")


# --- (c) fast OCR keyword scan ----------------------------------------------------------------


class OcrStrategy:
    """Low-resolution OCR of image-only pages, scored on the same keywords as (b). Bounded: it
    reads at most `ctx.max_ocr_pages` pages not read before.

    When the pages fit in the budget, or for notes-type questions (read from the back), they are
    read in order and the scan stops at the first strong hit (twice the confident score). When
    they do not fit, reading the first N pages would only ever see the front of the document
    (the strategic report, never the statements), so a header scan is used instead: OCR of just
    the top of each page (about a quarter of the cost of the whole page) finds the pages whose
    title is one of the target's ("Group income statement"), and only those are read in full and
    scored. The title is the signal that separates a statement from the notes and the glossary
    that merely mention it."""

    name: StrategyName = "fast_ocr"
    narrows = False

    def rank(self, ctx: TriageContext) -> StrategyRun:
        return _timed(ctx, self.name, lambda run: self._rank(ctx, run))

    def _rank(self, ctx: TriageContext, run: StrategyRun) -> None:
        pages = ctx.candidates_pool(ctx.inventory.image_only_pages)
        if not pages:
            run.notes.append("No image-only pages to OCR.")
            return
        if not ctx.reader.can_ocr:
            run.notes.append(f"{len(pages)} pages need OCR but no OCR engine is available.")
            return
        if ctx.target.scan_from_back:
            pages = pages[::-1]
        reader = ctx.reader
        budget = ctx.max_ocr_pages
        unread = sum(1 for p in pages if p not in reader.ocr_seconds)
        scored: dict[int, PageCandidate] = {}
        visited: set[int] = set()
        used = 0

        def visit(page: int) -> int:
            """Read and score a page; returns its score."""
            nonlocal used
            if page not in reader.ocr_seconds:
                used += 1
            visited.add(page)
            score, matched = score_page(reader.text(page) or "", ctx.target)
            if score:
                scored[page] = PageCandidate(page=page, score=score, reason=_why(matched))
            return score

        strong = 2 * ctx.target.min_score
        stopped_early = False
        detail = ""
        header_scan = (
            ctx.target.use_headings
            and not ctx.target.scan_from_back
            and unread > budget
            and budget >= MIN_HEADER_BUDGET
        )
        if not header_scan:
            for index, page in enumerate(pages):
                if page not in reader.ocr_seconds and used >= budget:
                    continue
                if visit(page) >= strong:
                    stopped_early = index < len(pages) - 1
                    break
            left_unread = len(pages) - len(visited)
            detail = f"Read {len(visited)} of {len(pages)} image pages by OCR"
            if stopped_early:
                detail += " (stopped at the first strong hit)"
            elif left_unread:
                detail += f" (page budget of {budget} reached)"
        else:
            # The pages do not fit in the budget. Read the title strip of (nearly) every page,
            # then read in full only the pages whose title is one of the target's.
            strips = budget * HEADER_STRIPS_PER_PAGE
            thinned = pages
            if len(pages) > strips:
                step = len(pages) / strips
                thinned = [pages[int(i * step)] for i in range(strips)]
            titled = [p for p in thinned if heading_hit(reader.header(p) or "", ctx.target.titles)]
            for page in titled[:budget]:
                visit(page)
            detail = (
                f"Read the title strip of {len(thinned)} of {len(pages)} image pages; "
                f"{len(titled)} have a title for this question"
            )
            if len(titled) > budget:
                detail += f", the first {budget} were read in full"
            if not titled:
                detail += ", so the first pages were read in full instead"
                for page in pages:
                    if used >= budget:
                        break
                    visit(page)
        run.candidates = sorted(scored.values(), key=lambda c: (-c.score, c.page))
        _judge(ctx, run, detail + ".")


def _why(matched: list[str]) -> str:
    return "matches " + ", ".join(matched[:4])


def _scored(ctx: TriageContext, pages: list[int]) -> list[PageCandidate]:
    found = []
    for page in pages:
        score, matched = score_page(ctx.reader.text(page) or "", ctx.target)
        if score:
            found.append(PageCandidate(page=page, score=score, reason=_why(matched)))
    return sorted(found, key=lambda c: (-c.score, c.page))


def _judge(ctx: TriageContext, run: StrategyRun, scanned: str) -> None:
    run.notes.append(scanned)
    top = run.candidates[0].score if run.candidates else 0
    run.confident = top >= ctx.target.min_score
    if run.candidates and not run.confident:
        run.notes.append(
            f"Best page scores {top:g}, below the {ctx.target.min_score} needed to be confident."
        )
    if not run.candidates:
        run.notes.append("No keyword matched on any scanned page.")


# --- the chain --------------------------------------------------------------------------------


def default_strategies() -> list[TriageStrategy]:
    return [OutlineStrategy(), TextLayerStrategy(), OcrStrategy()]


def with_neighbours(pages: list[int], page_count: int, radius: int) -> list[int]:
    """`pages` and the `radius` pages either side of each, inside the document, sorted."""
    wanted = {n for p in pages for n in range(p - radius, p + radius + 1) if 1 <= n <= page_count}
    return sorted(wanted)


def _trace_inputs(inputs: dict) -> dict:
    strategies = inputs.get("strategies")
    return {
        "pdf": Path(inputs["path"]).name,
        "target": inputs["target"].label,
        "use_ocr": inputs.get("use_ocr", True),
        "strategies": [s.name for s in strategies] if strategies else "chain",
    }


def _trace_outputs(outcome: TriageOutcome) -> dict:
    # Pages, scores and each strategy's notes. An outcome holds no page text.
    return outcome.model_dump(mode="json")


@traced_step("triage-pdf", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
def triage_pdf(
    path: str | Path,
    target: TriageTarget,
    *,
    inventory: PageInventory | None = None,
    engine: OcrEngine | None = None,
    use_ocr: bool = True,
    strategies: list[TriageStrategy] | None = None,
    max_ocr_pages: int = DEFAULT_MAX_OCR_PAGES,
    top_pages: int = 3,
    neighbours: int = 1,
    cancel: threading.Event | None = None,
    ocr_cache: OcrCache | None = None,
) -> TriageOutcome:
    """The pages of the PDF at `path` to extract for `target`.

    `engine` is the OCR engine (the shared RapidOCR one if not given); `use_ocr=False` forbids
    OCR altogether. `strategies` replaces the chain, e.g. a single one for the 8.3 ablation.
    Setting `cancel` stops it before the next OCR'd page (raises `Cancelled`).
    """
    started = time.perf_counter()
    inventory = inventory or inventory_pdf(path)
    if use_ocr and engine is None:
        engine = default_engine()
    if not use_ocr:
        engine = None
    outcome = TriageOutcome()
    with PageReader(path, inventory, engine, cancel=cancel, cache=ocr_cache) as reader:
        ctx = TriageContext(inventory, reader, target, max_ocr_pages=max_ocr_pages)
        if use_ocr and engine is None and inventory.image_only_pages:
            outcome.notes.append("OCR is not installed, so image-only pages cannot be read.")
        chosen = _run_chain(ctx, strategies or default_strategies(), outcome)
        if chosen:
            outcome.chosen_by = chosen.strategy
            outcome.candidates = chosen.candidates
            top = [c.page for c in chosen.candidates[:top_pages]]
            outcome.pages = with_neighbours(top, inventory.page_count, neighbours)
        outcome.ocr_pages = sorted(reader.ocr_seconds)
        outcome.ocr_seconds = round(
            sum(reader.ocr_seconds.values()) + sum(reader.header_seconds.values()), 3
        )
        outcome.header_pages = sorted(reader.header_seconds)
    outcome.seconds = round(time.perf_counter() - started, 3)
    return outcome


def _run_chain(
    ctx: TriageContext, strategies: list[TriageStrategy], outcome: TriageOutcome
) -> StrategyRun | None:
    """Run the strategies in order; return the run whose candidates to use, or None."""
    section_run: StrategyRun | None = None
    for strategy in strategies:
        run = strategy.rank(ctx)
        outcome.runs.append(run)
        if not run.confident:
            continue
        if strategy.narrows and len(run.section_pages) > SMALL_SECTION:
            section_run = run
            ctx.scope = frozenset(run.section_pages)
            continue
        return run
    if section_run is not None:
        # The section was found but nothing inside it stood out: search the whole document.
        ctx.scope = None
        for strategy in strategies:
            if strategy.narrows:
                continue
            run = strategy.rank(ctx)
            run.notes.insert(
                0, "Nothing found inside the section, so the whole document was searched."
            )
            outcome.runs.append(run)
            if run.confident:
                return run
        outcome.notes.append(
            "Nothing confident outside the section either: its first pages are the best guess."
        )
        return section_run
    fallback = next((r for r in outcome.runs if r.candidates), None)
    if fallback:
        outcome.notes.append(
            f"No strategy was confident; these pages are the best guess of '{fallback.strategy}'."
        )
    else:
        outcome.notes.append("No strategy found a candidate page.")
    return fallback


# --- command line -----------------------------------------------------------------------------


def render_outcome(outcome: TriageOutcome) -> str:
    lines = []
    if outcome.found:
        lines.append(
            f"Pages to extract: {', '.join(map(str, outcome.pages))}   (by {outcome.chosen_by})"
        )
        for c in outcome.candidates[:5]:
            lines.append(f"  page {c.page:>3}  score {c.score:g}  {c.reason}")
    else:
        lines.append("No page found.")
    lines.append("")
    for run in outcome.runs:
        flag = "confident" if run.confident else "not confident"
        scope = f", within {len(run.scope)} pages" if run.scope is not None else ""
        ocr = f", OCR'd {len(run.pages_ocrd)} pages" if run.pages_ocrd else ""
        if run.headers_read:
            ocr += f" + {run.headers_read} title strips"
        lines.append(f"[{run.strategy}] {flag}{scope}{ocr}, {run.seconds:g}s")
        lines.extend(f"    {note}" for note in run.notes)
    lines.extend(f"Note: {note}" for note in outcome.notes)
    lines.append(
        f"Total {outcome.seconds:g}s, of which OCR {outcome.ocr_seconds:g}s on "
        f"{len(outcome.ocr_pages)} pages and {len(outcome.header_pages)} title strips"
    )
    return "\n".join(lines)


_STRATEGIES = {"outline": OutlineStrategy, "text": TextLayerStrategy, "ocr": OcrStrategy}


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.qa.triage",
        description="Rank the pages of an accounts PDF that are worth extracting for a question.",
    )
    parser.add_argument("pdf", nargs="?", help="path to a PDF file")
    parser.add_argument("--company", help="company number (with --filing, instead of a path)")
    parser.add_argument("--filing", help="filing transaction id; its PDF is downloaded and cached")
    parser.add_argument(
        "--intent",
        required=True,
        choices=["ownership", "financial_figure", "officers", "status_event", "address"],
    )
    parser.add_argument("--metric", default=None, help="for financial_figure, e.g. turnover")
    parser.add_argument(
        "--focus",
        default=None,
        choices=["ultimate_parent", "immediate_parent", "any_owner"],
        help="for ownership",
    )
    parser.add_argument(
        "--strategy",
        choices=["chain", *_STRATEGIES],
        default="chain",
        help="chain runs outline, text and OCR in order; the others run one alone",
    )
    parser.add_argument("--max-ocr-pages", type=int, default=DEFAULT_MAX_OCR_PAGES)
    parser.add_argument("--no-ocr", action="store_true", help="never OCR a page")
    parser.add_argument("--json", action="store_true", help="print as JSON")
    args = parser.parse_args()
    if bool(args.pdf) == bool(args.company or args.filing) or bool(args.company) != bool(
        args.filing
    ):
        parser.error("give either a PDF path, or both --company and --filing")
    sys.stdout.reconfigure(encoding="utf-8")

    plan = QuestionPlan(
        intent=args.intent,
        period=Period(kind="none", year=None, end_year=None, as_of=None),
        metric=args.metric,
        ownership_focus=args.focus,
        answerable_in_principle=True,
        unanswerable_reason=None,
    )
    target = target_for(plan)
    assert target is not None  # an answerable plan with one of the intents above
    if args.pdf:
        path = Path(args.pdf)
    else:
        from corpgraph.filings.inventory import download_pdf

        path = asyncio.run(download_pdf(args.company, args.filing))
    try:
        outcome = triage_pdf(
            path,
            target,
            use_ocr=not args.no_ocr,
            strategies=None if args.strategy == "chain" else [_STRATEGIES[args.strategy]()],
            max_ocr_pages=args.max_ocr_pages,
        )
    except pdfium.PdfiumError as exc:
        print(f"Not a readable PDF: {exc}", file=sys.stderr)
        sys.exit(1)
    print(outcome.model_dump_json(indent=2) if args.json else render_outcome(outcome))


if __name__ == "__main__":
    main()
