import * as pdfjs from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { useEffect, useRef, useState } from "react";

import { api } from "../api";
import { filingTitle, formatBytes, formatDate } from "../format";
import { useAsync } from "../hooks";
import { Async } from "./Async";

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;
// One worker for the whole app. A document task that creates its own worker terminates it when
// the task is destroyed, which breaks the next document (and React StrictMode, which runs every
// effect twice in development).
const sharedWorker = new pdfjs.PDFWorker();

const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];

interface Props {
  companyNumber: string;
  transactionId: string;
  /** 1-based page to open at; answers will use this to open a cited page. */
  initialPage?: number;
  onPageChange?: (page: number) => void;
  onClose: () => void;
}

/** One filing's PDF, one page at a time. Fetches the document's metadata first. */
export function PdfViewer({ companyNumber, transactionId, initialPage = 1, onPageChange, onClose }: Props) {
  const info = useAsync(() => api.filing(companyNumber, transactionId), `${companyNumber}/${transactionId}`);

  return (
    <aside className="viewer">
      <div className="viewer-head">
        <strong>
          {info.data ? filingTitle(info.data.filing) : "Filing"}
        </strong>
        <button onClick={onClose} aria-label="Close viewer">
          ✕
        </button>
      </div>
      <Async state={info} what="document details">
        {({ filing, document }) => {
          const xhtml = document.formats.find((f) => f.content_type === "application/xhtml+xml");
          return (
            <>
              <div className="muted viewer-meta">
                Filed {formatDate(filing.date)} · {filing.type}
                {document.pages != null && ` · ${document.pages} pages`}
                {xhtml && (
                  <>
                    {" "}
                    <span className="badge badge-info">iXBRL available</span>{" "}
                    <a href={api.documentUrl(companyNumber, transactionId, "xhtml")} target="_blank" rel="noreferrer">
                      open XHTML {formatBytes(xhtml.content_length) && `(${formatBytes(xhtml.content_length)})`}
                    </a>
                  </>
                )}
              </div>
              {document.has_pdf ? (
                <PdfPages
                  url={api.documentUrl(companyNumber, transactionId, "pdf")}
                  initialPage={initialPage}
                  onPageChange={onPageChange}
                />
              ) : (
                <p className="notice">This filing has no PDF. Companies House holds it only as XHTML.</p>
              )}
            </>
          );
        }}
      </Async>
    </aside>
  );
}

function PdfPages({
  url,
  initialPage,
  onPageChange,
}: {
  url: string;
  initialPage: number;
  onPageChange?: (page: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const [pdf, setPdf] = useState<pdfjs.PDFDocumentProxy | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(initialPage);
  const [zoom, setZoom] = useState(1);

  // Load the document. The first request may make the server download it from Companies House.
  useEffect(() => {
    setPdf(null);
    setError(null);
    // A load that was superseded (or unmounted) reports "Loading aborted"; ignore everything it says.
    let cancelled = false;
    const task = pdfjs.getDocument({ url, worker: sharedWorker });
    task.promise.then(
      (doc) => !cancelled && setPdf(doc),
      (e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : "Could not open the PDF.");
      },
    );
    return () => {
      cancelled = true;
      void task.destroy();
    };
  }, [url]);

  // Keep the page in range once the page count is known (a cited page may not exist).
  const pageCount = pdf?.numPages ?? 0;
  const shown = pageCount ? Math.min(Math.max(page, 1), pageCount) : page;

  useEffect(() => {
    if (!pdf || !canvasRef.current || !frameRef.current) return;
    let cancelled = false;
    let render: pdfjs.RenderTask | null = null;
    const canvas = canvasRef.current;
    const frame = frameRef.current;
    pdf.getPage(shown).then((p) => {
      if (cancelled) return;
      // Fit the page to the panel's width, then apply the zoom.
      const natural = p.getViewport({ scale: 1 });
      const scale = ((frame.clientWidth - 2) / natural.width) * zoom;
      const viewport = p.getViewport({ scale });
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.floor(viewport.width * ratio);
      canvas.height = Math.floor(viewport.height * ratio);
      canvas.style.width = `${Math.floor(viewport.width)}px`;
      canvas.style.height = `${Math.floor(viewport.height)}px`;
      const context = canvas.getContext("2d");
      if (!context) return;
      render = p.render({
        canvasContext: context,
        viewport,
        transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : undefined,
      });
      render.promise.catch((e: unknown) => {
        // Cancelling (a newer page or zoom took over) rejects the old render; that is not an error.
        if (!cancelled) setError(e instanceof Error ? e.message : "Could not draw the page.");
      });
    });
    return () => {
      cancelled = true;
      render?.cancel();
    };
  }, [pdf, shown, zoom]);

  function go(next: number) {
    const bounded = Math.min(Math.max(next, 1), pageCount || next);
    setPage(bounded);
    onPageChange?.(bounded);
  }

  if (error) return <p className="notice error">{error}</p>;
  return (
    <>
      <div className="viewer-controls">
        <button onClick={() => go(shown - 1)} disabled={!pdf || shown <= 1}>
          ‹
        </button>
        <label>
          Page{" "}
          <input
            type="number"
            min={1}
            max={pageCount || undefined}
            value={shown}
            onChange={(e) => e.target.value && go(Number(e.target.value))}
            disabled={!pdf}
          />{" "}
          of {pageCount || "…"}
        </label>
        <button onClick={() => go(shown + 1)} disabled={!pdf || shown >= pageCount}>
          ›
        </button>
        <span className="spacer" />
        <button onClick={() => setZoom(ZOOMS[Math.max(0, ZOOMS.indexOf(zoom) - 1)])} disabled={zoom <= ZOOMS[0]}>
          −
        </button>
        <span>{Math.round(zoom * 100)}%</span>
        <button
          onClick={() => setZoom(ZOOMS[Math.min(ZOOMS.length - 1, ZOOMS.indexOf(zoom) + 1)])}
          disabled={zoom >= ZOOMS[ZOOMS.length - 1]}
        >
          +
        </button>
      </div>
      <div className="viewer-frame" ref={frameRef}>
        {!pdf && <p className="notice">Fetching the document from Companies House…</p>}
        <canvas ref={canvasRef} />
      </div>
    </>
  );
}
