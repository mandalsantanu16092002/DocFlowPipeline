import { useState } from "react";
import { percent } from "../lib/confidence.js";
import { countCorrections, pendingCorrections } from "../lib/corrections.js";
import { shortId } from "../lib/queue.js";
import ChecksPanel from "./ChecksPanel.jsx";
import FieldsTable from "./FieldsTable.jsx";

export default function RunDetail({ run, edits, setEdits, reviewer, setReviewer, onSubmit, busy }) {
  const [docIndex, setDocIndex] = useState(0);
  const [showAll, setShowAll] = useState(false);
  const [note, setNote] = useState("");

  const docs = run.documents;
  const doc = docs[docIndex];
  const extraction = run.data.extractions?.[doc.doc_id];
  const classification = run.data.classifications?.[doc.doc_id];
  const corrections = pendingCorrections(run.data.extractions, edits);
  const nEdits = countCorrections(corrections);
  const open = run.status === "awaiting_review";

  const setField = (key, value) =>
    setEdits((all) => ({ ...all, [doc.doc_id]: { ...(all[doc.doc_id] || {}), [key]: value } }));
  const revert = (key) =>
    setEdits((all) => {
      const { [key]: _removed, ...rest } = all[doc.doc_id] || {};
      return { ...all, [doc.doc_id]: rest };
    });

  return (
    <div className="run">
      <div className="run-head">
        <h2>
          Run <code>{shortId(run.run_id)}</code>
        </h2>
        <span className="muted">
          overall confidence {percent(run.data.reasoning?.overall_confidence ?? 0)} · status {run.status}
        </span>
      </div>

      {!open && (
        <p className="banner">
          This run is no longer awaiting review ({run.status}
          {run.outcome ? `, ${run.outcome}` : ""}). Actions are disabled.
        </p>
      )}

      <ChecksPanel reasoning={run.data.reasoning} decision={run.data.decision} />

      <div className="tabs" role="tablist" aria-label="Documents in this run">
        {docs.map((d, i) => (
          <button
            key={d.doc_id}
            type="button"
            role="tab"
            aria-selected={i === docIndex}
            className={i === docIndex ? "tab active" : "tab"}
            onClick={() => setDocIndex(i)}
          >
            {run.data.classifications?.[d.doc_id]?.doc_type ?? "document"}
            <span className="muted"> · {d.doc_id}</span>
          </button>
        ))}
      </div>

      <div className="doc-grid">
        <div>
          <h3>
            Document text
            {classification && (
              <span className="muted">
                {" "}
                (classified as {classification.doc_type}, {percent(classification.confidence)})
              </span>
            )}
          </h3>
          <pre className="doc-text">{doc.text}</pre>
        </div>
        <div>
          <div className="fields-head">
            <h3>Extracted fields</h3>
            <label className="inline">
              <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> show all fields
            </label>
          </div>
          {extraction ? (
            <FieldsTable
              docId={doc.doc_id}
              fields={extraction.fields}
              edits={edits[doc.doc_id] || {}}
              onEdit={setField}
              onRevert={revert}
              showAll={showAll}
            />
          ) : (
            <p className="empty small">No extraction for this document.</p>
          )}
        </div>
      </div>

      <div className="actions">
        <label className="inline">
          Reviewer
          <input
            type="text"
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
            placeholder="your name"
            autoComplete="name"
          />
        </label>
        <label className="inline grow">
          Note
          <input type="text" value={note} onChange={(e) => setNote(e.target.value)} placeholder="optional" />
        </label>
        <button type="button" disabled={!open || busy || nEdits > 0} onClick={() => onSubmit("approve", note)}>
          Approve
        </button>
        <button
          type="button"
          className="primary"
          disabled={!open || busy || nEdits === 0}
          onClick={() => onSubmit("correct", note)}
        >
          Save {nEdits} correction{nEdits === 1 ? "" : "s"} &amp; approve
        </button>
        <button type="button" className="danger" disabled={!open || busy} onClick={() => onSubmit("reject", note)}>
          Reject (real exception)
        </button>
      </div>
      <p className="muted small">
        Corrections are saved as new labelled examples and feed the error-analysis loop. “Reject” marks the case as a
        genuine exception; any edits you made are still saved as labels.
      </p>
    </div>
  );
}
