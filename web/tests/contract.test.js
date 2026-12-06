// Contract test: a REAL response captured from the Python engine (see tests/fixtures/api_sample.json)
// must have every field the console reads, so a backend change cannot silently break the UI.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { needsAttention, sortFieldsForReview } from "../src/lib/confidence.js";
import { buildReviewPayload, pendingCorrections, validateBeforeSubmit } from "../src/lib/corrections.js";
import { nextSelection } from "../src/lib/queue.js";

const fx = JSON.parse(readFileSync(new URL("./fixtures/api_sample.json", import.meta.url), "utf8"));
const CHECKS = ["po_exists", "vendor_match", "amount_match", "quantity_match", "not_duplicate"];

test("queue items carry what QueuePanel renders", () => {
  assert.ok(fx.queue.length > 0);
  for (const q of fx.queue) {
    for (const k of ["run_id", "created_at", "overall_confidence", "exceptions", "n_documents", "lowest_fields"]) {
      assert.ok(k in q, `queue item missing ${k}`);
    }
    assert.equal(typeof q.overall_confidence, "number");
    assert.ok(Array.isArray(q.exceptions));
  }
  const confs = fx.queue.map((q) => q.overall_confidence);
  assert.deepEqual(
    confs,
    [...confs].sort((a, b) => a - b),
    "queue must be least-confident first",
  );
});

test("run detail carries what RunDetail / ChecksPanel / FieldsTable read", () => {
  const run = fx.run;
  assert.equal(run.status, "awaiting_review");
  for (const d of run.documents) {
    assert.ok(d.doc_id && d.text);
    assert.ok(run.data.classifications[d.doc_id].doc_type);
    const fields = run.data.extractions[d.doc_id].fields;
    for (const f of Object.values(fields)) {
      assert.ok("value" in f && typeof f.confidence === "number");
    }
  }
  for (const k of CHECKS) {
    const c = run.data.reasoning[k];
    assert.ok("passed" in c && typeof c.confidence === "number" && typeof c.evidence === "string", k);
  }
  assert.equal(run.data.decision.auto_approve, false);
  assert.ok(Array.isArray(run.data.decision.reasons) && "min_confidence" in run.data.decision);
});

test("a typed edit on a real run becomes a valid review payload", () => {
  const run = fx.run;
  const docId = run.documents[0].doc_id;
  const fields = run.data.extractions[docId].fields;
  const [lowKey] = sortFieldsForReview(Object.entries(fields))[0];
  assert.equal(needsAttention(fields[lowKey]) || fields[lowKey].confidence >= 0.8, true);
  const corrections = pendingCorrections(run.data.extractions, { [docId]: { [lowKey]: "__edited__" } });
  assert.deepEqual(corrections, { [docId]: { [lowKey]: "__edited__" } });
  assert.equal(validateBeforeSubmit({ action: "correct", reviewer: "alice", corrections }), null);
  const payload = buildReviewPayload({ action: "correct", reviewer: " alice ", corrections, note: "" });
  assert.deepEqual(Object.keys(payload).sort(), ["action", "corrections", "note", "reviewer"]);
  assert.equal(nextSelection(fx.queue, fx.queue[0].run_id), fx.queue[1]?.run_id ?? null);
});
