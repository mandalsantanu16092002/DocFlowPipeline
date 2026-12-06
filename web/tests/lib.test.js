import test from "node:test";
import assert from "node:assert/strict";

import { ApiError, createApi, formatDetail } from "../src/lib/api.js";
import { confidenceLevel, needsAttention, percent, sortFieldsForReview } from "../src/lib/confidence.js";
import {
  buildReviewPayload,
  countCorrections,
  displayValue,
  pendingCorrections,
  validateBeforeSubmit,
} from "../src/lib/corrections.js";
import { formatAge, nextSelection, removeFromQueue, shortId } from "../src/lib/queue.js";

const fakeFetch =
  (status, body, calls = []) =>
  async (url, opts) => {
    calls.push({ url, opts });
    return { ok: status >= 200 && status < 300, status, statusText: "ST", json: async () => body };
  };

test("formatDetail handles strings, FastAPI validation lists and junk", () => {
  assert.equal(formatDetail("nope"), "nope");
  assert.equal(
    formatDetail([
      { loc: ["body", "reviewer"], msg: "Field required" },
      { loc: [], msg: "bad" },
    ]),
    "reviewer: Field required; bad",
  );
  assert.equal(formatDetail(undefined), null);
});

test("api: success path, URL building and POST body", async () => {
  const calls = [];
  const api = createApi(fakeFetch(200, { ok: 1 }, calls));
  assert.deepEqual(await api.queue(5), { ok: 1 });
  assert.equal(calls[0].url, "/api/queue?limit=5");
  await api.review("a/b", { action: "approve", reviewer: "x" });
  assert.equal(calls[1].url, "/api/runs/a%2Fb/review");
  assert.equal(calls[1].opts.method, "POST");
  assert.deepEqual(JSON.parse(calls[1].opts.body), { action: "approve", reviewer: "x" });
});

test("api: server errors become readable ApiError messages", async () => {
  await assert.rejects(createApi(fakeFetch(409, { detail: "run is completed, not awaiting_review" })).run("x"), (e) => {
    assert.ok(e instanceof ApiError);
    assert.equal(e.status, 409);
    assert.match(e.message, /not awaiting_review/);
    return true;
  });
  await assert.rejects(
    createApi(fakeFetch(422, { detail: [{ loc: ["body", "corrections"], msg: "bad" }] })).run("x"),
    /corrections: bad/,
  );
  const broken = async () => ({
    ok: false,
    status: 500,
    statusText: "Server Error",
    json: async () => {
      throw new Error("html");
    },
  });
  await assert.rejects(createApi(broken).stats(), /Server Error/);
});

test("api: network failure is explained", async () => {
  const down = async () => {
    throw new TypeError("fetch failed");
  };
  await assert.rejects(createApi(down).stats(), (e) => e.status === 0 && /Cannot reach/.test(e.message));
});

test("confidence levels and ordering", () => {
  assert.equal(confidenceLevel(0.95), "high");
  assert.equal(confidenceLevel(0.9), "high");
  assert.equal(confidenceLevel(0.85), "medium");
  assert.equal(confidenceLevel(0.5), "low");
  assert.equal(percent(0.456), "46%");
  assert.equal(needsAttention({ confidence: 0.79 }), true);
  assert.equal(needsAttention({ confidence: 0.8 }), false);
  const sorted = sortFieldsForReview([
    ["a", { confidence: 0.9 }],
    ["b", { confidence: 0.4 }],
    ["c", { confidence: 0.4 }],
  ]);
  assert.deepEqual(
    sorted.map((e) => e[0]),
    ["b", "c", "a"],
  );
});

const extractions = {
  d1: {
    fields: {
      total: { value: 100.5, confidence: 0.5 },
      vendor_name: { value: "Acme", confidence: 0.9 },
      po_number: { value: null, confidence: 0.9 },
    },
  },
  d2: { fields: { gr_number: { value: "GRN-1", confidence: 0.9 } } },
};

test("pendingCorrections keeps only real changes", () => {
  assert.equal(displayValue(null), "");
  assert.equal(displayValue(0), "0");
  const edits = {
    d1: { total: "100.5", vendor_name: "Acme Ltd", po_number: "", ghost: "x" },
    d2: { gr_number: " GRN-1 " },
    d9: { x: "y" },
  };
  assert.deepEqual(pendingCorrections(extractions, edits), { d1: { vendor_name: "Acme Ltd" } });
  assert.deepEqual(pendingCorrections(extractions, {}), {});
  assert.deepEqual(pendingCorrections(extractions, { d1: { po_number: "PO-7" } }), { d1: { po_number: "PO-7" } });
  assert.equal(countCorrections({ d1: { a: 1, b: 2 }, d2: { c: 3 } }), 3);
});

test("validateBeforeSubmit mirrors the server rules", () => {
  const some = { d1: { total: "1" } };
  assert.match(validateBeforeSubmit({ action: "approve", reviewer: "", corrections: {} }), /name/);
  assert.match(validateBeforeSubmit({ action: "approve", reviewer: "a", corrections: some }), /edited/);
  assert.match(validateBeforeSubmit({ action: "correct", reviewer: "a", corrections: {} }), /Nothing was edited/);
  assert.equal(validateBeforeSubmit({ action: "correct", reviewer: "a", corrections: some }), null);
  assert.equal(validateBeforeSubmit({ action: "reject", reviewer: "a", corrections: some }), null);
  assert.equal(validateBeforeSubmit({ action: "reject", reviewer: "a", corrections: {} }), null);
});

test("buildReviewPayload trims and normalises", () => {
  assert.deepEqual(buildReviewPayload({ action: "approve", reviewer: " Alice ", corrections: {}, note: undefined }), {
    action: "approve",
    reviewer: "Alice",
    corrections: {},
    note: "",
  });
  const c = { d1: { total: "9" } };
  assert.deepEqual(
    buildReviewPayload({ action: "correct", reviewer: "a", corrections: c, note: "typo" }).corrections,
    c,
  );
});

test("queue helpers", () => {
  const q = [{ run_id: "a" }, { run_id: "b" }, { run_id: "c" }];
  assert.deepEqual(
    removeFromQueue(q, "b").map((x) => x.run_id),
    ["a", "c"],
  );
  assert.equal(nextSelection(q, "a"), "b");
  assert.equal(nextSelection(q, "c"), "b");
  assert.equal(nextSelection([{ run_id: "a" }], "a"), null);
  assert.equal(nextSelection(q, "zzz"), "a");
  assert.equal(nextSelection([], "a"), null);
  const now = Date.parse("2026-01-01T12:00:00Z");
  assert.equal(formatAge("2026-01-01T11:59:30Z", now), "30s ago");
  assert.equal(formatAge("2026-01-01T11:00:00Z", now), "1h ago");
  assert.equal(formatAge("2025-12-30T12:00:00Z", now), "2d ago");
  assert.equal(formatAge("garbage", now), "");
  assert.equal(shortId("12345678-aaaa"), "12345678");
});
