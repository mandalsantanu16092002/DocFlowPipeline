// Pure helpers for turning what the reviewer typed into the API payload.

export function displayValue(v) {
  return v === null || v === undefined ? "" : String(v);
}

// extractions: {docId: {fields: {key: {value, confidence}}}}
// edits:       {docId: {key: "typed string"}}
// -> {docId: {key: "typed string"}} containing only fields whose text actually changed.
export function pendingCorrections(extractions, edits) {
  const out = {};
  for (const [docId, fixes] of Object.entries(edits || {})) {
    const fields = extractions?.[docId]?.fields;
    if (!fields) continue;
    for (const [key, typed] of Object.entries(fixes)) {
      if (!(key in fields)) continue;
      if (typed.trim() !== displayValue(fields[key].value).trim()) {
        (out[docId] ||= {})[key] = typed;
      }
    }
  }
  return out;
}

export function countCorrections(corrections) {
  return Object.values(corrections || {}).reduce((n, f) => n + Object.keys(f).length, 0);
}

export function buildReviewPayload({ action, reviewer, corrections, note }) {
  return {
    action,
    reviewer: reviewer.trim(),
    corrections: countCorrections(corrections) ? corrections : {},
    note: note || "",
  };
}

// Mirrors the server rules so the reviewer gets instant feedback (the server still enforces them).
export function validateBeforeSubmit({ action, reviewer, corrections }) {
  const n = countCorrections(corrections);
  if (!reviewer || !reviewer.trim()) return "Enter your name as reviewer first.";
  if (action === "approve" && n > 0) return "You edited fields: use 'Save corrections & approve' or 'Reject'.";
  if (action === "correct" && n === 0) return "Nothing was edited, so there is nothing to correct.";
  return null;
}
