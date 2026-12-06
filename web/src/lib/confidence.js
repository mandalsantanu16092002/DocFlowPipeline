// Fields below REVIEW_BELOW are the ones a human should look at first.
export const REVIEW_BELOW = 0.8;
export const HIGH_FROM = 0.9;

export function confidenceLevel(c) {
  if (c >= HIGH_FROM) return "high";
  if (c >= REVIEW_BELOW) return "medium";
  return "low";
}

export function percent(c) {
  return `${Math.round(c * 100)}%`;
}

// entries: [[fieldKey, {value, confidence}], ...]  ->  least confident first (stable for ties)
export function sortFieldsForReview(entries) {
  return entries
    .map((e, i) => [e, i])
    .sort((a, b) => a[0][1].confidence - b[0][1].confidence || a[1] - b[1])
    .map(([e]) => e);
}

export function needsAttention(field) {
  return field.confidence < REVIEW_BELOW;
}
