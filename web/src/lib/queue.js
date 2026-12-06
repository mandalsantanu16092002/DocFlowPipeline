export function removeFromQueue(queue, runId) {
  return queue.filter((q) => q.run_id !== runId);
}

// After resolving `runId`, which item should be shown next? Next in line, else the previous one, else null.
export function nextSelection(queue, runId) {
  const i = queue.findIndex((q) => q.run_id === runId);
  if (i === -1) return queue[0]?.run_id ?? null;
  return queue[i + 1]?.run_id ?? queue[i - 1]?.run_id ?? null;
}

export function formatAge(iso, now = Date.now()) {
  const s = Math.max(0, Math.round((now - new Date(iso).getTime()) / 1000));
  if (Number.isNaN(s)) return "";
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

export function shortId(runId) {
  return String(runId).slice(0, 8);
}
