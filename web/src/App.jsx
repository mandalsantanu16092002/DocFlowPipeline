import { useCallback, useEffect, useRef, useState } from "react";
import { createApi } from "./lib/api.js";
import { buildReviewPayload, countCorrections, pendingCorrections, validateBeforeSubmit } from "./lib/corrections.js";
import { nextSelection, removeFromQueue, shortId } from "./lib/queue.js";
import QueuePanel from "./components/QueuePanel.jsx";
import RunDetail from "./components/RunDetail.jsx";

const api = createApi();
const POLL_MS = 10000;

function loadReviewer() {
  try {
    return localStorage.getItem("docflow.reviewer") || "";
  } catch {
    return "";
  }
}

export default function App() {
  const [queue, setQueue] = useState([]);
  const [stats, setStats] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [run, setRun] = useState(null);
  const [edits, setEdits] = useState({});
  const [reviewer, setReviewer] = useState(loadReviewer);
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(false);
  const loadSeq = useRef(0);

  const refresh = useCallback(async () => {
    try {
      const [q, s] = await Promise.all([api.queue(100), api.stats()]);
      setQueue(q);
      setStats(s);
    } catch (e) {
      setNotice({ kind: "error", text: e.message });
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, POLL_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  // Show the least-confident run first when nothing is selected yet.
  useEffect(() => {
    if (!selectedId && queue.length > 0) setSelectedId(queue[0].run_id);
  }, [queue, selectedId]);

  useEffect(() => {
    const seq = ++loadSeq.current; // ignore responses that arrive after the reviewer clicked something else
    setRun(null);
    setEdits({});
    if (!selectedId) return;
    api
      .run(selectedId)
      .then((r) => {
        if (seq === loadSeq.current) setRun(r);
      })
      .catch((e) => {
        if (seq === loadSeq.current) setNotice({ kind: "error", text: e.message });
      });
  }, [selectedId]);

  async function submit(action, note) {
    const corrections = pendingCorrections(run.data.extractions, edits);
    const problem = validateBeforeSubmit({ action, reviewer, corrections });
    if (problem) {
      setNotice({ kind: "error", text: problem });
      return;
    }
    setBusy(true);
    try {
      try {
        localStorage.setItem("docflow.reviewer", reviewer.trim());
      } catch {
        /* storage unavailable: not essential */
      }
      await api.review(run.run_id, buildReviewPayload({ action, reviewer, corrections, note }));
      const n = countCorrections(corrections);
      const next = nextSelection(queue, run.run_id);
      setQueue((q) => removeFromQueue(q, run.run_id));
      setSelectedId(next);
      setNotice({
        kind: "ok",
        text:
          `Run ${shortId(run.run_id)}: ${action === "reject" ? "rejected" : "approved"}` +
          (n ? `, ${n} correction${n === 1 ? "" : "s"} saved as labelled examples` : ""),
      });
      refresh();
    } catch (e) {
      setNotice({ kind: "error", text: e.message });
      if (e.status === 409) refresh(); // someone else already resolved it
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <h1>DocFlow reviewer console</h1>
        <div className="stats" aria-label="Queue statistics">
          <span>
            <strong>{queue.length}</strong> awaiting review
          </span>
          <span>
            <strong>{stats?.auto_approved ?? 0}</strong> auto-approved
          </span>
          <span>
            <strong>{stats?.examples ?? 0}</strong> labelled examples
          </span>
        </div>
      </header>

      {notice && (
        <div className={`notice ${notice.kind}`} role={notice.kind === "error" ? "alert" : "status"}>
          <span>{notice.text}</span>
          <button type="button" onClick={() => setNotice(null)} aria-label="Dismiss message">
            ×
          </button>
        </div>
      )}

      <main className="layout">
        <QueuePanel queue={queue} selectedId={selectedId} onSelect={setSelectedId} onRefresh={refresh} />
        <section className="detail" aria-live="polite">
          {run ? (
            <RunDetail
              key={run.run_id}
              run={run}
              edits={edits}
              setEdits={setEdits}
              reviewer={reviewer}
              setReviewer={setReviewer}
              onSubmit={submit}
              busy={busy}
            />
          ) : (
            <p className="empty">
              {selectedId ? "Loading run…" : "Nothing is waiting for review. New low-confidence runs appear here."}
            </p>
          )}
        </section>
      </main>
    </div>
  );
}
