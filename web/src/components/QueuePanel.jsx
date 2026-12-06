import { confidenceLevel, percent } from "../lib/confidence.js";
import { formatAge, shortId } from "../lib/queue.js";

export default function QueuePanel({ queue, selectedId, onSelect, onRefresh }) {
  return (
    <nav className="queue" aria-label="Review queue">
      <div className="queue-head">
        <h2>Queue (least confident first)</h2>
        <button type="button" onClick={onRefresh}>
          Refresh
        </button>
      </div>
      {queue.length === 0 && <p className="empty small">Queue is empty.</p>}
      <ul>
        {queue.map((item) => {
          const level = confidenceLevel(item.overall_confidence);
          return (
            <li key={item.run_id}>
              <button
                type="button"
                className={`queue-item ${item.run_id === selectedId ? "selected" : ""}`}
                aria-current={item.run_id === selectedId ? "true" : undefined}
                onClick={() => onSelect(item.run_id)}
              >
                <span className="row">
                  <code>{shortId(item.run_id)}</code>
                  <span className="muted">{formatAge(item.created_at)}</span>
                </span>
                <span className="row">
                  <span className={`conf-label ${level}`}>
                    {level} {percent(item.overall_confidence)}
                  </span>
                  <span className="muted">
                    {item.n_documents} doc{item.n_documents === 1 ? "" : "s"}
                  </span>
                </span>
                <span className="bar" aria-hidden="true">
                  <span className={`fill ${level}`} style={{ width: percent(item.overall_confidence) }} />
                </span>
                {item.exceptions.length > 0 && (
                  <span className="chips">
                    {item.exceptions.map((e) => (
                      <span className="chip" key={e}>
                        {e.replace("_", " ")} failed
                      </span>
                    ))}
                  </span>
                )}
              </button>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
