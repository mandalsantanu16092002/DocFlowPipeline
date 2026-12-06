import { confidenceLevel, needsAttention, percent, sortFieldsForReview } from "../lib/confidence.js";
import { displayValue } from "../lib/corrections.js";

export default function FieldsTable({ docId, fields, edits, onEdit, onRevert, showAll }) {
  const entries = sortFieldsForReview(Object.entries(fields)).filter(
    ([key, f]) => showAll || needsAttention(f) || key in edits,
  );
  if (entries.length === 0) {
    return <p className="empty small">All fields in this document are high confidence.</p>;
  }
  return (
    <table className="fields">
      <thead>
        <tr>
          <th>Field</th>
          <th>Extracted value (editable)</th>
          <th>Confidence</th>
          <th />
        </tr>
      </thead>
      <tbody>
        {entries.map(([key, f]) => {
          const original = displayValue(f.value);
          const edited = key in edits && edits[key].trim() !== original.trim();
          const level = confidenceLevel(f.confidence);
          const inputId = `f-${docId}-${key}`;
          return (
            <tr key={key} className={edited ? "edited" : ""}>
              <td>
                <label htmlFor={inputId}>
                  <code>{key}</code>
                </label>
              </td>
              <td>
                <input
                  id={inputId}
                  type="text"
                  value={key in edits ? edits[key] : original}
                  placeholder={f.value === null ? "(empty)" : ""}
                  onChange={(e) => onEdit(key, e.target.value)}
                />
                {edited && <span className="was">was: {original === "" ? "(empty)" : original}</span>}
              </td>
              <td>
                <span className={`conf-label ${level}`}>
                  {level} {percent(f.confidence)}
                </span>
              </td>
              <td>
                {edited && (
                  <button type="button" className="link" onClick={() => onRevert(key)}>
                    undo
                  </button>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
