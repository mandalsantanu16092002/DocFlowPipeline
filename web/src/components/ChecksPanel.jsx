import { percent } from "../lib/confidence.js";

const LABELS = {
  po_exists: "PO exists",
  vendor_match: "Vendor matches PO",
  amount_match: "Amount matches PO",
  quantity_match: "Quantity received >= invoiced",
  not_duplicate: "Not a duplicate",
};

function verdict(passed) {
  if (passed === true) return { text: "PASS", cls: "pass" };
  if (passed === false) return { text: "FAIL", cls: "fail" };
  return { text: "N/A", cls: "na" };
}

export default function ChecksPanel({ reasoning, decision }) {
  if (!reasoning) return null;
  return (
    <section className="checks" aria-label="Reasoner checks">
      <h3>Three-way match checks</h3>
      <table>
        <thead>
          <tr>
            <th>Check</th>
            <th>Result</th>
            <th>Confidence</th>
            <th>Evidence</th>
          </tr>
        </thead>
        <tbody>
          {Object.keys(LABELS).map((key) => {
            const c = reasoning[key];
            const v = verdict(c.passed);
            return (
              <tr key={key}>
                <td>{LABELS[key]}</td>
                <td>
                  <span className={`verdict ${v.cls}`}>{v.text}</span>
                </td>
                <td>{percent(c.confidence)}</td>
                <td className="muted">{c.evidence}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {decision && !decision.auto_approve && (
        <p className="why">
          Not auto-approved: {decision.reasons.join("; ")} (threshold {decision.min_confidence})
        </p>
      )}
    </section>
  );
}
