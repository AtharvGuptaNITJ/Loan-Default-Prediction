"""Lightweight web application for interactive loan default risk scoring."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

from src.predict import LoanDefaultPredictor

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Loan Default Risk Scorer</title>
  <style>
    :root {
      --bg: #f4f6fa; --card: #ffffff; --ink: #1a202c; --muted: #4a5568;
      --accent: #2b6cb0; --border: #e2e8f0;
    }
    body {
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--ink); margin: 0; padding: 2rem;
    }
    .container { max-width: 920px; margin: 0 auto; }
    h1 { margin-bottom: 0.25rem; }
    p.subtitle { color: var(--muted); margin-top: 0; }
    .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 1.5rem; align-items: start; }
    @media (max-width: 780px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 1.5rem; box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.9rem; }
    label { display: block; font-size: 0.82rem; font-weight: 600; margin-bottom: 0.25rem; color: var(--muted); }
    input, select {
      width: 100%; box-sizing: border-box; padding: 0.5rem 0.6rem;
      border: 1px solid #cbd5e0; border-radius: 6px; font-size: 0.95rem;
    }
    button {
      margin-top: 1.1rem; width: 100%; padding: 0.75rem; border: 0; border-radius: 8px;
      background: var(--accent); color: #fff; font-size: 1rem; font-weight: 600; cursor: pointer;
    }
    button:hover { background: #2c5282; }
    .badge {
      display: inline-block; padding: 0.3rem 0.7rem; border-radius: 999px;
      font-weight: 700; font-size: 0.88rem; margin-bottom: 0.75rem;
    }
    .low { background: #c6f6d5; color: #22543d; }
    .moderate { background: #fefcbf; color: #744210; }
    .high { background: #feebc8; color: #7b341e; }
    .very-high { background: #fed7d7; color: #742a2a; }
    .metric { font-size: 2.2rem; font-weight: 800; margin: 0.25rem 0; }
    ul { padding-left: 1.2rem; margin: 0.5rem 0 0; }
    li { margin-bottom: 0.35rem; font-size: 0.92rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Credit Risk &amp; Loan Default Predictor</h1>
    <p class="subtitle">Assess borrower default probability, risk tier, and underwriting recommendation.</p>
    <div class="grid">
      <div class="card">
        <form id="loanForm">
          <div class="form-grid">
            <div><label>Age</label><input type="number" id="person_age" value="30" min="18" max="100" required /></div>
            <div><label>Annual Income ($)</label><input type="number" id="person_income" value="65000" min="1000" required /></div>
            <div>
              <label>Home Ownership</label>
              <select id="person_home_ownership">
                <option value="RENT">RENT</option>
                <option value="MORTGAGE" selected>MORTGAGE</option>
                <option value="OWN">OWN</option>
                <option value="OTHER">OTHER</option>
              </select>
            </div>
            <div><label>Employment Length (yrs)</label><input type="number" step="0.5" id="person_emp_length" value="5" min="0" max="60" required /></div>
            <div>
              <label>Loan Purpose</label>
              <select id="loan_intent">
                <option value="EDUCATION">EDUCATION</option>
                <option value="MEDICAL">MEDICAL</option>
                <option value="VENTURE">VENTURE</option>
                <option value="PERSONAL">PERSONAL</option>
                <option value="DEBTCONSOLIDATION" selected>DEBTCONSOLIDATION</option>
                <option value="HOMEIMPROVEMENT">HOMEIMPROVEMENT</option>
              </select>
            </div>
            <div>
              <label>Loan Grade</label>
              <select id="loan_grade">
                <option value="A">A (Prime)</option>
                <option value="B" selected>B</option>
                <option value="C">C</option>
                <option value="D">D</option>
                <option value="E">E</option>
                <option value="F">F</option>
                <option value="G">G (Sub-prime)</option>
              </select>
            </div>
            <div><label>Loan Amount ($)</label><input type="number" id="loan_amnt" value="12000" min="500" required /></div>
            <div><label>Interest Rate (%)</label><input type="number" step="0.01" id="loan_int_rate" value="10.99" min="1" max="40" required /></div>
            <div>
              <label>Prior Default on File</label>
              <select id="cb_person_default_on_file">
                <option value="N" selected>N (No)</option>
                <option value="Y">Y (Yes)</option>
              </select>
            </div>
            <div><label>Credit History Length (yrs)</label><input type="number" id="cb_person_cred_hist_length" value="6" min="0" max="60" required /></div>
          </div>
          <button type="submit">Assess Default Risk</button>
        </form>
      </div>
      <div class="card" id="resultCard">
        <div id="resultContent">
          <p style="color: var(--muted);">Submit an applicant profile to compute predicted probability of default and underwriting guidance.</p>
        </div>
      </div>
    </div>
  </div>
  <script>
    const tierClass = (tier) => {
      if (tier.includes("Very High")) return "very-high";
      if (tier.includes("High")) return "high";
      if (tier.includes("Moderate")) return "moderate";
      return "low";
    };
    document.getElementById("loanForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const income = Number(document.getElementById("person_income").value);
      const amnt = Number(document.getElementById("loan_amnt").value);
      const payload = {
        person_age: Number(document.getElementById("person_age").value),
        person_income: income,
        person_home_ownership: document.getElementById("person_home_ownership").value,
        person_emp_length: Number(document.getElementById("person_emp_length").value),
        loan_intent: document.getElementById("loan_intent").value,
        loan_grade: document.getElementById("loan_grade").value,
        loan_amnt: amnt,
        loan_int_rate: Number(document.getElementById("loan_int_rate").value),
        loan_percent_income: Number((amnt / Math.max(income, 1)).toFixed(4)),
        cb_person_default_on_file: document.getElementById("cb_person_default_on_file").value,
        cb_person_cred_hist_length: Number(document.getElementById("cb_person_cred_hist_length").value),
      };
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        document.getElementById("resultContent").innerHTML = `<p style="color:#c53030;">Error: ${data.error}</p>`;
        return;
      }
      const pct = (data.default_probability * 100).toFixed(2);
      const factors = (data.key_factors || []).map(f => `<li>${f}</li>`).join("");
      document.getElementById("resultContent").innerHTML = `
        <span class="badge ${tierClass(data.risk_tier)}">${data.risk_tier}</span>
        <div class="metric">${pct}%</div>
        <div style="color:var(--muted);font-size:0.9rem;">Predicted Default Probability (Model: ${data.model})</div>
        <p><strong>Recommended Decision:</strong> ${data.recommended_decision}</p>
        <p><strong>Binary Prediction (@ ${data.threshold_used}):</strong> ${data.predicted_default === 1 ? "Default Risk Flagged" : "Performing / Pass"}</p>
        <strong>Key Risk Factors:</strong>
        <ul>${factors || "<li>No extreme risk flags detected</li>"}</ul>
      `;
    });
  </script>
</body>
</html>
"""


def make_handler(predictor: LoanDefaultPredictor) -> type[BaseHTTPRequestHandler]:
    class RiskScoringHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": predictor.model_name})
                return
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/predict":
                self._send_json(404, {"error": "Endpoint not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                result = predictor.predict_one(payload)
                self._send_json(200, result)
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return RiskScoringHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Loan Default Risk Scoring Web App.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    predictor = LoanDefaultPredictor()
    server = HTTPServer((args.host, args.port), make_handler(predictor))
    print(f"Loan Default Risk Scorer running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()
