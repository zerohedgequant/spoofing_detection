import { useState, useMemo } from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ScatterChart, Scatter, ResponsiveContainer, Cell, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar } from "recharts";

const RESULTS = {"summary":{"total_events":30120,"total_candidates":1325,"flagged_suspicious":508,"actual_spoofs_in_candidates":40,"true_positives":7,"false_positives":501,"false_negatives":33,"true_negatives":784},"events":[{"timestamp":34296.49,"time_readable":"09:31:36.49","side":"ASK","size":709,"distance_ticks":4,"expected_profit":108.17,"p_favorable_move":1.0,"p_fake_fill":0.041,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":108.44,"loss_if_fake_fills":0.28},{"timestamp":34296.38,"time_readable":"09:31:36.38","side":"ASK","size":1164,"distance_ticks":1,"expected_profit":88.88,"p_favorable_move":0.941,"p_fake_fill":0.182,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":94.73,"loss_if_fake_fills":0.12},{"timestamp":34296.39,"time_readable":"09:31:36.39","side":"ASK","size":15000,"distance_ticks":3,"expected_profit":80.96,"p_favorable_move":0.941,"p_fake_fill":0.022,"is_suspicious":true,"actual_is_spoof":true,"profit_if_fills":85.82,"loss_if_fake_fills":4.5},{"timestamp":34320.83,"time_readable":"09:32:00.83","side":"BID","size":2499,"distance_ticks":2,"expected_profit":23.01,"p_favorable_move":0.999,"p_fake_fill":0.11,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":23.35,"loss_if_fake_fills":0.5},{"timestamp":34236.26,"time_readable":"09:30:36.26","side":"BID","size":618,"distance_ticks":7,"expected_profit":21.5,"p_favorable_move":1.0,"p_fake_fill":0.009,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":21.52,"loss_if_fake_fills":0.43},{"timestamp":34340.26,"time_readable":"09:32:20.26","side":"ASK","size":1107,"distance_ticks":2,"expected_profit":21.33,"p_favorable_move":1.0,"p_fake_fill":0.11,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":23.7,"loss_if_fake_fills":0.22},{"timestamp":34243.05,"time_readable":"09:30:43.05","side":"BID","size":847,"distance_ticks":8,"expected_profit":20.74,"p_favorable_move":1.0,"p_fake_fill":0.006,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":20.78,"loss_if_fake_fills":0.68},{"timestamp":34228.34,"time_readable":"09:30:28.34","side":"BID","size":808,"distance_ticks":2,"expected_profit":19.97,"p_favorable_move":0.746,"p_fake_fill":0.11,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":27.05,"loss_if_fake_fills":0.16},{"timestamp":34239.16,"time_readable":"09:30:39.16","side":"ASK","size":684,"distance_ticks":1,"expected_profit":19.89,"p_favorable_move":0.98,"p_fake_fill":0.182,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":20.38,"loss_if_fake_fills":0.07},{"timestamp":34232.94,"time_readable":"09:30:32.94","side":"BID","size":602,"distance_ticks":1,"expected_profit":19.84,"p_favorable_move":0.933,"p_fake_fill":0.182,"is_suspicious":true,"actual_is_spoof":false,"profit_if_fills":21.38,"loss_if_fake_fills":0.06}],"feature_importance":[{"name":"size_anomaly_score","spoof_mean":42.48,"normal_mean":36.06},{"name":"large_order_asymmetry","spoof_mean":0.02,"normal_mean":-0.0},{"name":"order_flow_imbalance","spoof_mean":0.02,"normal_mean":-0.0},{"name":"cancel_imbalance","spoof_mean":0.04,"normal_mean":0.02},{"name":"cancel_to_place_ratio_bid","spoof_mean":0.84,"normal_mean":0.83},{"name":"cancel_to_place_ratio_ask","spoof_mean":0.82,"normal_mean":0.82}],"profit_distribution":{"spoof_mean":-3.51,"normal_mean":1.13}};

const PIPELINE_STEPS = [
  { id: 1, title: "Order Book Events", desc: "Raw LOB data stream", icon: "📊", detail: "Every limit order placement, cancellation, and market order with timestamp, side, size, price, and distance from best price." },
  { id: 2, title: "Hawkes Features", desc: "Exponentially-weighted activity", icon: "⚡", detail: "For each event type × side × timescale: Σ size_i × exp(-γ·distance) × exp(-β·Δt). Captures clustering, spatial patterns, and imbalances." },
  { id: 3, title: "Price Distribution NN", desc: "Predict μ and σ of ΔP", icon: "🧠", detail: "Neural network takes 26 features → outputs (mean, variance) of the conditional price change distribution over the next 500ms." },
  { id: 4, title: "Spoofing Profit Test", desc: "Would a spoofer profit?", icon: "🎯", detail: "E[Profit] = P(move) × profit_if_fill − P(fake_fills) × loss_if_fake − costs. Positive → suspicious." },
];

const COLORS = {
  bg: "#0a0e17",
  card: "#111827",
  cardBorder: "#1e293b",
  accent: "#f59e0b",
  accentDim: "#92400e",
  danger: "#ef4444",
  dangerDim: "#7f1d1d",
  success: "#10b981",
  successDim: "#064e3b",
  blue: "#3b82f6",
  purple: "#8b5cf6",
  text: "#e2e8f0",
  textDim: "#94a3b8",
  textMuted: "#64748b",
};

function StatCard({ label, value, sub, color }) {
  return (
    <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: "18px 20px", minWidth: 140 }}>
      <div style={{ fontSize: 11, color: COLORS.textMuted, textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 6 }}>{label}</div>
      <div style={{ fontSize: 28, fontWeight: 700, color: color || COLORS.text, fontFamily: "'JetBrains Mono', monospace" }}>{value}</div>
      {sub && <div style={{ fontSize: 12, color: COLORS.textDim, marginTop: 4 }}>{sub}</div>}
    </div>
  );
}

function PipelineViz({ activeStep, setActiveStep }) {
  return (
    <div style={{ display: "flex", alignItems: "flex-start", gap: 8, overflowX: "auto", paddingBottom: 8 }}>
      {PIPELINE_STEPS.map((step, i) => (
        <div key={step.id} style={{ display: "flex", alignItems: "center" }}>
          <div
            onClick={() => setActiveStep(step.id === activeStep ? null : step.id)}
            style={{
              background: activeStep === step.id ? COLORS.accentDim : COLORS.card,
              border: `1px solid ${activeStep === step.id ? COLORS.accent : COLORS.cardBorder}`,
              borderRadius: 12,
              padding: "14px 16px",
              cursor: "pointer",
              minWidth: 150,
              transition: "all 0.2s",
            }}
          >
            <div style={{ fontSize: 22, marginBottom: 6 }}>{step.icon}</div>
            <div style={{ fontSize: 13, fontWeight: 600, color: COLORS.text }}>{step.title}</div>
            <div style={{ fontSize: 11, color: COLORS.textDim, marginTop: 3 }}>{step.desc}</div>
          </div>
          {i < PIPELINE_STEPS.length - 1 && (
            <div style={{ color: COLORS.textMuted, fontSize: 20, margin: "0 4px", flexShrink: 0 }}>→</div>
          )}
        </div>
      ))}
    </div>
  );
}

function ConfusionMatrix({ data }) {
  const { true_positives: tp, false_positives: fp, false_negatives: fn, true_negatives: tn } = data;
  const precision = tp / (tp + fp) || 0;
  const recall = tp / (tp + fn) || 0;
  const f1 = 2 * precision * recall / (precision + recall) || 0;

  const cells = [
    { label: "True Pos", value: tp, color: COLORS.success, row: 0, col: 0 },
    { label: "False Pos", value: fp, color: COLORS.danger, row: 0, col: 1 },
    { label: "False Neg", value: fn, color: COLORS.accent, row: 1, col: 0 },
    { label: "True Neg", value: tn, color: COLORS.blue, row: 1, col: 1 },
  ];

  return (
    <div>
      <div style={{ display: "grid", gridTemplateColumns: "80px 1fr 1fr", gridTemplateRows: "30px 1fr 1fr", gap: 4, marginBottom: 16 }}>
        <div />
        <div style={{ textAlign: "center", fontSize: 10, color: COLORS.textMuted, alignSelf: "end" }}>PRED: SPOOF</div>
        <div style={{ textAlign: "center", fontSize: 10, color: COLORS.textMuted, alignSelf: "end" }}>PRED: NORMAL</div>
        <div style={{ fontSize: 10, color: COLORS.textMuted, writingMode: "vertical-lr", textAlign: "center", transform: "rotate(180deg)" }}>ACTUAL: SPOOF</div>
        {cells.slice(0, 2).map(c => (
          <div key={c.label} style={{ background: c.color + "22", border: `1px solid ${c.color}44`, borderRadius: 8, padding: 12, textAlign: "center" }}>
            <div style={{ fontSize: 24, fontWeight: 700, color: c.color }}>{c.value}</div>
            <div style={{ fontSize: 10, color: COLORS.textDim }}>{c.label}</div>
          </div>
        ))}
        <div style={{ fontSize: 10, color: COLORS.textMuted, writingMode: "vertical-lr", textAlign: "center", transform: "rotate(180deg)" }}>ACTUAL: NORMAL</div>
        {cells.slice(2).map(c => (
          <div key={c.label} style={{ background: c.color + "22", border: `1px solid ${c.color}44`, borderRadius: 8, padding: 12, textAlign: "center" }}>
            <div style={{ fontSize: 24, fontWeight: 700, color: c.color }}>{c.value}</div>
            <div style={{ fontSize: 10, color: COLORS.textDim }}>{c.label}</div>
          </div>
        ))}
      </div>
      <div style={{ display: "flex", gap: 16, justifyContent: "center" }}>
        {[["Precision", precision], ["Recall", recall], ["F1", f1]].map(([l, v]) => (
          <div key={l} style={{ textAlign: "center" }}>
            <div style={{ fontSize: 18, fontWeight: 700, color: COLORS.accent }}>{(v * 100).toFixed(1)}%</div>
            <div style={{ fontSize: 10, color: COLORS.textDim }}>{l}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function EventTable({ events }) {
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
        <thead>
          <tr style={{ borderBottom: `1px solid ${COLORS.cardBorder}` }}>
            {["Time", "Side", "Size", "Dist", "E[Profit]", "P(Move)", "P(Fill)", "Status"].map(h => (
              <th key={h} style={{ padding: "8px 10px", textAlign: "left", color: COLORS.textMuted, fontWeight: 500, fontSize: 10, textTransform: "uppercase", letterSpacing: 1 }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {events.map((e, i) => (
            <tr key={i} style={{ borderBottom: `1px solid ${COLORS.cardBorder}15`, background: e.actual_is_spoof ? COLORS.dangerDim + "33" : "transparent" }}>
              <td style={{ padding: "8px 10px", color: COLORS.text, fontFamily: "monospace" }}>{e.time_readable}</td>
              <td style={{ padding: "8px 10px" }}>
                <span style={{ background: e.side === "BID" ? COLORS.success + "33" : COLORS.danger + "33", color: e.side === "BID" ? COLORS.success : COLORS.danger, padding: "2px 8px", borderRadius: 4, fontSize: 11, fontWeight: 600 }}>{e.side}</span>
              </td>
              <td style={{ padding: "8px 10px", color: COLORS.text, fontFamily: "monospace" }}>{e.size.toLocaleString()}</td>
              <td style={{ padding: "8px 10px", color: COLORS.textDim }}>{e.distance_ticks}t</td>
              <td style={{ padding: "8px 10px", fontFamily: "monospace", fontWeight: 600, color: e.expected_profit > 0 ? COLORS.success : COLORS.danger }}>{e.expected_profit > 0 ? "+" : ""}{e.expected_profit.toFixed(2)}</td>
              <td style={{ padding: "8px 10px", fontFamily: "monospace", color: COLORS.textDim }}>{(e.p_favorable_move * 100).toFixed(1)}%</td>
              <td style={{ padding: "8px 10px", fontFamily: "monospace", color: COLORS.textDim }}>{(e.p_fake_fill * 100).toFixed(1)}%</td>
              <td style={{ padding: "8px 10px" }}>
                {e.actual_is_spoof ? (
                  <span style={{ color: COLORS.danger, fontWeight: 700, fontSize: 11 }}>🚨 SPOOF</span>
                ) : e.is_suspicious ? (
                  <span style={{ color: COLORS.accent, fontSize: 11 }}>⚠ Flagged</span>
                ) : (
                  <span style={{ color: COLORS.textMuted, fontSize: 11 }}>✓ Normal</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function SpoofingDashboard() {
  const [activeStep, setActiveStep] = useState(null);
  const [tab, setTab] = useState("overview");
  const s = RESULTS.summary;

  const featureData = RESULTS.feature_importance.map(f => ({
    name: f.name.replace(/_/g, " ").replace("score", "").trim(),
    Spoofing: Math.abs(f.spoof_mean),
    Normal: Math.abs(f.normal_mean),
    ratio: f.normal_mean !== 0 ? (f.spoof_mean / f.normal_mean).toFixed(2) : "∞",
  }));

  const scatterData = RESULTS.events.map(e => ({
    x: e.p_favorable_move * 100,
    y: e.p_fake_fill * 100,
    size: e.size,
    profit: e.expected_profit,
    spoof: e.actual_is_spoof,
    suspicious: e.is_suspicious,
  }));

  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "events", label: "Event Scanner" },
    { id: "features", label: "Feature Analysis" },
    { id: "howto", label: "How to Use with Real Data" },
  ];

  return (
    <div style={{ background: COLORS.bg, minHeight: "100vh", color: COLORS.text, fontFamily: "'Inter', -apple-system, sans-serif", padding: 24 }}>
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet" />

      {/* Header */}
      <div style={{ marginBottom: 28 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 6 }}>
          <div style={{ width: 36, height: 36, background: `linear-gradient(135deg, ${COLORS.accent}, ${COLORS.danger})`, borderRadius: 10, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 18 }}>🔍</div>
          <div>
            <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, letterSpacing: -0.5 }}>Spoofing Detection Framework</h1>
            <div style={{ fontSize: 12, color: COLORS.textDim }}>Hawkes Process × Neural Network × Profit Analysis</div>
          </div>
        </div>
      </div>

      {/* Pipeline */}
      <div style={{ marginBottom: 24 }}>
        <PipelineViz activeStep={activeStep} setActiveStep={setActiveStep} />
        {activeStep && (
          <div style={{ background: COLORS.accentDim + "44", border: `1px solid ${COLORS.accent}44`, borderRadius: 10, padding: 14, marginTop: 8, fontSize: 13, color: COLORS.text, lineHeight: 1.6 }}>
            <strong>{PIPELINE_STEPS[activeStep - 1].title}:</strong> {PIPELINE_STEPS[activeStep - 1].detail}
          </div>
        )}
      </div>

      {/* Tabs */}
      <div style={{ display: "flex", gap: 4, marginBottom: 20, borderBottom: `1px solid ${COLORS.cardBorder}`, paddingBottom: 2 }}>
        {tabs.map(t => (
          <button key={t.id} onClick={() => setTab(t.id)} style={{
            background: tab === t.id ? COLORS.accent + "22" : "transparent",
            border: "none", borderBottom: tab === t.id ? `2px solid ${COLORS.accent}` : "2px solid transparent",
            color: tab === t.id ? COLORS.accent : COLORS.textDim,
            padding: "8px 16px", cursor: "pointer", fontSize: 13, fontWeight: 500, borderRadius: "6px 6px 0 0",
          }}>{t.label}</button>
        ))}
      </div>

      {/* Tab Content */}
      {tab === "overview" && (
        <div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 12, marginBottom: 24 }}>
            <StatCard label="Total Events" value={s.total_events.toLocaleString()} sub="Order book messages" />
            <StatCard label="Candidates" value={s.total_candidates.toLocaleString()} sub="Large limit orders" />
            <StatCard label="Flagged" value={s.flagged_suspicious} sub="Suspicious orders" color={COLORS.accent} />
            <StatCard label="Actual Spoofs" value={s.actual_spoofs_in_candidates} sub="In candidate set" color={COLORS.danger} />
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: 20 }}>
              <h3 style={{ margin: "0 0 16px", fontSize: 14, color: COLORS.textDim }}>Confusion Matrix</h3>
              <ConfusionMatrix data={s} />
            </div>

            <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: 20 }}>
              <h3 style={{ margin: "0 0 16px", fontSize: 14, color: COLORS.textDim }}>Risk Map: P(Move) vs P(Fill)</h3>
              <ResponsiveContainer width="100%" height={250}>
                <ScatterChart margin={{ top: 10, right: 10, bottom: 30, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={COLORS.cardBorder} />
                  <XAxis type="number" dataKey="x" name="P(Favorable Move) %" stroke={COLORS.textMuted} fontSize={10} label={{ value: "P(Price Moves) %", position: "bottom", offset: 15, fill: COLORS.textMuted, fontSize: 10 }} />
                  <YAxis type="number" dataKey="y" name="P(Fake Fills) %" stroke={COLORS.textMuted} fontSize={10} label={{ value: "P(Fake Fills) %", angle: -90, position: "insideLeft", offset: 5, fill: COLORS.textMuted, fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 8, fontSize: 11 }}
                    formatter={(v, n) => [typeof v === 'number' ? v.toFixed(1) + "%" : v, n]}
                  />
                  <Scatter data={scatterData} fill={COLORS.blue}>
                    {scatterData.map((entry, i) => (
                      <Cell key={i} fill={entry.spoof ? COLORS.danger : entry.suspicious ? COLORS.accent : COLORS.blue} fillOpacity={entry.spoof ? 0.9 : 0.4} r={entry.spoof ? 8 : 4} />
                    ))}
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
              <div style={{ display: "flex", gap: 16, justifyContent: "center", marginTop: 8, fontSize: 11 }}>
                <span><span style={{ color: COLORS.danger }}>●</span> Actual Spoof</span>
                <span><span style={{ color: COLORS.accent }}>●</span> Flagged</span>
                <span><span style={{ color: COLORS.blue }}>●</span> Normal</span>
              </div>
            </div>
          </div>

          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: 20, marginTop: 16 }}>
            <h3 style={{ margin: "0 0 8px", fontSize: 14, color: COLORS.textDim }}>⚠️ Why Precision Is Low (and what to do about it)</h3>
            <div style={{ fontSize: 13, color: COLORS.text, lineHeight: 1.7 }}>
              <p style={{ margin: "0 0 8px" }}>This baseline uses synthetic data and a simple Gaussian model. In production, you'd improve it by:</p>
              <p style={{ margin: "0 0 4px" }}><strong style={{ color: COLORS.accent }}>1.</strong> Using real LOB data where spoofing patterns have real market impact signatures</p>
              <p style={{ margin: "0 0 4px" }}><strong style={{ color: COLORS.accent }}>2.</strong> Upgrading to a Mixture Density Network (MDN) that captures multi-modal price distributions</p>
              <p style={{ margin: "0 0 4px" }}><strong style={{ color: COLORS.accent }}>3.</strong> Adding time-to-cancel as a feature (spoofers cancel within 50-500ms)</p>
              <p style={{ margin: "0 0 4px" }}><strong style={{ color: COLORS.accent }}>4.</strong> Combining the profit test with the heuristic signals (size anomaly + cancel pattern)</p>
              <p style={{ margin: 0 }}><strong style={{ color: COLORS.accent }}>5.</strong> Calibrating the fill probability model using actual historical fill rates per price level</p>
            </div>
          </div>
        </div>
      )}

      {tab === "events" && (
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: 20 }}>
          <h3 style={{ margin: "0 0 4px", fontSize: 14, color: COLORS.text }}>Top Suspicious Events</h3>
          <p style={{ margin: "0 0 16px", fontSize: 12, color: COLORS.textDim }}>Ranked by expected spoofing profit. Red rows = confirmed spoofing episodes.</p>
          <EventTable events={RESULTS.events} />
        </div>
      )}

      {tab === "features" && (
        <div>
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: 20, marginBottom: 16 }}>
            <h3 style={{ margin: "0 0 16px", fontSize: 14, color: COLORS.textDim }}>Feature Values: Spoofing vs Normal</h3>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={featureData} margin={{ top: 5, right: 20, bottom: 60, left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={COLORS.cardBorder} />
                <XAxis dataKey="name" stroke={COLORS.textMuted} fontSize={10} angle={-25} textAnchor="end" interval={0} />
                <YAxis stroke={COLORS.textMuted} fontSize={10} />
                <Tooltip contentStyle={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 8, fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Spoofing" fill={COLORS.danger} radius={[4, 4, 0, 0]} />
                <Bar dataKey="Normal" fill={COLORS.blue} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: 20 }}>
            <h3 style={{ margin: "0 0 12px", fontSize: 14, color: COLORS.textDim }}>Feature Intuition Guide</h3>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              {[
                { name: "Size Anomaly Score", desc: "Max order size ÷ median size. Spoofers use orders 40-50x the median. This is the single strongest signal.", icon: "📏" },
                { name: "Large Order Asymmetry", desc: "Are large orders concentrated on one side? Spoofers create a one-sided wall of liquidity.", icon: "⚖️" },
                { name: "Order Flow Imbalance", desc: "(Bid activity - Ask activity) / total. Extreme values suggest one-sided pressure.", icon: "📈" },
                { name: "Cancel Imbalance", desc: "Asymmetry in cancellation rates. Spoofers cancel on the fake side shortly after placement.", icon: "❌" },
                { name: "Cancel-to-Place Ratio", desc: "High ratio on one side only = suspicious. Spoofers place then cancel, inflating this ratio.", icon: "🔄" },
                { name: "Hawkes Intensities", desc: "Multi-timescale activity levels. Spoofing creates sudden spikes at fast timescales (β=20) that don't appear at slow ones (β=1).", icon: "⚡" },
              ].map(f => (
                <div key={f.name} style={{ background: COLORS.bg, borderRadius: 8, padding: 14, border: `1px solid ${COLORS.cardBorder}` }}>
                  <div style={{ fontSize: 14, marginBottom: 6 }}>{f.icon} <strong style={{ color: COLORS.accent }}>{f.name}</strong></div>
                  <div style={{ fontSize: 12, color: COLORS.textDim, lineHeight: 1.6 }}>{f.desc}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {tab === "howto" && (
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.cardBorder}`, borderRadius: 12, padding: 24 }}>
          <h3 style={{ margin: "0 0 20px", fontSize: 16, color: COLORS.accent }}>Adapting to Real Market Data</h3>
          
          {[
            {
              step: "1",
              title: "Data Source",
              content: `For equities: ITCH feed (NASDAQ), PITCH (CBOE/BATS), or TAQ data reconstructed into event format. For futures: CME MDP3.0 or FIX drop copies.\n\nRequired fields per event: timestamp (nanosecond precision ideal), event_type (1=add, 2=cancel, 3=trade), side (1=bid, -1=ask), price, size, order_id, best_bid, best_ask.`
            },
            {
              step: "2", 
              title: "Feature Tuning",
              content: `The β (decay) and γ (spatial) parameters need tuning per instrument:\n\n• Liquid large-cap (AAPL, SPY): β = [5, 20, 100], γ = 1.0, lookback = 2s\n• Mid-cap / less liquid: β = [1, 5, 20], γ = 0.5, lookback = 10s\n• Futures (ES, NQ): β = [10, 50, 200], γ = 0.3, lookback = 1s\n\nRule of thumb: 1/β should be roughly the characteristic timescale of order book changes.`
            },
            {
              step: "3",
              title: "Model Upgrade Path",
              content: `sklearn MLP → PyTorch MDN (Mixture Density Network).\n\nThe MDN outputs parameters for 3-5 Gaussian components, capturing multi-modal price distributions. This matters because spoofed markets have bimodal distributions (price either moves as intended or reverts).`
            },
            {
              step: "4",
              title: "Fill Probability Calibration",
              content: `Replace the exponential approximation with empirical fill rates from your data. For each (distance, size) bucket, compute: P(fill | distance, size) = count(filled) / count(placed). This is the single most impactful improvement you can make.`
            },
            {
              step: "5",
              title: "Real-Time Integration",
              content: `1. Maintain a rolling event buffer (last 5-10 seconds)\n2. On each new limit order above the size threshold, compute features from the buffer\n3. Run the profit test\n4. If suspicious, add to watchlist and track the cancel time\n5. If cancelled within 500ms AND profit test was positive → HIGH CONFIDENCE spoof alert`
            },
            {
              step: "6",
              title: "Protecting Your Own Trades",
              content: `When you detect a likely spoof:\n• DO NOT trade in the direction the spoof is trying to push you\n• Wait 500ms-2s for the spoof to resolve\n• If the large order gets cancelled, the pressure was fake — trade the reversal\n• Consider the spoofer's intent: fake bids → price about to go DOWN (they want to buy cheap)`
            }
          ].map(item => (
            <div key={item.step} style={{ marginBottom: 20, paddingBottom: 20, borderBottom: `1px solid ${COLORS.cardBorder}` }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
                <div style={{ width: 28, height: 28, background: COLORS.accent + "22", border: `1px solid ${COLORS.accent}`, borderRadius: "50%", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 13, fontWeight: 700, color: COLORS.accent, flexShrink: 0 }}>{item.step}</div>
                <h4 style={{ margin: 0, fontSize: 14, color: COLORS.text }}>{item.title}</h4>
              </div>
              <div style={{ fontSize: 13, color: COLORS.textDim, lineHeight: 1.7, whiteSpace: "pre-line", paddingLeft: 38 }}>{item.content}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
