import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";

const groups = {
  "Finite Automata": [
    "fa.simulate", "fa.remove_epsilon", "fa.determinize",
    "fa.minimize", "fa.to_regex", "fa.language_operation",
    "fa.to_regular_grammar"
  ],
  "Regular Languages": [
    "regex.to_enfa", "regex.membership", "regular_grammar.to_fa"
  ],
  "Context-Free Grammar": [
    "cfg.simplify", "cfg.to_cnf", "cfg.to_gnf",
    "cfg.derive", "cfg.generate"
  ],
  "Pushdown Automata": [
    "pda.simulate", "pda.membership", "pda.to_cfg",
    "pda.convert_acceptance"
  ],
  "Turing Machine": ["tm.simulate"]
};

const templates = {
  "fa.simulate": {
    machine: {
      type: "DFA", states: ["q0", "q1"], alphabet: ["a", "b"],
      start_state: "q0", accept_states: ["q1"],
      transitions: [
        { id: "t1", from: "q0", symbol: "a", to: "q1" },
        { id: "t2", from: "q0", symbol: "b", to: "q0" },
        { id: "t3", from: "q1", symbol: "a", to: "q0" },
        { id: "t4", from: "q1", symbol: "b", to: "q1" }
      ]
    },
    word: "a"
  },
  "regex.membership": { regex: "a(b|c)*", word: "ab" },
  "regex.to_enfa": { regex: "a(b|c)*" },
  "cfg.simplify": {
    grammar: {
      type: "CFG", variables: ["S", "A"], terminals: ["a"],
      start_symbol: "S",
      productions: [
        { id: "p1", lhs: "S", rhs: ["A"] },
        { id: "p2", lhs: "A", rhs: ["a"] }
      ]
    }
  },
  "cfg.to_cnf": {
    grammar: {
      type: "CFG", variables: ["S", "A"], terminals: ["a"],
      start_symbol: "S",
      productions: [
        { id: "p1", lhs: "S", rhs: ["A", "A"] },
        { id: "p2", lhs: "A", rhs: ["a"] }
      ]
    }
  },
  "cfg.to_gnf": {
    grammar: {
      type: "CFG", variables: ["S", "A"], terminals: ["a"],
      start_symbol: "S",
      productions: [
        { id: "p1", lhs: "S", rhs: ["a", "A"] },
        { id: "p2", lhs: "A", rhs: ["a"] }
      ]
    }
  },
  "cfg.derive": {
    grammar: {
      type: "CFG", variables: ["S"], terminals: ["a"],
      start_symbol: "S",
      productions: [{ id: "p1", lhs: "S", rhs: ["a"] }]
    },
    word: "a", mode: "leftmost"
  },
  "cfg.generate": {
    grammar: {
      type: "CFG", variables: ["S"], terminals: ["a"],
      start_symbol: "S",
      productions: [{ id: "p1", lhs: "S", rhs: ["a"] }]
    }
  },
  "pda.simulate": {
    machine: {
      type: "PDA", states: ["q0", "q1"], alphabet: ["a"],
      stack_alphabet: ["Z", "A"], start_state: "q0",
      initial_stack_symbol: "Z", accept_states: ["q1"],
      acceptance: "final_state",
      transitions: [
        { id: "t1", from: "q0", input_symbol: "a", pop: "Z", push: ["Z", "A"], to: "q1" }
      ]
    },
    word: "a"
  },
  "pda.membership": {
    machine: {
      type: "PDA", states: ["q0", "q1"], alphabet: ["a"],
      stack_alphabet: ["Z", "A"], start_state: "q0",
      initial_stack_symbol: "Z", accept_states: ["q1"],
      acceptance: "final_state",
      transitions: [
        { id: "t1", from: "q0", input_symbol: "a", pop: "Z", push: ["Z", "A"], to: "q1" }
      ]
    },
    word: "a"
  },
  "pda.to_cfg": {
    machine: {
      type: "PDA", states: ["q0"], alphabet: ["a"],
      stack_alphabet: ["Z"], start_state: "q0",
      initial_stack_symbol: "Z", accept_states: [],
      acceptance: "empty_stack",
      transitions: [
        { id: "t1", from: "q0", input_symbol: "a", pop: "Z", push: [], to: "q0" }
      ]
    }
  },
  "pda.convert_acceptance": {
    machine: {
      type: "PDA", states: ["q0", "q1"], alphabet: ["a"],
      stack_alphabet: ["Z"], start_state: "q0",
      initial_stack_symbol: "Z", accept_states: ["q1"],
      acceptance: "final_state",
      transitions: [
        { id: "t1", from: "q0", input_symbol: "a", pop: "Z", push: ["Z"], to: "q1" }
      ]
    },
    acceptance: "empty_stack"
  },
  "tm.simulate": {
    machine: {
      type: "TM", deterministic: true,
      states: ["q0", "q1"], alphabet: ["a"],
      tape_alphabet: ["a", "_"], blank_symbol: "_",
      start_state: "q0", accept_states: ["q1"], reject_states: [],
      transitions: [
        { id: "t1", from: "q0", read: "a", write: "a", move: "R", to: "q1" }
      ]
    },
    word: "a"
  }
};

const descriptions = {
  "fa.simulate": "Simulate a finite automaton on an input word.",
  "regex.membership": "Check whether a word matches a regular expression.",
  "regex.to_enfa": "Convert a regular expression to an epsilon-NFA.",
  "cfg.simplify": "Remove useless, unreachable, epsilon and unit productions.",
  "cfg.to_cnf": "Convert a context-free grammar to Chomsky Normal Form.",
  "cfg.to_gnf": "Convert a context-free grammar to Greibach Normal Form.",
  "cfg.derive": "Find a leftmost or rightmost derivation.",
  "cfg.generate": "Generate strings from a context-free grammar.",
  "pda.simulate": "Simulate a pushdown automaton.",
  "pda.membership": "Check membership in a PDA language.",
  "pda.to_cfg": "Convert a pushdown automaton to a CFG.",
  "pda.convert_acceptance": "Convert between final-state and empty-stack acceptance.",
  "tm.simulate": "Simulate a Turing machine."
};

function pretty(value) {
  return JSON.stringify(value, null, 2);
}

export default function App() {
  const [operations, setOperations] = useState([]);
  const [operation, setOperation] = useState("fa.simulate");
  const [input, setInput] = useState(pretty(templates["fa.simulate"]));
  const [options, setOptions] = useState('{}');
  const [session, setSession] = useState(null);
  const [rawResult, setRawResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking");
  const [showOptions, setShowOptions] = useState(false);

  useEffect(() => {
    fetch(`${API}/api/health`)
      .then(r => {
        if (!r.ok) throw new Error("API unavailable");
        return r.json();
      })
      .then(data => {
        setOperations(data.supported_operations || []);
        setApiStatus("online");
      })
      .catch(() => setApiStatus("offline"));
  }, []);

  const availableGroups = useMemo(() =>
    Object.entries(groups).map(([name, items]) => ({
      name, items: items.filter(item => operations.includes(item))
    })).filter(group => group.items.length > 0),
    [operations]
  );

  function changeOperation(value) {
    setOperation(value);
    setInput(pretty(templates[value] || {}));
    setSession(null);
    setRawResult(null);
    setError("");
  }

  async function request(path, method = "POST", body) {
    const response = await fetch(`${API}${path}`, {
      method,
      headers: { "Content-Type": "application/json" },
      ...(body === undefined ? {} : { body: JSON.stringify(body) })
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || data.error?.message || `HTTP ${response.status}`);
    }
    return data;
  }

  async function execute() {
    setLoading(true);
    setError("");
    setSession(null);
    setRawResult(null);
    try {
      const parsedInput = JSON.parse(input);
      const parsedOptions = JSON.parse(options || "{}");
      const data = await request("/api/sessions", "POST", {
        operation,
        input: parsedInput,
        options: parsedOptions
      });
      setSession(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  async function step(action, body) {
    if (!session?.session_id) return;
    setLoading(true);
    setError("");
    try {
      const data = await request(
        `/api/sessions/${session.session_id}/${action}`,
        "POST",
        body
      );
      setSession(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  async function executeDirect() {
    setLoading(true);
    setError("");
    setSession(null);
    try {
      const data = await request("/api/execute", "POST", {
        schema_version: "1.0",
        request_id: `GUI-${Date.now()}`,
        operation,
        input: JSON.parse(input),
        options: JSON.parse(options || "{}")
      });
      setRawResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  const frame = session?.current_frame;
  const result = session?.result || rawResult?.result;
  const branches = session?.branches || [];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">λ</div>
          <div>
            <div className="brand-title">Automata Lab</div>
            <div className="brand-subtitle">Formal Languages & Automata Workbench</div>
          </div>
        </div>
        <div className={`connection ${apiStatus}`}>
          <span className="connection-dot" />
          API {apiStatus === "online" ? "Connected" : apiStatus === "offline" ? "Offline" : "Checking"}
        </div>
      </header>

      <main className="workspace">
        <section className="intro">
          <div className="eyebrow">COMPUTATIONAL THEORY WORKSPACE</div>
          <h1>Explore. Execute. Understand.</h1>
          <p>Build automata and grammars, run algorithms, and inspect every execution step.</p>
        </section>

        <div className="main-grid">
          <section className="panel editor-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">01 / CONFIGURATION</span>
                <h2>Operation Editor</h2>
              </div>
              <span className="panel-icon">⌘</span>
            </div>

            <label className="field-label" htmlFor="operation">Choose an operation</label>
            <select id="operation" value={operation} onChange={e => changeOperation(e.target.value)}>
              {availableGroups.map(group => (
                <optgroup key={group.name} label={group.name}>
                  {group.items.map(item => <option key={item} value={item}>{item}</option>)}
                </optgroup>
              ))}
            </select>

            <div className="operation-description">
              <span className="description-mark">i</span>
              {descriptions[operation] || "Execute the selected operation using the project API."}
            </div>

            <div className="editor-label-row">
              <label className="field-label" htmlFor="input-json">Input JSON</label>
              <button className="text-button" onClick={() => setInput(pretty(templates[operation] || {}))}>Reset example</button>
            </div>
            <textarea id="input-json" className="code-editor" spellCheck="false" value={input} onChange={e => setInput(e.target.value)} />

            <button className="options-toggle" onClick={() => setShowOptions(!showOptions)}>
              <span>{showOptions ? "−" : "+"}</span> Advanced options
            </button>
            {showOptions && (
              <textarea className="options-editor" spellCheck="false" value={options} onChange={e => setOptions(e.target.value)} />
            )}

            <div className="action-row">
              <button className="primary-button" disabled={loading || apiStatus !== "online"} onClick={execute}>
                {loading ? "Working..." : "▶  Execute with Trace"}
              </button>
              <button className="secondary-button" disabled={loading || apiStatus !== "online"} onClick={executeDirect}>
                Direct Run
              </button>
            </div>
            <p className="editor-footnote">Execution uses the backend validator and dispatcher. Trace mode enables step navigation.</p>
          </section>

          <section className="panel result-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">02 / EXECUTION</span>
                <h2>Execution Monitor</h2>
              </div>
              <span className="panel-icon">◉</span>
            </div>

            {!session && !rawResult && (
              <div className="empty-state">
                <div className="empty-graphic">
                  <div className="empty-node node-a" />
                  <div className="empty-line" />
                  <div className="empty-node node-b" />
                </div>
                <h3>Ready when you are</h3>
                <p>Select an operation and execute it to see its result and execution trace here.</p>
              </div>
            )}

            {session && (
              <>
                <div className="status-row">
                  <span className={`status-pill ${session.ok ? "success" : "failure"}`}>{session.status}</span>
                  <span className="step-count">Step {session.current_index + 1} / {session.total_frames}</span>
                </div>

                <div className="progress-track">
                  <div className="progress-value" style={{ width: `${session.total_frames ? ((session.current_index + 1) / session.total_frames) * 100 : 0}%` }} />
                </div>

                <div className="step-controls">
                  <button disabled={!session.can_step_backward || loading} onClick={() => step("reset")}>↤</button>
                  <button disabled={!session.can_step_backward || loading} onClick={() => step("prev")}>← Previous</button>
                  <button disabled={!session.can_step_forward || loading} onClick={() => step("next")}>Next →</button>
                  <button disabled={!session.can_step_forward || loading} onClick={() => step("goto", { index: session.total_frames - 1 })}>↦</button>
                </div>

                {branches.length > 0 && (
                  <div className="branch-area">
                    <label className="field-label">Simulation branches</label>
                    <select value={session.active_branch_id || ""} onChange={e => step("branch", { branch_id: e.target.value || null })}>
                      <option value="">Full execution trace</option>
                      {branches.map(b => (
                        <option key={b.branch_id} value={b.branch_id}>
                          {b.branch_id} · {b.final_state} · {b.is_accepting ? "Accepting" : "Other"}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <div className="data-block">
                  <div className="data-heading">CURRENT CONFIGURATION</div>
                  <pre>{frame ? pretty(frame) : "No trace frame available."}</pre>
                </div>
              </>
            )}

            {rawResult && (
              <div className="data-block">
                <div className="data-heading">DIRECT EXECUTION RESPONSE</div>
                <pre>{pretty(rawResult)}</pre>
              </div>
            )}

            {error && <div className="error-box"><strong>Execution error</strong><span>{error}</span></div>}
            {session?.error && <div className="error-box"><strong>{session.error.code || "Error"}</strong><span>{session.error.message}</span></div>}
          </section>
        </div>

        {(result || session?.error) && (
          <section className="panel output-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">03 / OUTPUT</span>
                <h2>Result Details</h2>
              </div>
              {result?.accepted !== undefined && (
                <span className={`status-pill ${result.accepted === true ? "success" : result.accepted === false ? "failure" : "warning"}`}>
                  {result.accepted === true ? "Accepted" : result.accepted === false ? "Rejected" : "Incomplete"}
                </span>
              )}
            </div>
            <pre className="result-json">{pretty(result || session?.error)}</pre>
          </section>
        )}

        <footer>
          <span>Automata Lab</span>
          <span>Powered by Python · FastAPI · React</span>
        </footer>
      </main>
    </div>
  );
}
