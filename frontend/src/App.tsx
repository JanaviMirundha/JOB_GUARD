import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  Check,
  ChevronDown,
  CircleHelp,
  Clipboard,
  FileSearch,
  Fingerprint,
  LockKeyhole,
  Menu,
  RotateCcw,
  Shield,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";

const MAX_LENGTH = 10_000;

type AnalysisResult = {
  risk_score: number;
  threshold: number;
  assessment: "review" | "no_strong_signal";
  model: string;
  warning_signals: DetectedSignal[];
  explanation: Explanation | null;
  sources: GuidelineSource[];
  recommended_steps: string[];
  privacy_notice: string;
  latency_ms: number;
};

type GuidelineSource = {
  source_id: string;
  title: string;
  publisher: string;
  url: string;
  jurisdiction: string;
  excerpt: string;
  relevance_score: number;
};

type WarningSignal = {
  quote: string;
  why_it_matters: string;
  source_ids: string[];
};

type DetectedSignal = {
  signal_id: string;
  quote: string;
  explanation: string;
};

type Explanation = {
  summary: string;
  warning_signals: WarningSignal[];
  recommended_steps: string[];
  mode: string;
  llm_status: string;
  token_usage: { prompt_tokens?: number; completion_tokens?: number } | null;
  estimated_cost_usd: number | null;
  external_provider_used: boolean;
};

type AppStatus = {
  models: {
    stage1: { available: boolean; name: string };
    distilbert: { available: boolean; name: string };
  };
  llm: { configured: boolean };
};

type AgentResult = {
  steps_used: number;
  max_steps: number;
  classification: {
    model: string;
    risk_score: number;
    threshold: number;
    assessment: "review" | "no_strong_signal";
  };
  guidelines: Array<{
    source_id: string;
    title: string;
    url: string;
    excerpt: string;
  }>;
  url_structure: {
    provided: boolean;
    syntax_valid: boolean;
    host: string | null;
    scheme: string | null;
    structural_notes: string[];
    network_accessed: false;
  };
};

const sampleMessage =
  "Congratulations! You have been selected for a remote data entry position. " +
  "Earn $5,000 per week with no experience required. To secure your position, " +
  "purchase our starter equipment package today and send your payment receipt.";

function Logo({ small = false }: { small?: boolean }) {
  return (
    <a className={`brand${small ? " brand--small" : ""}`} href="#" aria-label="JobGuard home">
      <span className="brand__mark"><Shield size={19} strokeWidth={2.25} /></span>
      <span>jobguard<span className="brand__period">.</span></span>
    </a>
  );
}

async function postJson<T>(path: string, body: object): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new Error("JobGuard returned an unreadable response. Please try again.");
  }
  if (!response.ok) {
    const detail =
      typeof data === "object" &&
      data !== null &&
      "detail" in data &&
      typeof data.detail === "string"
        ? data.detail
        : "We couldn’t check that message. Please try again.";
    throw new Error(detail);
  }
  return data as T;
}

function App() {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [agentResult, setAgentResult] = useState<AgentResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [agentLoading, setAgentLoading] = useState(false);
  const [selectedModel, setSelectedModel] = useState<"stage1" | "distilbert">("stage1");
  const [includeRag, setIncludeRag] = useState(true);
  const [useExternalLlm, setUseExternalLlm] = useState(false);
  const [urlToCheck, setUrlToCheck] = useState("");
  const [appStatus, setAppStatus] = useState<AppStatus | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const isReview = result?.assessment === "review";

  useEffect(() => {
    let active = true;
    fetch("/api/status")
      .then((response) => {
        if (!response.ok) throw new Error("JobGuard status is unavailable.");
        return response.json();
      })
      .then((status: AppStatus) => {
        if (active) setAppStatus(status);
      })
      .catch(() => {
        if (active) setAppStatus(null);
      });
    return () => {
      active = false;
    };
  }, []);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = message.trim();
    if (!trimmed) {
      setError("Paste a job message first, and we’ll take a look.");
      textareaRef.current?.focus();
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    setAgentResult(null);
    try {
      const data = await postJson<AnalysisResult>("/api/analyze", {
        message: trimmed,
        model: selectedModel,
        include_rag: includeRag,
        use_llm: useExternalLlm,
      });
      setResult(data);
      window.setTimeout(() => {
        document.querySelector("#results")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }, 50);
    } catch (caught) {
      setError(
        caught instanceof TypeError
          ? "We couldn’t reach JobGuard. Check your connection and try again."
          : caught instanceof Error
            ? caught.message
            : "Something went wrong. Please try again.",
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleAgentReview() {
    const trimmed = message.trim();
    if (!trimmed) {
      setError("Paste a job message first, and we’ll take a look.");
      textareaRef.current?.focus();
      return;
    }
    setAgentLoading(true);
    setError("");
    setAgentResult(null);
    try {
      setAgentResult(
        await postJson<AgentResult>("/api/agent", {
          message: trimmed,
          model: selectedModel,
          url: urlToCheck.trim() || null,
        }),
      );
    } catch (caught) {
      setError(
        caught instanceof TypeError
          ? "We couldn’t reach JobGuard. Check your connection and try again."
          : caught instanceof Error
            ? caught.message
            : "Something went wrong. Please try again.",
      );
    } finally {
      setAgentLoading(false);
    }
  }

  function loadSample() {
    setMessage(sampleMessage);
    setError("");
    setResult(null);
    setAgentResult(null);
    textareaRef.current?.focus();
  }

  function reset() {
    setMessage("");
    setResult(null);
    setAgentResult(null);
    setUrlToCheck("");
    setError("");
    textareaRef.current?.focus();
  }

  return (
    <div className="app-shell">
      <div className="announcement">
        <span className="announcement__sparkle"><Sparkles size={14} /></span>
        A little more confidence in your next career move.
        <a href="#how-it-works">See how it works <ArrowRight size={13} /></a>
      </div>

      <header className="site-header">
        <div className="site-header__inner">
          <Logo />
          <nav className={`main-nav${mobileMenuOpen ? " main-nav--open" : ""}`} aria-label="Main navigation">
            <a href="#checker" onClick={() => setMobileMenuOpen(false)}>Check a message</a>
            <a href="#how-it-works" onClick={() => setMobileMenuOpen(false)}>How it works</a>
            <a href="#safety" onClick={() => setMobileMenuOpen(false)}>Stay savvy</a>
          </nav>
          <a className="header-cta" href="#checker">Check a job <ArrowUpRight size={15} /></a>
          <button
            className="mobile-menu-button"
            type="button"
            aria-label={mobileMenuOpen ? "Close menu" : "Open menu"}
            aria-expanded={mobileMenuOpen}
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          >
            {mobileMenuOpen ? <X size={21} /> : <Menu size={21} />}
          </button>
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero__copy">
            <div className="eyebrow"><span className="eyebrow__dot" /> YOUR CAREER, WITH A SAFER START</div>
            <h1>Good opportunities<br />should <span>feel right.</span></h1>
            <p className="hero__description">
              Not sure about a job message? Give it a quick check for patterns
              that sometimes show up in recruitment scams.
            </p>
            <div className="hero__trust">
              <span><LockKeyhole size={15} /> Private by design</span>
              <span className="trust-divider" />
              <span><Fingerprint size={16} /> No account needed</span>
            </div>
            <a className="text-link" href="#checker">Check a message <ArrowDown size={15} /></a>
          </div>

          <div className="hero-art" aria-hidden="true">
            <div className="hero-art__halo" />
            <div className="hero-art__orbit hero-art__orbit--one" />
            <div className="hero-art__orbit hero-art__orbit--two" />
            <div className="hero-art__spark hero-art__spark--one">✳</div>
            <div className="hero-art__spark hero-art__spark--two">✦</div>
            <div className="hero-art__card">
              <div className="hero-art__card-top">
                <span className="hero-art__mini-logo"><Shield size={16} /></span>
                <span className="hero-art__card-caption">A SECOND LOOK</span>
                <span className="hero-art__card-dots">•••</span>
              </div>
              <div className="hero-art__document">
                <span className="hero-art__doc-icon"><FileSearch size={20} /></span>
                <span className="hero-art__doc-lines"><i /><i /><i /></span>
              </div>
              <div className="hero-art__reading">
                <span className="hero-art__reading-dot" />
                <span>Reading between the lines</span>
              </div>
              <div className="hero-art__progress"><i /></div>
              <div className="hero-art__card-foot"><span>YOUR MESSAGE</span><span>JUST FOR YOU</span></div>
            </div>
            <div className="hero-art__note">
              <span className="hero-art__note-icon"><Check size={15} /></span>
              <span><strong>Your words stay yours.</strong><small>Never saved or shared.</small></span>
            </div>
            <div className="hero-art__pill"><span /> A little peace of mind</div>
          </div>
          <div className="hero__bottom-note"><span>01</span> A thoughtful first step</div>
        </section>

        <section className="checker-section" id="checker">
          <div className="section-heading">
            <div className="eyebrow"><span className="eyebrow__dot" /> THE QUICK CHECK</div>
            <h2>Let’s look a little closer.</h2>
            <p>Paste a job offer, recruiter DM, or listing. We’ll check it for you.</p>
          </div>

          <div className="checker-layout">
            <form className="checker-card" onSubmit={handleSubmit}>
              <div className="checker-card__top">
                <div className="checker-card__title">
                  <span className="checker-card__icon"><FileSearch size={19} /></span>
                  <span><strong>Paste your message</strong><small>Job descriptions, emails, or recruiter texts</small></span>
                </div>
                <span className="private-badge"><LockKeyhole size={12} /> PRIVATE</span>
              </div>
              <label className="sr-only" htmlFor="job-message">Paste the job message you want to check</label>
              <textarea
                id="job-message"
                ref={textareaRef}
                value={message}
                onChange={(event) => {
                  setMessage(event.target.value.slice(0, MAX_LENGTH));
                  setError("");
                  setResult(null);
                }}
                maxLength={MAX_LENGTH}
                placeholder={"Paste the job message you’re unsure about here...\n\nThe job offer, a recruiter’s email, a text message — any of it is fine."}
                aria-describedby="message-count privacy-note"
                disabled={loading || agentLoading}
              />
              <div className="checker-card__meta">
                <span id="privacy-note"><LockKeyhole size={13} /> Your message isn’t stored.</span>
                <span id="message-count">{message.length.toLocaleString()} / {MAX_LENGTH.toLocaleString()}</span>
              </div>
              {error && <p className="form-error" role="alert">{error}</p>}
              <div className="checker-card__actions">
                <button className="analyze-button" type="submit" disabled={loading || !message.trim()}>
                  {loading ? <><span className="spinner" /> Taking a closer look…</> : <>Check this message <ArrowRight size={17} /></>}
                </button>
                <button className="sample-button" type="button" onClick={loadSample} disabled={loading || agentLoading}>
                  <Clipboard size={15} /> Try a sample
                </button>
                {message && (
                  <button className="clear-button" type="button" onClick={reset} disabled={loading || agentLoading} aria-label="Clear message">
                    <RotateCcw size={15} />
                  </button>
                )}
              </div>
              <fieldset className="model-choice">
                <legend>Choose a model</legend>
                <label className={selectedModel === "stage1" ? "model-option model-option--selected" : "model-option"}>
                  <input
                    type="radio"
                    name="model"
                    value="stage1"
                    checked={selectedModel === "stage1"}
                    onChange={() => setSelectedModel("stage1")}
                    disabled={loading || agentLoading}
                  />
                  <span><strong>Fast baseline</strong><small>TF-IDF + Logistic Regression</small></span>
                  <span className="model-available"><Check size={12} /> Ready</span>
                </label>
                {appStatus?.models.distilbert.available && (
                  <label className={`model-option${selectedModel === "distilbert" ? " model-option--selected" : ""}`}>
                    <input
                      type="radio"
                      name="model"
                      value="distilbert"
                      checked={selectedModel === "distilbert"}
                      onChange={() => setSelectedModel("distilbert")}
                      disabled={loading || agentLoading}
                    />
                    <span><strong>DistilBERT</strong><small>Fine-tuned transformer</small></span>
                    <span className="model-available"><Check size={12} /> Ready</span>
                  </label>
                )}
              </fieldset>
              <div className="rag-controls">
                <label className="check-option">
                  <input
                    type="checkbox"
                    checked={includeRag}
                    onChange={(event) => setIncludeRag(event.target.checked)}
                    disabled={loading}
                  />
                  <span><strong>Include safety-guideline sources</strong><small>Search official guidance and attach citations</small></span>
                </label>
                {appStatus?.llm.configured && (
                  <label className="check-option">
                    <input
                      type="checkbox"
                      checked={useExternalLlm}
                      onChange={(event) => setUseExternalLlm(event.target.checked)}
                      disabled={loading}
                    />
                    <span><strong>Use external AI explanation <em>optional</em></strong><small>
                      Opt in to send this redacted message to the configured provider
                    </small></span>
                  </label>
                )}
              </div>
              <div className="agent-tools">
                <div className="agent-tools__intro">
                  <span className="agent-tools__icon"><ShieldAlert size={16} /></span>
                  <span><strong>Bounded assistant</strong><small>3 fixed steps · URLs are checked locally, never opened</small></span>
                </div>
                <label className="sr-only" htmlFor="url-check">Optional URL to inspect without visiting</label>
                <div className="agent-tools__form">
                  <input
                    id="url-check"
                    type="url"
                    maxLength={2048}
                    value={urlToCheck}
                    onChange={(event) => setUrlToCheck(event.target.value.slice(0, 2048))}
                    placeholder="Optional URL — structure only, no visit"
                    disabled={loading || agentLoading}
                  />
                  <button type="button" onClick={handleAgentReview} disabled={loading || agentLoading || !message.trim()}>
                    {agentLoading ? <><span className="spinner spinner--dark" /> Checking…</> : <>Run 3-step review <ArrowRight size={14} /></>}
                  </button>
                </div>
              </div>
              <div className="checker-card__foot">
                <span><Shield size={14} /> A guide, not a guarantee.</span>
                <span>Usually takes a few seconds</span>
              </div>
            </form>

            <aside className="aside-card">
              <div className="aside-card__top"><span className="aside-card__icon"><CircleHelp size={17} /></span><span>A gentle reminder</span></div>
              <h3>A quick check<br />is just a first step.</h3>
              <p>Our model looks for patterns in the wording. It can miss things, and it can get things wrong.</p>
              <div className="aside-card__rule" />
              <div className="aside-card__tip">
                <span className="tip-number">01</span>
                <span><strong>Trust your instincts.</strong><small>If something feels off, pause and verify.</small></span>
              </div>
              <div className="aside-card__tip">
                <span className="tip-number">02</span>
                <span><strong>Never pay to get hired.</strong><small>Be wary of upfront fees or equipment costs.</small></span>
              </div>
              <a className="aside-card__link" href="#safety">A few more things to look for <ArrowRight size={14} /></a>
            </aside>
          </div>

          {result && (
            <section className={`result-card${isReview ? " result-card--review" : ""}`} id="results" aria-live="polite">
              <div className="result-card__icon">{isReview ? <ShieldAlert size={22} /> : <Shield size={22} />}</div>
              <div className="result-card__body">
                <span className="result-card__eyebrow">YOUR CHECK-IN</span>
                <h3>{isReview ? "Some patterns are worth a closer look." : "No strong warning pattern stood out."}</h3>
                <p>
                  {isReview
                    ? "This message shares patterns the model has seen in some reported scam postings. It isn’t a verdict about the sender or the job."
                    : "That’s encouraging, but it doesn’t confirm that a job or sender is legitimate. Keep verifying before you share information or make a decision."}
                </p>
                <div className="result-card__score">
                  <span>{result.model === "distilbert" ? "DistilBERT signal" : "Baseline signal"}</span>
                  <div className="score-track"><i style={{ width: `${Math.round(result.risk_score * 100)}%` }} /></div>
                  <strong>{Math.round(result.risk_score * 100)}%</strong>
                </div>
                <span className="result-card__caveat">A model estimate, not the chance that this specific job is a scam.</span>
                <p className="result-card__privacy">{result.privacy_notice} · {result.latency_ms} ms</p>
                {!result.explanation && result.warning_signals.length > 0 && (
                  <div className="result-detail">
                    <strong>Text to double-check</strong>
                    {result.warning_signals.map((signal, index) => (
                      <article className="warning-item" key={`${signal.quote}-${index}`}>
                        <blockquote>“{signal.quote}”</blockquote>
                        <p>{signal.explanation}</p>
                      </article>
                    ))}
                  </div>
                )}
                {!result.explanation && result.recommended_steps.length > 0 && (
                  <div className="result-steps">
                    <strong>Practical next steps</strong>
                    <ul>{result.recommended_steps.map((step) => <li key={step}>{step}</li>)}</ul>
                  </div>
                )}
                {result.explanation && (
                  <div className="result-detail">
                    <div className="result-detail__heading">
                      <strong>What to double-check</strong>
                      <span>{result.explanation.mode === "llm_grounded" ? "AI-assisted · sources checked" : "Local evidence summary"}</span>
                    </div>
                    <p className="result-detail__summary">{result.explanation.summary}</p>
                    {result.explanation.warning_signals.map((signal, index) => (
                      <article className="warning-item" key={`${signal.quote}-${index}`}>
                        <blockquote>“{signal.quote}”</blockquote>
                        <p>{signal.why_it_matters}</p>
                        {signal.source_ids.length > 0 && (
                          <span className="warning-item__citation">
                            Sources: {signal.source_ids.join(", ")}
                          </span>
                        )}
                      </article>
                    ))}
                    {result.recommended_steps.length > 0 && (
                      <div className="result-steps">
                        <strong>Practical next steps</strong>
                        <ul>{result.recommended_steps.map((step) => <li key={step}>{step}</li>)}</ul>
                      </div>
                    )}
                    {result.sources.length > 0 && (
                      <div className="source-list">
                        <strong>Guidance used</strong>
                        {result.sources.map((source) => (
                          <a
                            key={`${source.source_id}-${source.url}`}
                            href={source.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="source-item"
                          >
                            <span className="source-item__meta">{source.source_id} · {source.publisher} · {source.jurisdiction}</span>
                            <span className="source-item__title">{source.title} <ArrowUpRight size={13} /></span>
                            <span className="source-item__excerpt">{source.excerpt}</span>
                          </a>
                        ))}
                      </div>
                    )}
                    {result.explanation.external_provider_used && result.explanation.token_usage && (
                      <p className="result-detail__usage">
                        Provider-reported tokens: {result.explanation.token_usage.prompt_tokens ?? "—"} in / {result.explanation.token_usage.completion_tokens ?? "—"} out
                        {result.explanation.estimated_cost_usd !== null && ` · estimated $${result.explanation.estimated_cost_usd.toFixed(5)}`}
                      </p>
                    )}
                    {result.explanation.mode === "local_fallback" && (
                      <p className="result-detail__fallback">
                        {result.explanation.llm_status === "missing_api_key"
                          ? "No external LLM is configured. This explanation was generated locally from detected text and retrieved guidance."
                          : result.explanation.llm_status === "disabled"
                            ? "External AI was not selected. This explanation was generated locally."
                            : "The external LLM was unavailable or returned an unusable response; the local evidence summary is shown."}
                      </p>
                    )}
                  </div>
                )}
              </div>
              <button className="result-card__dismiss" type="button" onClick={() => setResult(null)} aria-label="Dismiss results"><X size={18} /></button>
            </section>
          )}

          {agentResult && (
            <section className="agent-result" aria-live="polite">
              <div className="agent-result__top">
                <span className="agent-result__icon"><ShieldAlert size={18} /></span>
                <span><strong>Bounded review complete</strong><small>{agentResult.steps_used} of {agentResult.max_steps} allowed steps · no external browsing</small></span>
              </div>
              <p>
                Classifier signal: <strong>{Math.round(agentResult.classification.risk_score * 100)}%</strong>.
                This is not a verdict about the sender or the job.
              </p>
              <div className="agent-result__url">
                <strong>URL structure check</strong>
                <span>{agentResult.url_structure.provided
                  ? `Host: ${agentResult.url_structure.host ?? "not parsed"} · ${agentResult.url_structure.scheme ?? "no recognized scheme"}`
                  : "No URL was supplied or found in the message."}</span>
                {agentResult.url_structure.structural_notes.map((note) => <small key={note}>{note}</small>)}
                <small>The URL was not visited, resolved, or fetched.</small>
              </div>
              {agentResult.guidelines.length > 0 && (
                <div className="agent-result__sources">
                  <strong>Guideline search</strong>
                  {agentResult.guidelines.map((source) => <a key={source.source_id} href={source.url} target="_blank" rel="noopener noreferrer">{source.source_id}: {source.title} <ArrowUpRight size={12} /></a>)}
                </div>
              )}
            </section>
          )}
        </section>

        <section className="how-section" id="how-it-works">
          <div className="how-section__intro">
            <div className="eyebrow"><span className="eyebrow__dot" /> SIMPLE BY DESIGN</div>
            <h2>Just a little more<br />clarity. <span>That’s all.</span></h2>
            <p>No accounts, no judgment, no big promises. Just a quick look at the words in front of you.</p>
          </div>
          <div className="steps">
            <article className="step-card">
              <span className="step-card__number">01</span>
              <span className="step-card__icon step-card__icon--lavender"><Clipboard size={21} /></span>
              <h3>Bring the message</h3>
              <p>Paste the job post or recruiter note that’s giving you pause.</p>
            </article>
            <article className="step-card">
              <span className="step-card__number">02</span>
              <span className="step-card__icon step-card__icon--mint"><Sparkles size={21} /></span>
              <h3>We look for patterns</h3>
              <p>A text model checks for wording seen in some reported scam postings.</p>
            </article>
            <article className="step-card">
              <span className="step-card__number">03</span>
              <span className="step-card__icon step-card__icon--peach"><Shield size={21} /></span>
              <h3>You stay in control</h3>
              <p>Use the result as one small input. The final call is always yours.</p>
            </article>
          </div>
        </section>

        <section className="safety-section" id="safety">
          <div className="safety-card">
            <div className="safety-card__icon"><ShieldAlert size={20} /></div>
            <div className="safety-card__content">
              <span className="eyebrow">A FEW THINGS WORTH REMEMBERING</span>
              <h2>Good to know, wherever you’re headed.</h2>
              <div className="safety-grid">
                <div><span className="safety-grid__check"><Check size={14} /></span><span><strong>Upfront fees are a red flag.</strong><small>Legitimate employers shouldn’t charge you to apply or get hired.</small></span></div>
                <div><span className="safety-grid__check"><Check size={14} /></span><span><strong>Verify through official channels.</strong><small>Find the company’s careers page yourself, not through a message link.</small></span></div>
                <div><span className="safety-grid__check"><Check size={14} /></span><span><strong>Be careful with personal details.</strong><small>Don’t share financial or identity information before verifying an offer.</small></span></div>
                <div><span className="safety-grid__check"><Check size={14} /></span><span><strong>Take time before you decide.</strong><small>Pressure to act immediately is a good reason to slow down.</small></span></div>
              </div>
            </div>
          </div>
          <a className="back-to-check" href="#checker">Have a message to check? <span>Start here <ArrowRight size={14} /></span></a>
        </section>
      </main>

      <footer className="site-footer">
        <div className="site-footer__main">
          <div className="site-footer__brand">
            <Logo small />
            <p>A little more confidence<br />in your next career move.</p>
          </div>
          <div className="site-footer__note">
            <span className="site-footer__note-icon"><LockKeyhole size={15} /></span>
            <span><strong>Your message isn’t stored.</strong><small>We analyze it, return a result, and let it go.</small></span>
          </div>
          <a className="site-footer__top" href="#">Back to top <ChevronDown size={14} /></a>
        </div>
        <div className="site-footer__bottom">
          <span>© 2026 JobGuard. Made with care.</span>
          <span>AI can make mistakes. Please verify independently.</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
