import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Check,
  FileText,
  LoaderCircle,
  Paperclip,
  Plus,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
const MAX_FILE_BYTES = 20 * 1024 * 1024;

async function readResponse(response) {
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.error?.message || "The request could not be completed.");
  }
  return body;
}

function renderAnswer(answer, sources, onCitationClick) {
  return answer.split(/(\[S\d+\])/g).map((part, index) => {
    const match = part.match(/^\[S(\d+)\]$/);
    if (!match) return <span key={`${part}-${index}`}>{part}</span>;
    const sourceIndex = Number(match[1]) - 1;
    if (!sources[sourceIndex]) return <span key={`${part}-${index}`}>{part}</span>;
    return (
      <button
        className="citation-link"
        key={`${part}-${index}`}
        onClick={() => onCitationClick(sourceIndex)}
        type="button"
        aria-label={`Show source ${match[1]}`}
      >
        {part}
      </button>
    );
  });
}

function App() {
  const [documents, setDocuments] = useState([]);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [deletingDocument, setDeletingDocument] = useState("");
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [expandedSource, setExpandedSource] = useState("");
  const fileInput = useRef(null);
  const chatEnd = useRef(null);

  async function refreshDocuments() {
    try {
      const response = await fetch(`${API_BASE}/documents`);
      setDocuments(await readResponse(response));
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  useEffect(() => {
    refreshDocuments();
  }, []);

  useEffect(() => {
    chatEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy]);

  async function uploadFile(file) {
    if (!file) return;
    setError("");
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Choose a PDF file.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setError("The PDF must be 20 MB or smaller.");
      return;
    }

    const body = new FormData();
    body.append("file", file);
    setUploading(true);
    try {
      const response = await fetch(`${API_BASE}/documents`, { method: "POST", body });
      await readResponse(response);
      await refreshDocuments();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function deleteDocument(document) {
    setError("");
    setDeletingDocument(document.id);
    try {
      const response = await fetch(`${API_BASE}/documents/${document.id}`, { method: "DELETE" });
      if (!response.ok) await readResponse(response);
      await refreshDocuments();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setDeletingDocument("");
    }
  }

  async function submitQuestion(event) {
    event.preventDefault();
    const submittedQuestion = question.trim();
    if (!submittedQuestion || busy) return;

    setError("");
    setQuestion("");
    setBusy(true);
    const history = messages.slice(-6).map((message) => ({
      role: message.role,
      content: (message.role === "assistant" ? message.answer : message.content).slice(-4000),
    }));
    setMessages((current) => [
      ...current,
      { role: "user", content: submittedQuestion },
      { role: "assistant", answer: "", sources: [], streaming: true },
    ]);
    try {
      const response = await fetch(`${API_BASE}/ask?stream=true`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: submittedQuestion, history }),
      });
      if (!response.ok) await readResponse(response);
      if (!response.headers.get("content-type")?.includes("text/event-stream")) {
        const answer = await response.json();
        setMessages((current) => current.map((message, index) => (
          index === current.length - 1 ? { role: "assistant", ...answer, streaming: false } : message
        )));
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() || "";
        for (const frame of frames) {
          const lines = frame.split(/\r?\n/);
          const eventName = lines.find((line) => line.startsWith("event: "))?.slice(7);
          const dataLine = lines.find((line) => line.startsWith("data: "))?.slice(6);
          if (!eventName || !dataLine) continue;
          const data = JSON.parse(dataLine);
          if (eventName === "sources") {
            setMessages((current) => current.map((message, index) => (
              index === current.length - 1 ? { ...message, sources: data.sources } : message
            )));
          } else if (eventName === "token") {
            setMessages((current) => current.map((message, index) => (
              index === current.length - 1
                ? { ...message, answer: message.answer + data.token }
                : message
            )));
          } else if (eventName === "done") {
            setMessages((current) => current.map((message, index) => (
              index === current.length - 1
                ? { ...message, answer: data.answer, sources: data.sources, streaming: false }
                : message
            )));
          } else if (eventName === "error") {
            throw new Error(data.message);
          }
        }
        if (done) break;
      }
    } catch (requestError) {
      setMessages((current) => current.filter((message) => !message.streaming));
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  function showSource(messageIndex, sourceIndex) {
    const sourceKey = `${messageIndex}-${sourceIndex}`;
    setExpandedSource((current) => (current === sourceKey ? "" : sourceKey));
    requestAnimationFrame(() => {
      document.getElementById(`source-${sourceKey}`)?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    });
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    uploadFile(event.dataTransfer.files[0]);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="DocuMind home">
          <span className="brand-mark"><Sparkles size={17} strokeWidth={2.2} /></span>
          <span>documind</span>
        </a>
        <div className="workspace-label"><span className="status-dot" /> DOCUMENT WORKSPACE</div>
        <div className="topbar-count">{documents.length} {documents.length === 1 ? "document" : "documents"}</div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-heading">
            <div>
              <p className="eyebrow">YOUR LIBRARY</p>
              <h1>Documents <span>{String(documents.length).padStart(2, "0")}</span></h1>
            </div>
            <button
              className="icon-button add-button"
              type="button"
              title="Add PDF"
              aria-label="Add PDF"
              onClick={() => fileInput.current?.click()}
            >
              <Plus size={18} />
            </button>
          </div>

          <input
            accept="application/pdf,.pdf"
            className="visually-hidden"
            ref={fileInput}
            type="file"
            onChange={(event) => uploadFile(event.target.files[0])}
          />
          <button
            className={`upload-zone ${dragging ? "is-dragging" : ""}`}
            type="button"
            onClick={() => fileInput.current?.click()}
            onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            disabled={uploading}
          >
            <span className="upload-icon">
              {uploading ? <LoaderCircle className="spin" size={18} /> : <Paperclip size={18} />}
            </span>
            <span className="upload-copy">
              <strong>{uploading ? "Adding document…" : "Add a PDF"}</strong>
              <small>Up to 20 MB</small>
            </span>
            {!uploading && <Plus className="upload-plus" size={16} />}
          </button>

          <div className="library-list" aria-live="polite">
            {documents.map((document) => (
              <div className="document-row" key={document.id}>
                <span className="document-icon"><FileText size={16} /></span>
                <span className="document-name" title={document.name}>{document.name}</span>
                <Check className="document-ready" size={15} aria-label="Indexed" />
                <button
                  className="delete-document"
                  type="button"
                  title={`Delete ${document.name}`}
                  aria-label={`Delete ${document.name}`}
                  disabled={deletingDocument === document.id}
                  onClick={() => deleteDocument(document)}
                >
                  {deletingDocument === document.id
                    ? <LoaderCircle className="spin" size={14} />
                    : <Trash2 size={14} />}
                </button>
              </div>
            ))}
            {documents.length === 0 && (
              <div className="empty-library"><FileText size={19} /><span>No documents yet</span></div>
            )}
          </div>

          <div className="sidebar-footer">
            <span className="footer-rule" />
            <span>DOCUMIND <span className="footer-version">/ LOCAL INDEX</span></span>
          </div>
        </aside>

        <main className="chat-panel">
          <div className="chat-heading">
            <div>
              <p className="eyebrow">DOCUMENT Q&amp;A</p>
              <h2>Ask your library<span className="heading-period">.</span></h2>
            </div>
            <div className="grounded-badge"><span className="grounded-mark" /> GROUNDED MODE</div>
          </div>

          <section className={`conversation ${messages.length ? "has-messages" : ""}`} aria-live="polite">
            {messages.length === 0 ? (
              <div className="welcome-state">
                <div className="welcome-glyph"><span /><span /><span /><span /></div>
                <p className="eyebrow">A CLEARER WAY THROUGH YOUR FILES</p>
                <p className="welcome-line">What would you like<br />to know<span>?</span></p>
                <span className="welcome-note">Answers linked to the pages they come from.</span>
              </div>
            ) : (
              <div className="message-list">
                {messages.map((message, messageIndex) => (
                  <article className={`message message-${message.role}`} key={`${message.role}-${messageIndex}`}>
                    <div className="message-label">
                      {message.role === "user" ? <span className="user-mark">YOU</span> : <span className="assistant-mark"><Sparkles size={13} /></span>}
                      <span>{message.role === "user" ? "QUESTION" : "DOCUMIND"}</span>
                    </div>
                    <div className="message-content">
                      {message.role === "user" ? (
                        <p>{message.content}</p>
                      ) : (
                        <>
                          <p>{renderAnswer(message.answer, message.sources || [], (sourceIndex) => showSource(messageIndex, sourceIndex))}</p>
                          {message.sources?.length > 0 && (
                            <div className="source-list">
                              {message.sources.map((source, sourceIndex) => {
                                const sourceKey = `${messageIndex}-${sourceIndex}`;
                                const expanded = expandedSource === sourceKey;
                                return (
                                  <div className={`source-item ${expanded ? "is-expanded" : ""}`} id={`source-${sourceKey}`} key={`${source.document}-${source.page}-${sourceIndex}`}>
                                    <button
                                      className="source-toggle"
                                      type="button"
                                      onClick={() => showSource(messageIndex, sourceIndex)}
                                      aria-expanded={expanded}
                                    >
                                      <span className="source-number">S{sourceIndex + 1}</span>
                                      <span className="source-title">{source.document}</span>
                                      <span className="source-page">p. {source.page}</span>
                                    </button>
                                    {expanded && <p className="source-snippet">{source.snippet}</p>}
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </article>
                ))}
                {busy && (
                  <div className="thinking-state"><span className="thinking-dot" /><span className="thinking-dot" /><span className="thinking-dot" /> <span>Searching documents</span></div>
                )}
                <div ref={chatEnd} />
              </div>
            )}
          </section>

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button type="button" aria-label="Dismiss error" onClick={() => setError("")}><X size={15} /></button>
            </div>
          )}

          <div className="composer-wrap">
            <form className="composer" onSubmit={submitQuestion}>
              <textarea
                aria-label="Ask a question"
                placeholder="Ask a question about your documents…"
                rows="1"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    event.currentTarget.form.requestSubmit();
                  }
                }}
              />
              <div className="composer-actions">
                <span className="composer-hint">Answers cite your uploaded pages</span>
                <button className="send-button" type="submit" disabled={!question.trim() || busy} aria-label="Send question" title="Send question">
                  {busy ? <LoaderCircle className="spin" size={17} /> : <ArrowUp size={18} />}
                </button>
              </div>
            </form>
            <p className="disclaimer">DOCUMENTS CAN CONTAIN ERRORS. VERIFY IMPORTANT DETAILS AT THE SOURCE.</p>
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;