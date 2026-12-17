import React, { useEffect, useState } from 'react'

const API = import.meta.env.VITE_API || ''
const pretty = (s) => (s || '').replaceAll('_', ' ')
const SEV = { high: 'High', medium: 'Medium', low: 'Low', info: 'Info' }

export default function App() {
  const [health, setHealth] = useState(null)
  const [apps, setApps] = useState([])
  const [report, setReport] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const loadApps = () => fetch(`${API}/api/applications`).then((r) => r.json()).then(setApps).catch(() => {})
  useEffect(() => {
    fetch(`${API}/api/health`).then((r) => r.json()).then(setHealth).catch(() => setError('Backend not reachable on /api'))
    loadApps()
  }, [])

  const open = (id) => fetch(`${API}/api/applications/${id}`).then((r) => r.json()).then(setReport)

  async function upload(e) {
    e.preventDefault()
    const fd = new FormData(e.target)
    if (!fd.getAll('files').some((f) => f.size)) return setError('Choose at least one file.')
    setBusy(true); setError('')
    try {
      const r = await fetch(`${API}/api/applications`, { method: 'POST', body: fd })
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText)
      setReport(await r.json()); loadApps(); e.target.reset()
    } catch (err) { setError(String(err.message || err)) } finally { setBusy(false) }
  }

  return (
    <div className="app">
      <header>
        <div>
          <h1>Application Verification</h1>
          <p className="muted">Multilingual evidence checking · decision support for human reviewers</p>
        </div>
        {health && (
          <div className="chips">
            <span className="chip">OCR: {health.ocr_engine}</span>
            <span className="chip">Extractors: {health.extractors.join(' + ')}</span>
            <span className="chip">AI model (LLM): {health.vision.provider ? `${health.vision.provider} · ${health.vision.model} (${health.vision.mode})` : 'off - offline extractors only'}</span>
            <span className="chip">Languages: {Object.values(health.languages).join(', ')}</span>
          </div>
        )}
      </header>

      <div className="layout">
        <aside>
          <form className="card" onSubmit={upload}>
            <h2>New application</h2>
            <label>Application ID<input name="application_id" placeholder="optional" /></label>
            <label>Application date<input name="application_date" type="date" /></label>
            <label>Documents (PDF or images)<input name="files" type="file" multiple accept=".pdf,.docx,.tif,.tiff,.heic,.heif,image/*" /></label>
            <button disabled={busy}>{busy ? 'Verifying…' : 'Upload and verify'}</button>
            {error && <p className="error">{error}</p>}
          </form>
          <div className="card">
            <h2>Applications</h2>
            {apps.length === 0 && <p className="muted">None yet.</p>}
            {apps.map((a) => (
              <button key={a.application_id} className={`row ${report?.application_id === a.application_id ? 'active' : ''}`}
                onClick={() => open(a.application_id)}>
                <span>{a.application_id}</span><Status s={a.status} />
              </button>
            ))}
          </div>
        </aside>
        <main>{report ? <Report report={report} onChange={() => open(report.application_id)} onReport={setReport} /> :
          <div className="card empty">Upload an application's documents, or pick one from the list.</div>}</main>
      </div>
    </div>
  )
}

function Status({ s }) {
  const label = { attention_required: 'Attention required', minor_issues: 'Minor issues', no_issues_found: 'No issues found' }[s] || s
  return <span className={`status ${s}`}>{label}</span>
}

function Report({ report, onChange, onReport }) {
  const [docIdx, setDocIdx] = useState(0)
  const [focus, setFocus] = useState(null) // evidence item to highlight
  const doc = report.documents[docIdx]

  const showEvidence = (ev) => {
    const i = report.documents.findIndex((d) => d.doc_id === ev.doc_id)
    if (i >= 0) { setDocIdx(i); setFocus(ev) }
  }
  const correct = async (f) => {
    const value = window.prompt(`Correct value for "${pretty(f.field)}"`, f.value || '')
    if (value === null || value.trim() === '') return
    const r = await fetch(`${API}/api/applications/${report.application_id}/fields`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ doc_id: f.doc_id, field: f.field, value: value.trim() }),
    })
    if (r.ok) { const j = await r.json(); onReport(j.report) }
  }
  const decide = (id, decision) =>
    fetch(`${API}/api/applications/${report.application_id}/decisions`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ finding_id: id, decision }),
    }).then(onChange)

  return (
    <>
      <div className="card head">
        <div>
          <h2>{report.application_id}</h2>
          <p className="muted">{report.scheme} · application date {report.application_date}</p>
        </div>
        <div className="stats">
          <Status s={report.status} />
          <span>{report.summary.documents} documents</span>
          <span>{report.summary.findings} findings</span>
          <span>{report.summary.needs_human_review} need review</span>
          <a href={`${API}/api/applications/${report.application_id}/report.md`} target="_blank">Report (.md)</a>
        </div>
      </div>
      <p className="advisory">Advisory only: the system highlights issues; the reviewer makes the final decision.</p>
      {report.read_errors?.length > 0 && (
        <div className="card readerr">
          <h2>Files that could not be read</h2>
          {report.read_errors.map((e, i) => <p key={i}><b>{e.file}</b>: {e.error}</p>)}
        </div>
      )}
      {report.investigation_notes?.length > 0 && (
        <div className="card">
          <h2>Investigator notes</h2>
          {report.investigation_notes.map((n, i) => <p key={i} className="note">{n}</p>)}
        </div>
      )}

      <div className="card">
        <h2>Findings</h2>
        {report.findings.length === 0 && <p className="muted">No discrepancies found.</p>}
        {report.findings.map((f) => (
          <div key={f.id} className={`finding ${f.severity}`}>
            <div className="fhead">
              <span className={`sev ${f.severity}`}>{SEV[f.severity]}</span>
              <b>{pretty(f.type)}</b>
              <Conf v={f.confidence} />
              {f.needs_human_review && <span className="tag">Needs human review</span>}
              {f.reviewer_decision && <span className="tag done">Reviewer: {f.reviewer_decision}</span>}
            </div>
            <p>{f.message}</p>
            {f.investigation?.map((n, i) => <p key={i} className="note">Investigation: {n}</p>)}
            <div className="evs">
              {f.evidence.map((e, i) => (
                <button key={i} className="ev" onClick={() => showEvidence(e)}>
                  {e.filename} · p.{e.page} · “{e.value}”
                </button>
              ))}
            </div>
            <div className="actions">
              <button onClick={() => decide(f.id, 'confirmed')}>Confirm issue</button>
              <button className="ghost" onClick={() => decide(f.id, 'dismissed')}>Dismiss</button>
            </div>
          </div>
        ))}
      </div>

      <div className="card">
        <h2>Documents</h2>
        <div className="tabs">
          {report.documents.map((d, i) => (
            <button key={d.doc_id} className={i === docIdx ? 'active' : ''} onClick={() => { setDocIdx(i); setFocus(null) }}>
              {d.filename} · {pretty(d.doc_type)} · {d.language?.toUpperCase()}
            </button>
          ))}
        </div>
        {doc && (
          <div className="docview">
            <PageView report={report} doc={doc} focus={focus?.doc_id === doc.doc_id ? focus : null} />
            <div>
              <p className="muted">
                Type {Math.round(doc.doc_type_confidence * 100)}% ({pretty(doc.doc_type_method)}) · language {doc.language} ({Math.round(doc.language_confidence * 100)}%) · {doc.source}
                {doc.pages[0]?.preprocessing && ` · deskewed ${doc.pages[0].preprocessing.deskew_degrees}°`}
                {doc.pages[0]?.preprocessing?.photo_flattened && ' · photo flattened'}
                {doc.pages[0]?.preprocessing?.rotated_degrees ? ` · rotated ${doc.pages[0].preprocessing.rotated_degrees}°` : ''}
                {doc.vision?.used && ` · read by AI model${doc.vision.document_title ? `: “${doc.vision.document_title}”` : ''}`}
                {doc.vision?.error && ' · AI model error (offline result shown)'}
              </p>
              {doc.quality_warnings?.length > 0 && <p className="tag">Image quality: {doc.quality_warnings.join(', ')}</p>}
              <table>
                <thead><tr><th>Field</th><th>Value as printed</th><th>Found by</th><th>Confidence</th><th></th></tr></thead>
                <tbody>
                  {doc.fields.map((f) => (
                    <tr key={f.field} onClick={() => setFocus(f)} className={focus?.field === f.field ? 'sel' : ''}>
                      <td>{pretty(f.field)}</td>
                      <td>{f.value}{f.valid === false && <span className="tag"> {f.validation}</span>}
                        {f.alternatives?.length > 0 && <div className="alt">other reading: {f.alternatives.map((a) => `“${a.value}” (${a.method})`).join(', ')}</div>}</td>
                      <td className="muted">{f.method}{f.agreement ? ` · ${f.agreement}` : ''}</td>
                      <td><Conf v={f.confidence} /></td>
                      <td><button className="ghost small" onClick={(e) => { e.stopPropagation(); correct(f) }}>Edit</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {doc.facts?.length > 0 && (
                <>
                  <h3 className="facts-h">All information found on this document</h3>
                  <p className="muted">Dynamic extraction: everything the system discovered, whether or not it is checked by the rules.</p>
                  <table>
                    <thead><tr><th>Information</th><th>Value</th><th>Evidence</th><th>Confidence</th></tr></thead>
                    <tbody>
                      {doc.facts.map((x, i) => (
                        <tr key={i} onClick={() => x.bbox && setFocus({ ...x, field: `fact-${i}` })}>
                          <td>{pretty(x.key)}</td>
                          <td>{x.value}{!x.grounded && <span className="tag"> not found in the text - check</span>}</td>
                          <td className="muted">{x.page ? `p.${x.page} · ` : ''}{(x.snippet || '').slice(0, 60)}</td>
                          <td><Conf v={x.confidence} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </>
  )
}

function Conf({ v }) {
  const pct = Math.round((v ?? 0) * 100)
  return <span className="conf" title="confidence"><span className="track"><span className={`fill ${pct < 75 ? 'lowc' : ''}`} style={{ width: `${pct}%` }} /></span><em>{pct}%</em></span>
}

function PageView({ report, doc, focus }) {
  const page = doc.pages.find((p) => p.page === (focus?.page || 1)) || doc.pages[0]
  if (!page) return null
  const boxes = doc.fields.filter((f) => f.page === page.page && f.bbox)
    .concat(focus && focus.field?.startsWith('fact-') && focus.page === page.page ? [focus] : [])
  const pct = (b) => ({
    left: `${(b[0] / page.width) * 100}%`, top: `${(b[1] / page.height) * 100}%`,
    width: `${((b[2] - b[0]) / page.width) * 100}%`, height: `${((b[3] - b[1]) / page.height) * 100}%`,
  })
  return (
    <div className="page">
      <img src={`${API}/api/applications/${report.application_id}/documents/${doc.doc_id}/pages/${page.page}`} alt={`${doc.filename} page ${page.page}`} />
      {boxes.map((f) => (
        <div key={f.field} className={`box ${focus?.field === f.field ? 'focus' : ''}`} style={pct(f.bbox)} title={`${f.field}: ${f.value}`} />
      ))}
    </div>
  )
}
