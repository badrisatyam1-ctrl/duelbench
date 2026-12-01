"""report.html: one self-contained page (no network, no dependency) with verdicts,
charts and an item-by-item explorer of every answer."""

from __future__ import annotations

import html
import json
from pathlib import Path

from . import fmt
from .markdown import METHOD
from .results import read_jsonl

PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2", "#ca8a04", "#4b5563"]

CSS = """
:root{--bg:#fff;--fg:#1f2937;--muted:#6b7280;--line:#e5e7eb;--card:#f9fafb;--ok:#15803d;--ko:#b91c1c;--acc:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--fg:#e5e7eb;--muted:#9ca3af;--line:#2a2f3a;--card:#161a22;
--ok:#4ade80;--ko:#f87171;--acc:#60a5fa}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 20px 80px}h1{font-size:26px;margin:0 0 4px}
h2{font-size:20px;margin:40px 0 8px;padding-top:8px;border-top:1px solid var(--line)}h3{font-size:16px;margin:24px 0 8px}
.muted{color:var(--muted)}.small{font-size:13px}code,pre{font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
pre{white-space:pre-wrap;word-break:break-word;background:var(--card);border:1px solid var(--line);border-radius:6px;
padding:8px 10px;margin:4px 0;max-height:320px;overflow:auto}
table{border-collapse:collapse;width:100%;margin:8px 0 16px;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.03em}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.verdicts li{margin:6px 0}.warn{background:#fef3c7;color:#78350f;border-radius:6px;padding:8px 12px;margin:6px 0}
@media (prefers-color-scheme:dark){.warn{background:#3b2f0b;color:#fde68a}}
.ok{color:var(--ok);font-weight:600}.ko{color:var(--ko);font-weight:600}
.chip{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:baseline}
.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}
select,input{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
button{font:inherit;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
details>summary{cursor:pointer;color:var(--acc)}svg text{fill:var(--fg);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
.ans{border-left:3px solid var(--line);padding-left:8px;margin:6px 0}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
for (const box of document.querySelectorAll('.explorer')) {
  const task = box.dataset.task, models = D.models;
  const items = D.samples.filter(s => s.task === task);
  const rec = {}; for (const r of D.records) if (r.task === task && r.epoch === 0) (rec[r.sample_id] ??= {})[r.model] = r;
  const sel = box.querySelector('select'), q = box.querySelector('input'), out = box.querySelector('.rows'),
        more = box.querySelector('button'), count = box.querySelector('.count');
  let shown = 0, list = [];
  function sc(r){return r && r.score != null ? r.score : null}
  function keep(s){
    const rs = models.map(m => sc((rec[s.sample_id]||{})[m]));
    const f = sel.value;
    if (f === 'diff' && !(rs.some(x => x !== rs[0]))) return false;
    if (f === 'allwrong' && !rs.every(x => x === 0)) return false;
    if (f === 'allright' && !rs.every(x => x === 1)) return false;
    if (f.startsWith('only:')) { const i = +f.slice(5); if (!(rs[i] > 0 && rs.every((x,j) => j===i || !(x > 0)))) return false; }
    if (f === 'errors' && !models.some(m => (rec[s.sample_id]||{})[m]?.error)) return false;
    const t = q.value.trim().toLowerCase();
    if (t && !(s.sample_id + ' ' + s.prompt + ' ' + JSON.stringify(rec[s.sample_id]||{})).toLowerCase().includes(t)) return false;
    return true;
  }
  function row(s){
    const rs = rec[s.sample_id] || {};
    let h = `<details><summary><b>${esc(s.sample_id)}</b> `;
    h += models.map((m,i) => { const v = sc(rs[m]); const cls = v == null ? 'muted' : v >= 1 ? 'ok' : v > 0 ? '' : 'ko';
      return `<span class="${cls}" title="${esc(m)}"><span class="chip" style="background:${D.colors[i]}"></span>${v == null ? (rs[m]?.error ? 'error' : '–') : v >= 1 ? '✓' : v > 0 ? (+v).toFixed(2) : '✗'}</span>`}).join(' ');
    h += `</summary><div class="small muted">target: <code>${esc(JSON.stringify(s.target)).slice(0,400)}</code></div><pre>${esc(s.prompt)}</pre><div class="grid">`;
    models.forEach((m,i) => { const r = rs[m]; if (!r) return;
      h += `<div class="ans" style="border-color:${D.colors[i]}"><b>${esc(m)}</b> <span class="small muted">answer: ${esc(String(r.answer ?? '').slice(0,160))}${r.latency_s ? ' · ' + r.latency_s.toFixed(2) + ' s' : ''}</span>`;
      if (r.error) h += `<div class="ko small">${esc(r.error)}</div>`;
      h += `<pre>${esc(String(r.output ?? '').slice(0,3000))}</pre>`;
      if (r.explanation) h += `<details><summary class="small">scorer details</summary><pre>${esc(r.explanation)}</pre></details>`;
      h += `</div>`; });
    return h + '</div></details>';
  }
  function draw(reset){ if (reset){ list = items.filter(keep); shown = 0; out.innerHTML = ''; }
    const chunk = list.slice(shown, shown + 50); out.insertAdjacentHTML('beforeend', chunk.map(row).join('')); shown += chunk.length;
    count.textContent = `${list.length} item(s)`; more.style.display = shown < list.length ? '' : 'none'; }
  sel.onchange = () => draw(true); q.oninput = () => draw(true); more.onclick = () => draw(false); draw(true);
}
"""


def _e(x) -> str:
    return html.escape(str(x))


def forest(task: dict, comps: list[dict]) -> str:
    """Differences with their 95% intervals, around zero."""
    rows = [c for c in comps if not fmt.is_nan(c.get("lo"))]
    if not rows:
        return ""
    k = 100 if fmt.pct_scale(task) else 1
    span = max(max(abs(k * c["lo"]), abs(k * c["hi"])) for c in rows) or 1.0
    span *= 1.15
    w, left, h_row = 660, 220, 30
    h = 30 + h_row * len(rows)

    def x(v: float) -> float:
        return left + (v + span) / (2 * span) * (w - left - 20)

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="differences with 95% intervals">',
             f'<line x1="{x(0)}" y1="8" x2="{x(0)}" y2="{h - 18}" stroke="currentColor" stroke-opacity=".35"/>',
             f'<text x="{x(0)}" y="{h - 4}" text-anchor="middle">0</text>',
             f'<text x="{x(-span * 0.8)}" y="{h - 4}" text-anchor="middle">{-span * 0.8:+.1f}</text>',
             f'<text x="{x(span * 0.8)}" y="{h - 4}" text-anchor="middle">{span * 0.8:+.1f}</text>']
    for i, c in enumerate(rows):
        y = 18 + i * h_row
        col = "var(--ok)" if c["verdict"]["winner"] else "var(--muted)"
        parts += [f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{_e(c["a"])} − {_e(c["b"])}</text>',
                  f'<line x1="{x(k * c["lo"])}" y1="{y}" x2="{x(k * c["hi"])}" y2="{y}" stroke="{col}" '
                  f'stroke-width="3" stroke-linecap="round"/>',
                  f'<circle cx="{x(k * c["diff"])}" cy="{y}" r="5" fill="{col}"><title>{_e(fmt.diff(task, c))}'
                  f'</title></circle>']
    parts.append("</svg>")
    unit = "percentage points" if fmt.pct_scale(task) else task.get("metric", "")
    return (f'<div class="small muted">Difference (first − second), {unit}; bars are 95% intervals; '
            f'green = significant after Holm correction.</div>' + "".join(parts))


def bars(task: dict, labels: list[str]) -> str:
    ms = [(lab, task["models"][lab]) for lab in labels if lab in task["models"]]
    ms = [(lab, m) for lab, m in ms if not fmt.is_nan((m.get("score") or {}).get("mean"))]
    if not ms:
        return ""
    pct = fmt.pct_scale(task)
    top = 1.0 if pct else max(max((m["score"].get("hi") or m["score"]["mean"]) for _, m in ms), 1e-9) * 1.1
    w, left, h_row = 660, 220, 28
    h = 12 + h_row * len(ms)
    sx = (w - left - 60) / top
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="scores with 95% intervals">']
    for i, (lab, m) in enumerate(ms):
        s = m["score"]
        y = 8 + i * h_row
        color = PALETTE[labels.index(lab) % len(PALETTE)]
        parts.append(f'<text x="{left - 10}" y="{y + 13}" text-anchor="end">{_e(lab)}</text>')
        parts.append(f'<rect x="{left}" y="{y + 3}" width="{max(s["mean"], 0) * sx:.1f}" height="14" rx="2" '
                     f'fill="{color}" fill-opacity=".85"/>')
        if not fmt.is_nan(s.get("lo")):
            parts.append(f'<line x1="{left + max(s["lo"], 0) * sx:.1f}" y1="{y + 10}" x2="{left + s["hi"] * sx:.1f}" '
                         f'y2="{y + 10}" stroke="currentColor" stroke-width="1.5"/>')
        parts.append(f'<text x="{left + max(s["hi"] if not fmt.is_nan(s.get("hi")) else s["mean"], 0) * sx + 6:.1f}" '
                     f'y="{y + 14}">{_e(fmt.score(task, s).split(" [")[0])}</text>')
    if task.get("chance") is not None and pct:
        cx = left + task["chance"] * sx
        parts.append(f'<line x1="{cx:.1f}" y1="4" x2="{cx:.1f}" y2="{h - 4}" stroke="currentColor" '
                     f'stroke-dasharray="3 3" stroke-opacity=".5"><title>chance level</title></line>')
    parts.append("</svg>")
    return "".join(parts)


def render(results: dict, run_dir: Path) -> str:
    run_dir = Path(run_dir)
    run = results["run"]
    labels = [m["label"] for m in run.get("models") or []]
    records = read_jsonl(run_dir / "records.jsonl")
    samples = read_jsonl(run_dir / "samples.jsonl")
    hidden = {t["name"] for t in results["tasks"] if t.get("redact")}
    slim = [{k: r.get(k) for k in ("task", "model", "sample_id", "epoch", "score", "answer", "output", "error",
                                    "explanation", "latency_s")} for r in records if r["task"] not in hidden]
    for r in slim:
        if isinstance(r.get("output"), str):
            r["output"] = r["output"][:3000]
    data = {"models": labels, "colors": [PALETTE[i % len(PALETTE)] for i in range(len(labels))],
            "records": slim, "samples": [{k: s.get(k) for k in ("task", "sample_id", "prompt", "target")}
                                         for s in samples]}
    title = " vs ".join(labels) if 1 < len(labels) <= 3 else ", ".join(labels)
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
         f"content='width=device-width,initial-scale=1'><title>Duel: {_e(title)}</title><style>{CSS}</style>"
         f"</head><body><main>",
         f"<h1>Duel: {_e(title)}</h1>",
         f"<div class='muted'>{_e(run.get('created'))} · duelbench {_e(run.get('duelbench'))} · status "
         f"<b>{_e(run.get('status'))}</b> · {_e(fmt.seconds(run.get('duration_s')))}</div>"]
    h.append("<div style='margin-top:8px'>" + " ".join(
        f"<span class='small'><span class='chip' style='background:{PALETTE[i % len(PALETTE)]}'></span>{_e(lab)}"
        f"</span>" for i, lab in enumerate(labels)) + "</div>")
    for w in run.get("warnings") or []:
        h.append(f"<div class='warn small'>⚠ {_e(w)}</div>")
    h.append("<h2>Verdicts</h2><ul class='verdicts'>")
    for t in results["tasks"]:
        for c in t.get("comparisons", []):
            h.append("<li>" + _md_inline(fmt.sentence(t, c)) + "</li>")
        for c in t.get("pairwise", []):
            w = c["verdict"]["winner"]
            h.append(f"<li>Judge on <b>{_e(t['name'])}</b>: {_e(c['a'])} {c['wins_a']} – {c['ties']} ties – "
                     f"{c['wins_b']} {_e(c['b'])} → <b>{_e(w + ' wins' if w else 'no clear preference')}</b> "
                     f"(p {fmt.pval(c['p_holm'])}; position-swap agreement {100 * c['consistency']:.0f}%)</li>")
        for c in (t.get("versus") or {}).get("pairs", []):
            w = c["verdict"]["winner"]
            h.append(f"<li><b>{_e(t['name'])}</b>: {_e(c['a'])} {c['wins_a']} wins, {c['draws']} draws, "
                     f"{c['wins_b']} losses against {_e(c['b'])} → <b>{_e(w + ' wins' if w else 'no clear winner')}"
                     f"</b> (score {100 * c['score_a']:.0f}% [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}], "
                     f"p {fmt.pval(c['p_holm'])})</li>")
    h.append("</ul>")
    for t in results["tasks"]:
        h.append(f"<h2 id='{_e(t['name'])}'>{_e(t['name'])}</h2>")
        if t.get("description"):
            h.append(f"<p>{_e(t['description'])}</p>")
        meta = [f"{t.get('n_selected')} of {t.get('n_total')} items" if t.get("n_total") else None,
                f"metric: {t['metric']}", f"source: {t['source']}" if t.get("source") else None,
                f"license: {t['license']}" if t.get("license") else None]
        h.append("<div class='small muted'>" + " · ".join(_e(m) for m in meta if m) + "</div>")
        for n in t.get("notes") or []:
            h.append(f"<div class='small muted'>{_e(n)}</div>")
        if t.get("kind") == "versus":
            v = t.get("versus") or {}
            h.append("<table><tr><th>A</th><th>B</th><th>games</th><th>W/D/L (A)</th><th>A score [95% CI]</th>"
                     "<th>Elo diff</th><th>invalid moves A/B</th></tr>")
            for c in v.get("pairs", []):
                h.append(f"<tr><td>{_e(c['a'])}</td><td>{_e(c['b'])}</td><td class='num'>{c['games']}</td>"
                         f"<td class='num'>{c['wins_a']}/{c['draws']}/{c['wins_b']}</td><td class='num'>"
                         f"{100 * c['score_a']:.1f}% [{100 * c['lo']:.1f}, {100 * c['hi']:.1f}]</td>"
                         f"<td class='num'>{c['elo_diff']:+.0f}</td><td class='num'>{c['invalid_a']}/"
                         f"{c['invalid_b']}</td></tr>")
            h.append("</table>")
            continue
        h.append(bars(t, labels))
        h.append("<table><tr><th>contestant</th><th>score [95% CI]</th><th>n</th><th>errors</th><th>invalid</th>"
                 "<th>truncated</th><th>median latency</th><th>out tokens</th><th>tok/s</th></tr>")
        for lab, m in t["models"].items():
            eff, sec = m.get("efficiency") or {}, m.get("secondary") or {}
            inv = sec.get("invalid")
            h.append(f"<tr><td>{_e(lab)}</td><td class='num'>{_e(fmt.score(t, m.get('score')))}</td>"
                     f"<td class='num'>{m['n']}</td><td class='num'>{m['errors']}</td>"
                     f"<td class='num'>{'–' if inv is None else f'{100 * inv:.0f}%'}</td>"
                     f"<td class='num'>{100 * m.get('truncated', 0):.0f}%</td>"
                     f"<td class='num'>{_e(fmt.seconds(eff.get('latency_median_s')))}</td>"
                     f"<td class='num'>{_e(fmt.num(eff.get('output_tokens_mean')))}</td>"
                     f"<td class='num'>{_e(fmt.num(eff.get('decode_tok_s_median'), 1))}</td></tr>")
        h.append("</table>")
        if t.get("comparisons"):
            h.append(forest(t, t["comparisons"]))
        if t.get("redact"):
            h.append("<p class='small muted'>Items and answers are not shown: this dataset asks that its "
                     "questions are not published.</p>")
        elif not t.get("corpus_metric"):
            opts = "".join(f"<option value='only:{i}'>only {_e(lab)} right</option>" for i, lab in enumerate(labels))
            h.append(f"<h3>Item by item</h3><div class='explorer' data-task='{_e(t['name'])}'><div class='controls'>"
                     f"<select><option value='all'>all items</option><option value='diff'>contestants disagree"
                     f"</option>{opts}<option value='allwrong'>everyone wrong</option><option value='allright'>"
                     f"everyone right</option><option value='errors'>errors</option></select>"
                     f"<input placeholder='search' size='24'><span class='count small muted'></span></div>"
                     f"<div class='rows'></div><button>show more</button></div>")
    h.append("<h2>Setup</h2><ul>")
    for m in run.get("models") or []:
        extra = ", ".join(f"{k}={v}" for k, v in m.items() if k not in ("label", "capabilities")
                          and v not in (None, {}, []))
        h.append(f"<li><b>{_e(m['label'])}</b>: <span class='small'>{_e(extra)}</span></li>")
    if run.get("judge"):
        h.append(f"<li>judge: {_e(run['judge'].get('label'))}</li>")
    mach = run.get("machine") or {}
    h.append(f"<li>machine: {_e(mach.get('cpu'))}, {_e(mach.get('memory_gb'))} GB, {_e(mach.get('os'))}, "
             f"accelerators: {_e(', '.join(mach.get('gpus') or []) or 'none')}</li>")
    if run.get("command"):
        h.append(f"<li>command: <code>{_e(run['command'])}</code></li>")
    h.append("</ul><h2>Method</h2>" + "".join(f"<p class='small'>{_md_inline(p)}</p>"
                                               for p in METHOD.split("\n\n") if p.strip()))
    payload = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    h.append(f"<script type='application/json' id='data'>{payload}</script><script>{JS}</script></main></body></html>")
    return "".join(h)


def _md_inline(text: str) -> str:
    import re

    s = html.escape(text)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    s = s.replace("\n* ", "<br>• ").replace("\n", " ")
    if s.startswith("* "):
        s = "• " + s[2:]
    return s


def write(results: dict, run_dir: Path) -> Path:
    path = Path(run_dir) / "report.html"
    path.write_text(render(results, run_dir), encoding="utf-8")
    return path
