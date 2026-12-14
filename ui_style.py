"""Look and feel for the app: dark theme, animations and small HTML visuals.

Everything here is plain CSS and SVG, so it needs no extra packages and works offline.
Animations replay on every slide change because each slide sits in a container with its own key.
"""

import html

CSS = """
<style>
@property --num { syntax: '<integer>'; initial-value: 0; inherits: false; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(22px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { width: 0; } }
@keyframes shimmer { to { background-position: 300% 0; } }
@keyframes floaty { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-9px); } }
@keyframes pulse { 0%,100% { opacity: .55; r: 5; } 50% { opacity: 1; r: 8; } }
@keyframes dash { to { stroke-dashoffset: -28; } }
@keyframes glow { 0%,100% { box-shadow: 0 0 0 rgba(45,212,191,0); } 50% { box-shadow: 0 0 22px rgba(45,212,191,.45); } }
@keyframes count { from { --num: 0; } to { --num: var(--to); } }
@keyframes blink { 50% { opacity: 0; } }

.stApp {
  background:
    radial-gradient(1100px 560px at 8% -8%, rgba(45,212,191,.17), transparent 60%),
    radial-gradient(900px 520px at 100% 0%, rgba(129,140,248,.20), transparent 55%),
    radial-gradient(800px 500px at 50% 120%, rgba(240,171,252,.10), transparent 60%), #0a1020;
}
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f1830 0%, #0b1224 100%);
  border-right: 1px solid rgba(255,255,255,.07); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; }

/* slide entrance: each slide lives in a keyed container, so this replays on every change */
[class*="st-key-slide-"] [data-testid="stElementContainer"] { animation: fadeUp .7s cubic-bezier(.2,.7,.2,1) both; }
[class*="st-key-slide-"] [data-testid="stElementContainer"]:nth-child(2) { animation-delay: .08s; }
[class*="st-key-slide-"] [data-testid="stElementContainer"]:nth-child(3) { animation-delay: .16s; }
[class*="st-key-slide-"] [data-testid="stElementContainer"]:nth-child(4) { animation-delay: .24s; }
[class*="st-key-slide-"] [data-testid="stElementContainer"]:nth-child(5) { animation-delay: .32s; }
[class*="st-key-slide-"] [data-testid="stElementContainer"]:nth-child(6) { animation-delay: .40s; }

h1, h2, h3 { letter-spacing: -.01em; }
.stMarkdown h2 { font-weight: 800; font-size: 2.1rem;
  background: linear-gradient(90deg, #5eead4, #a5b4fc); -webkit-background-clip: text; background-clip: text; color: transparent; }

.hero { text-align: left; padding: 8px 0 0; }
.hero .kicker { color: #5eead4; font-weight: 700; letter-spacing: .18em; font-size: .8rem; text-transform: uppercase; }
.hero .title { font-size: clamp(2.4rem, 5.4vw, 4.2rem); font-weight: 900; line-height: 1.05; margin: 6px 0 10px;
  background: linear-gradient(90deg, #2dd4bf, #818cf8, #f0abfc, #2dd4bf); background-size: 300% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: shimmer 9s linear infinite; }
.hero .sub { font-size: 1.35rem; color: #cbd5f5; margin-bottom: 14px; }
.hero .by { color: #94a3d0; font-size: 1rem; }
.hero .chips { margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; }
.chip { display: inline-block; padding: 5px 13px; border-radius: 999px; font-size: .82rem; font-weight: 600;
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12); color: #dbe4ff; }
.chip.teal { background: rgba(45,212,191,.14); border-color: rgba(45,212,191,.45); color: #5eead4; }

.card { background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.10); border-radius: 18px;
  padding: 18px 20px; backdrop-filter: blur(8px); transition: transform .25s, border-color .25s, box-shadow .25s; height: 100%; }
.card:hover { transform: translateY(-4px); border-color: rgba(45,212,191,.55); box-shadow: 0 10px 30px rgba(0,0,0,.35); }
.card h4 { margin: 0 0 6px; font-size: 1.05rem; color: #e8eefc; }
.card p { margin: 0; color: #b7c3e6; font-size: .95rem; line-height: 1.45; }
.card .tag { font-size: .72rem; letter-spacing: .14em; font-weight: 800; text-transform: uppercase; }
.card.bad { border-left: 4px solid #fb7185; } .card.bad .tag { color: #fb7185; }
.card.good { border-left: 4px solid #2dd4bf; } .card.good .tag { color: #2dd4bf; }
.card.warn { border-left: 4px solid #fbbf24; } .card.warn .tag { color: #fbbf24; }
.cardlist { display: grid; gap: 8px; }
.cardlist .card { padding: 9px 14px; border-radius: 14px; }
.cardlist .card h4 { font-size: .95rem; margin-bottom: 2px; }
.cardlist .card p { font-size: .86rem; line-height: 1.35; }
.arrowcol { display: flex; align-items: center; justify-content: center; font-size: 2rem; color: #5eead4; animation: floaty 2.2s ease-in-out infinite; }

.steps { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
.step { position: relative; background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.10);
  border-radius: 18px; padding: 16px 14px 14px; animation: fadeUp .7s both; transition: transform .25s, border-color .25s; }
.step:hover { transform: translateY(-5px); border-color: #2dd4bf; }
.step .n { width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  font-weight: 800; color: #04221f; background: linear-gradient(135deg, #5eead4, #818cf8); margin-bottom: 8px; animation: glow 3s ease-in-out infinite; }
.step h4 { margin: 0 0 4px; font-size: 1rem; } .step .big { color: #5eead4; font-weight: 800; font-size: 1.3rem; }
.step p { margin: 6px 0 0; color: #b7c3e6; font-size: .85rem; line-height: 1.4; }
@media (max-width: 900px) { .steps { grid-template-columns: 1fr 1fr; } }

.pipe svg { width: 100%; height: auto; display: block; }
.pipe .box { fill: rgba(255,255,255,.06); stroke: rgba(255,255,255,.22); stroke-width: 1.4; }
.pipe .box.hot { fill: rgba(45,212,191,.13); stroke: #2dd4bf; }
.pipe .box.ai { fill: rgba(129,140,248,.16); stroke: #818cf8; }
.pipe text { fill: #e8eefc; font: 600 15px system-ui, sans-serif; }
.pipe text.small { font-size: 12px; fill: #9fb0dd; font-weight: 500; }
.pipe text.lane { font-size: 12px; fill: #5eead4; letter-spacing: .16em; font-weight: 800; }
.pipe .flow { stroke: #5eead4; stroke-width: 2.4; fill: none; stroke-dasharray: 7 7; animation: dash 1s linear infinite; }
.pipe .flow.v { stroke: #818cf8; }
.pipe circle.node { fill: #5eead4; animation: pulse 2s ease-in-out infinite; }

.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; }
.metric { background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.10); border-radius: 18px; padding: 16px 18px; }
.metric .lab { color: #9fb0dd; font-size: .8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
.metric .val { font-size: 2.6rem; font-weight: 900; color: #5eead4; line-height: 1.1; }
.metric .val.pct { animation: count 1.5s ease-out forwards; counter-reset: num var(--num); }
.metric .val.pct::after { content: counter(num) "%"; }
.metric .note { color: #94a3d0; font-size: .82rem; }

.bars { display: grid; gap: 10px; }
.bar { display: grid; grid-template-columns: 210px 1fr 52px; align-items: center; gap: 12px; }
.bar .name { color: #cbd5f5; font-size: .92rem; }
.bar .track { background: rgba(255,255,255,.08); border-radius: 999px; height: 16px; overflow: hidden; }
.bar .fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #2dd4bf, #818cf8); animation: grow 1.4s cubic-bezier(.2,.7,.2,1) both; }
.bar .fill.alt { background: linear-gradient(90deg, #fbbf24, #fb7185); }
.bar .pct { color: #e8eefc; font-weight: 800; text-align: right; }

.badge { display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 800; font-size: .82rem; letter-spacing: .06em; }
.badge.High { background: rgba(45,212,191,.18); color: #5eead4; border: 1px solid #2dd4bf; }
.badge.Medium { background: rgba(251,191,36,.15); color: #fcd34d; border: 1px solid #fbbf24; }
.badge.Low { background: rgba(251,113,133,.15); color: #fda4af; border: 1px solid #fb7185; }
.src { display: grid; grid-template-columns: 1fr 120px 44px; gap: 10px; align-items: center; margin: 4px 0; font-size: .9rem; }
.src .track { background: rgba(255,255,255,.08); border-radius: 999px; height: 9px; overflow: hidden; }
.src .fill { height: 100%; background: linear-gradient(90deg, #2dd4bf, #818cf8); animation: grow 1s both; }
.cursor { display: inline-block; width: 8px; height: 1em; background: #5eead4; margin-left: 2px; animation: blink 1s steps(1) infinite; vertical-align: -2px; }

.stButton > button { border-radius: 12px; border: 1px solid rgba(255,255,255,.16); background: rgba(255,255,255,.06);
  transition: transform .18s, border-color .18s, box-shadow .18s, background .18s; }
.stButton > button:hover:not(:disabled) { transform: translateY(-2px); border-color: #2dd4bf; background: rgba(45,212,191,.12);
  box-shadow: 0 8px 22px rgba(45,212,191,.22); }
[data-testid="stChatMessage"] { background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.09);
  border-radius: 18px; animation: fadeUp .5s both; }
[data-testid="stProgress"] > div > div > div > div { background: linear-gradient(90deg, #2dd4bf, #818cf8); }
[data-testid="stExpander"] { border-radius: 14px; border-color: rgba(255,255,255,.10); background: rgba(255,255,255,.03); }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def e(text) -> str:
    return html.escape(str(text))


def hero(title: str, subtitle: str, by: str, chips: list[str]) -> str:
    chip_html = "".join(f'<span class="chip {"teal" if i == 0 else ""}">{e(c)}</span>' for i, c in enumerate(chips))
    return (f'<div class="hero"><div class="kicker">Phase 2 · RAG agent</div><div class="title">{e(title)}</div>'
            f'<div class="sub">{e(subtitle)}</div><div class="by">{e(by)}</div><div class="chips">{chip_html}</div></div>')


def compare_cards(pairs: list[tuple[str, str]]) -> str:
    rows = []
    for i, (old, new) in enumerate(pairs):
        d = f"animation-delay:{i * 0.18:.2f}s"
        rows.append(
            f'<div style="display:grid;grid-template-columns:1fr 56px 1fr;gap:6px;margin-bottom:12px;animation:fadeUp .7s both;{d}">'
            f'<div class="card bad"><div class="tag">Phase 1 limit</div><p>{e(old)}</p></div>'
            f'<div class="arrowcol">➜</div>'
            f'<div class="card good"><div class="tag">Phase 2 answer</div><p>{e(new)}</p></div></div>')
    return "".join(rows)


def steps(items: list[tuple[str, str, str]]) -> str:
    cards = []
    for i, (title, big, text) in enumerate(items, 1):
        cards.append(f'<div class="step" style="animation-delay:{i * 0.12:.2f}s"><div class="n">{i}</div>'
                     f'<h4>{e(title)}</h4><div class="big">{e(big)}</div><p>{e(text)}</p></div>')
    return f'<div class="steps">{"".join(cards)}</div>'


def pipeline() -> str:
    def box(x, y, w, h, label, sub, cls=""):
        return (f'<rect class="box {cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="14"/>'
                f'<text x="{x + w / 2}" y="{y + h / 2 - 2}" text-anchor="middle">{label}</text>'
                f'<text class="small" x="{x + w / 2}" y="{y + h / 2 + 16}" text-anchor="middle">{sub}</text>')
    top = [("Documents", "8 files", ""), ("Chunker", "110 words", ""), ("Embedder", "MiniLM", "ai"), ("FAISS index", "vectors", "hot")]
    bot = [("Question", "your words", ""), ("Embedder", "same model", "ai"), ("Search", "top 4", "hot"),
           ("Role filter", "public / internal", ""), ("Claude", "cited answer", "ai")]
    parts = ['<text class="lane" x="20" y="34">ONCE · WHEN DOCUMENTS CHANGE</text>']
    x0, w, gap = 20, 170, 56
    for i, (a, b, c) in enumerate(top):
        x = x0 + i * (w + gap)
        parts.append(box(x, 50, w, 74, a, b, c))
        if i < len(top) - 1:
            parts.append(f'<path class="flow" d="M{x + w} 87 H{x + w + gap}"/>')
    parts.append('<text class="lane" x="20" y="196">EVERY QUESTION</text>')
    w2, gap2 = 150, 38
    for i, (a, b, c) in enumerate(bot):
        x = x0 + i * (w2 + gap2)
        parts.append(box(x, 212, w2, 74, a, b, c))
        if i < len(bot) - 1:
            parts.append(f'<path class="flow" d="M{x + w2} 249 H{x + w2 + gap2}"/>')
    ix = x0 + 3 * (w + gap) + w / 2          # centre of the FAISS box
    sx = x0 + 2 * (w2 + gap2) + w2 / 2       # centre of the Search box
    parts.append(f'<path class="flow v" d="M{ix} 124 V168 H{sx} V212"/>')
    parts.append(f'<circle class="node" cx="{ix}" cy="124" r="5"/><circle class="node" cx="{sx}" cy="212" r="5"/>')
    ax = x0 + 4 * (w2 + gap2) + w2 / 2
    parts.append(f'<path class="flow" d="M{ax} 286 V326"/>')
    parts.append(f'<text x="{ax + 75}" y="352" text-anchor="end" style="fill:#5eead4;font-size:15px">Cited answer + confidence</text>')
    return f'<div class="pipe"><svg viewBox="0 0 960 372" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg></div>'


def metric(label: str, value: float | int | str, note: str = "", pct: bool = False) -> str:
    if pct:
        return (f'<div class="metric"><div class="lab">{e(label)}</div>'
                f'<div class="val pct" style="--to:{round(float(value) * 100)}"></div><div class="note">{e(note)}</div></div>')
    return f'<div class="metric"><div class="lab">{e(label)}</div><div class="val">{e(value)}</div><div class="note">{e(note)}</div></div>'


def metrics(items: list[str]) -> str:
    return f'<div class="metrics">{"".join(items)}</div>'


def bars(rows: list[tuple[str, float, bool]]) -> str:
    out = []
    for i, (name, frac, alt) in enumerate(rows):
        out.append(f'<div class="bar"><div class="name">{e(name)}</div><div class="track">'
                   f'<div class="fill {"alt" if alt else ""}" style="width:{frac * 100:.0f}%;animation-delay:{i * 0.15:.2f}s"></div></div>'
                   f'<div class="pct">{frac:.0%}</div></div>')
    return f'<div class="bars">{"".join(out)}</div>'


def badge(level: str) -> str:
    return f'<span class="badge {e(level)}">{e(level).upper()} CONFIDENCE</span>'


def source_bars(sources) -> str:
    rows = []
    for s in sources:
        frac = max(0.0, min(1.0, float(s.score)))
        rows.append(f'<div class="src"><div><b>[{s.n}]</b> {e(s.title)} <span style="color:#94a3d0">· {e(s.section)}</span></div>'
                    f'<div class="track"><div class="fill" style="width:{frac * 100:.0f}%"></div></div><div>{s.score:.2f}</div></div>')
    return "".join(rows)


def card(title: str, text: str, kind: str = "") -> str:
    return f'<div class="card {kind}"><h4>{e(title)}</h4><p>{e(text)}</p></div>'


def card_list(items: list[tuple[str, str]], kind: str = "") -> str:
    return '<div class="cardlist">' + "".join(card(t, x, kind) for t, x in items) + "</div>"
