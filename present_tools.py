"""Browser-side helpers for the presentation: arrow-key navigation and a built-in recorder.

Streamlit cannot listen for key presses or record video by itself, so this module injects a small
script into the page once (guarded so a rerun does not add it twice). The script lives in the
parent page, which means it survives slide changes and an in-progress recording is not interrupted.

  Arrow keys   Right / Page Down / Space -> Next button, Left / Page Up -> Back button.
               Ignored while you are typing in the chat box or using a dropdown.
  Recorder     A floating panel records this browser tab (the slides and the demo) plus your
               microphone, with your camera in a round bubble so you appear in the video.
               The recording is saved as a .webm file when you press Stop.
"""

import streamlit as st
import streamlit.components.v1 as components

SCRIPT = r"""
<script>
(function () {
  const P = window.parent, D = P.document;
  if (P.__atlasPresent) return;
  P.__atlasPresent = true;

  /* ---------- arrow keys ---------- */
  function clickButton(label) {
    const b = Array.from(D.querySelectorAll('button')).find(
      x => x.innerText.trim().includes(label) && !x.disabled);
    if (b) {
      b.click();
      setTimeout(() => { const m = D.querySelector('[data-testid="stMain"]'); if (m) m.scrollTo({ top: 0, behavior: 'smooth' }); }, 350);
    }
  }
  D.addEventListener('keydown', function (e) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target, tag = (t.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || t.isContentEditable) return;
    if (t.closest && t.closest('[role="listbox"], [role="combobox"]')) return;
    if (e.key === 'ArrowRight' || e.key === 'PageDown' || (e.key === ' ' && tag !== 'button')) {
      e.preventDefault(); clickButton('Next');
    } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
      e.preventDefault(); clickButton('Back');
    }
  });

  /* ---------- recorder panel ---------- */
  const css = D.createElement('style');
  css.textContent = `
    #atlas-rec{position:fixed;top:64px;right:16px;z-index:99999;font:13px system-ui,sans-serif;
      width:176px;background:#fff;border:1px solid #cfd6dd;border-radius:14px;
      box-shadow:0 4px 18px rgba(0,0,0,.18);padding:8px;color:#1f2933;user-select:none}
    #atlas-rec .bar{display:flex;justify-content:space-between;align-items:center;cursor:move;
      font-weight:600;margin-bottom:6px}
    #atlas-rec .x{cursor:pointer;color:#7b8794;padding:0 4px}
    #atlas-rec video{width:160px;height:160px;border-radius:50%;object-fit:cover;background:#111;
      display:none;margin:0 auto 6px;transform:scaleX(-1)}
    #atlas-rec button{width:100%;border:0;border-radius:8px;padding:7px;cursor:pointer;
      font-weight:600;margin-top:4px;background:#e8eef5;color:#1f3a5f}
    #atlas-rec button.go{background:#c62828;color:#fff}
    #atlas-rec .msg{font-size:11.5px;color:#52606d;margin-top:4px;line-height:1.3}
    #atlas-pill{position:fixed;top:68px;right:16px;z-index:99999;background:#1f3a5f;color:#fff;
      border-radius:999px;padding:7px 14px;font:600 13px system-ui,sans-serif;cursor:pointer;
      box-shadow:0 2px 10px rgba(0,0,0,.25);display:none}`;
  D.head.appendChild(css);

  const panel = D.createElement('div');
  panel.id = 'atlas-rec';
  panel.innerHTML = `
    <div class="bar"><span>Recorder</span><span class="x" title="Hide">&times;</span></div>
    <video autoplay muted playsinline></video>
    <button class="cam">Turn camera on</button>
    <button class="rec">Start recording</button>
    <div class="msg">Arrow keys change slides.</div>`;
  const pill = D.createElement('div');
  pill.id = 'atlas-pill'; pill.textContent = '● Recorder';
  panel.style.display = 'none'; pill.style.display = 'block';
  D.body.appendChild(panel); D.body.appendChild(pill);

  const $ = s => panel.querySelector(s);
  const vid = $('video'), camBtn = $('.cam'), recBtn = $('.rec'), msg = $('.msg');
  let camStream = null, recorder = null, chunks = [], tick = null, started = 0, streams = [];

  $('.x').onclick = () => { panel.style.display = 'none'; pill.style.display = 'block'; };
  pill.onclick = () => { pill.style.display = 'none'; panel.style.display = 'block'; };

  /* drag by the title bar */
  (function () {
    const bar = $('.bar'); let sx, sy, ox, oy, on = false;
    bar.addEventListener('mousedown', e => {
      on = true; sx = e.clientX; sy = e.clientY;
      const r = panel.getBoundingClientRect(); ox = r.left; oy = r.top; e.preventDefault();
    });
    D.addEventListener('mousemove', e => {
      if (!on) return;
      panel.style.left = (ox + e.clientX - sx) + 'px'; panel.style.top = (oy + e.clientY - sy) + 'px';
      panel.style.right = 'auto';
    });
    D.addEventListener('mouseup', () => { on = false; });
  })();

  async function cameraOn() {
    camStream = await P.navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 640 }, audio: false });
    vid.srcObject = camStream; vid.style.display = 'block'; camBtn.textContent = 'Turn camera off';
  }
  function cameraOff() {
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    camStream = null; vid.srcObject = null; vid.style.display = 'none'; camBtn.textContent = 'Turn camera on';
  }
  camBtn.onclick = async () => {
    try { camStream ? cameraOff() : await cameraOn(); }
    catch (err) { msg.textContent = 'Camera blocked: ' + err.name + '. Allow it in the address bar.'; }
  };

  function fmt(s) { return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); }

  async function start() {
    try {
      const screen = await P.navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: 30 }, audio: false, preferCurrentTab: true, selfBrowserSurface: 'include' });
      const mic = await P.navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      streams = [screen, mic];
      const mixed = new P.MediaStream([...screen.getVideoTracks(), ...mic.getAudioTracks()]);
      const type = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm']
        .find(t => P.MediaRecorder.isTypeSupported(t));
      recorder = new P.MediaRecorder(mixed, { mimeType: type, videoBitsPerSecond: 4000000 });
      chunks = [];
      recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      recorder.onstop = save;
      screen.getVideoTracks()[0].addEventListener('ended', () => { if (recorder && recorder.state !== 'inactive') recorder.stop(); });
      recorder.start(1000);
      started = Date.now();
      recBtn.textContent = 'Stop and save'; recBtn.classList.add('go');
      tick = setInterval(() => { msg.textContent = 'Recording ' + fmt(Math.round((Date.now() - started) / 1000)); }, 500);
    } catch (err) {
      msg.textContent = 'Could not start: ' + err.name + '. Pick "This tab" and allow the microphone.';
      streams.forEach(s => s.getTracks().forEach(t => t.stop())); streams = [];
    }
  }
  function save() {
    clearInterval(tick);
    streams.forEach(s => s.getTracks().forEach(t => t.stop())); streams = [];
    const blob = new Blob(chunks, { type: 'video/webm' });
    const d = new Date(), pad = n => String(n).padStart(2, '0');
    const name = `atlas-presentation-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}.webm`;
    const a = D.createElement('a'); a.href = P.URL.createObjectURL(blob); a.download = name;
    D.body.appendChild(a); a.click(); a.remove();
    recBtn.textContent = 'Start recording'; recBtn.classList.remove('go');
    msg.textContent = 'Saved ' + name + ' to your Downloads folder.';
    P.__atlasLast = { name, size: blob.size };
    recorder = null;
  }
  recBtn.onclick = () => { if (recorder && recorder.state !== 'inactive') recorder.stop(); else start(); };
})();
</script>
"""


def install() -> None:
    """Add arrow-key navigation and the recorder panel to the page (once per browser session)."""
    if hasattr(st, "iframe"):  # newer Streamlit; components.v1.html is deprecated there
        st.iframe(SCRIPT, height=1)
    else:
        components.html(SCRIPT, height=0)
