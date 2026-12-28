"""
Rap Transcriber — Web UI
=========================
Browser-based demo interface for the rap transcription pipeline.

Upload audio, optionally enter song/artist for Genius lyrics fetch,
and watch the pipeline run with WER at each stage.

Usage:
    python web_ui.py
    # Then open http://localhost:8000
"""

import sys
import time
import json
import tempfile
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

app = FastAPI(title="Rap Transcriber")


# =============================================================================
# Pipeline (reuse existing modules)
# =============================================================================

_whisper_model = None


def get_whisper(model_size="small"):
    global _whisper_model
    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model(model_size)
    return _whisper_model


def run_pipeline(audio_path: str, song: str = "", artist: str = ""):
    """Run full pipeline, return results dict with timing."""
    from lyrics_matcher.lyrics_matcher import LyricsMatcher, tokenize

    def wer(hyp, ref):
        h, r = tokenize(hyp), tokenize(ref)
        if not r:
            return 0.0 if not h else 1.0
        rows, cols = len(r) + 1, len(h) + 1
        d = [[0] * cols for _ in range(rows)]
        for i in range(rows): d[i][0] = i
        for j in range(cols): d[0][j] = j
        for i in range(1, rows):
            for j in range(1, cols):
                cost = 0 if r[i-1] == h[j-1] else 1
                d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+cost)
        return d[len(r)][len(h)] / len(r)

    stages = []
    reference = ""

    # Stage 0: Genius fetch (if song provided)
    if song:
        t0 = time.time()
        try:
            from lyrics_matcher.genius import GeniusClient
            genius = GeniusClient()
            query = f"{artist} - {song}" if artist else song
            reference = genius.fetch_lyrics(song, artist=artist) or ""
        except Exception as e:
            reference = ""
        genius_time = time.time() - t0
        stages.append({
            "name": "Genius Lyrics",
            "text": reference[:200] + "..." if len(reference) > 200 else reference,
            "time": round(genius_time, 1),
            "words": len(reference.split()) if reference else 0,
            "status": "found" if reference else "not found",
        })

    # Stage 1: Whisper
    t0 = time.time()
    model = get_whisper()
    result = model.transcribe(audio_path)
    whisper_text = result["text"].strip()
    whisper_time = time.time() - t0
    whisper_wer = wer(whisper_text, reference) if reference else None

    stages.append({
        "name": "Whisper ASR",
        "text": whisper_text,
        "time": round(whisper_time, 1),
        "wer": round(whisper_wer * 100, 1) if whisper_wer is not None else None,
    })

    # Stage 2: Post-processor
    t0 = time.time()
    try:
        from postprocessor.rap_postprocessor import RapPostProcessor
        pp = RapPostProcessor()
        pp_text = pp.process(whisper_text)
    except Exception:
        pp_text = whisper_text
    pp_time = time.time() - t0
    pp_wer = wer(pp_text, reference) if reference else None

    stages.append({
        "name": "Post-Processor",
        "text": pp_text,
        "time": round(pp_time, 2),
        "wer": round(pp_wer * 100, 1) if pp_wer is not None else None,
    })

    # Stage 3: Lyrics Matcher
    final_text = pp_text
    confidence = None
    matcher_wer = None

    if reference:
        t0 = time.time()
        matcher = LyricsMatcher()
        match_result = matcher.match(pp_text, reference)
        matcher_time = time.time() - t0
        final_text = match_result.text
        confidence = match_result.confidence
        matcher_wer = wer(final_text, reference)

        stages.append({
            "name": "Lyrics Matcher",
            "text": final_text,
            "time": round(matcher_time, 2),
            "wer": round(matcher_wer * 100, 1),
            "confidence": round(confidence * 100, 1),
            "stats": match_result.stats,
        })

    return {
        "stages": stages,
        "final_text": final_text,
        "confidence": round(confidence * 100, 1) if confidence else None,
        "has_reference": bool(reference),
        "summary": {
            "whisper_wer": round(whisper_wer * 100, 1) if whisper_wer is not None else None,
            "postproc_wer": round(pp_wer * 100, 1) if pp_wer is not None else None,
            "final_wer": round(matcher_wer * 100, 1) if matcher_wer is not None else None,
            "improvement": round((whisper_wer - matcher_wer) * 100, 1) if (whisper_wer is not None and matcher_wer is not None) else None,
        }
    }


# =============================================================================
# API Endpoints
# =============================================================================

@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    song: str = Form(""),
    artist: str = Form(""),
):
    """Run the transcription pipeline on uploaded audio."""
    # Save uploaded file to temp
    suffix = Path(audio.filename).suffix or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(audio.file, tmp)
        tmp_path = tmp.name

    try:
        results = run_pipeline(tmp_path, song=song, artist=artist)
        return JSONResponse(results)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


# =============================================================================
# HTML Frontend
# =============================================================================

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rap Transcriber</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #0a0a0a;
    color: #e0e0e0;
    min-height: 100vh;
  }

  .container {
    max-width: 900px;
    margin: 0 auto;
    padding: 40px 24px;
  }

  header {
    text-align: center;
    margin-bottom: 48px;
  }

  header h1 {
    font-size: 2.4rem;
    font-weight: 700;
    color: #fff;
    letter-spacing: -0.5px;
  }

  header h1 span { color: #6366f1; }

  header p {
    color: #888;
    margin-top: 8px;
    font-size: 1.05rem;
  }

  .upload-section {
    background: #141414;
    border: 1px solid #262626;
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 32px;
  }

  .form-row {
    display: flex;
    gap: 16px;
    margin-bottom: 16px;
  }

  .form-group {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .form-group label {
    font-size: 0.85rem;
    color: #888;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  .form-group input[type="text"] {
    background: #1a1a1a;
    border: 1px solid #333;
    border-radius: 8px;
    padding: 12px 16px;
    color: #fff;
    font-size: 1rem;
    outline: none;
    transition: border-color 0.2s;
  }

  .form-group input[type="text"]:focus {
    border-color: #6366f1;
  }

  .file-drop {
    border: 2px dashed #333;
    border-radius: 12px;
    padding: 40px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    margin-bottom: 16px;
    position: relative;
  }

  .file-drop:hover, .file-drop.dragover {
    border-color: #6366f1;
    background: rgba(99, 102, 241, 0.05);
  }

  .file-drop.has-file {
    border-color: #22c55e;
    background: rgba(34, 197, 94, 0.05);
  }

  .file-drop input[type="file"] {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
  }

  .file-drop .icon { font-size: 2rem; margin-bottom: 8px; }
  .file-drop .label { color: #888; font-size: 0.95rem; }
  .file-drop .filename { color: #22c55e; font-weight: 600; margin-top: 4px; }

  .btn {
    width: 100%;
    padding: 14px;
    background: #6366f1;
    color: #fff;
    border: none;
    border-radius: 10px;
    font-size: 1.1rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.2s;
  }

  .btn:hover { background: #5558e6; }
  .btn:disabled { background: #333; color: #666; cursor: not-allowed; }

  .btn.running {
    background: #1a1a2e;
    border: 1px solid #6366f1;
    animation: pulse 2s infinite;
  }

  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.7; }
  }

  /* Results */
  .results { display: none; }
  .results.visible { display: block; }

  .pipeline-stages {
    display: flex;
    flex-direction: column;
    gap: 16px;
    margin-bottom: 32px;
  }

  .stage {
    background: #141414;
    border: 1px solid #262626;
    border-radius: 12px;
    padding: 20px 24px;
    opacity: 0;
    transform: translateY(10px);
    transition: all 0.4s ease;
  }

  .stage.visible {
    opacity: 1;
    transform: translateY(0);
  }

  .stage-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
  }

  .stage-name {
    font-weight: 600;
    font-size: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .stage-name .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #6366f1;
  }

  .stage-meta {
    display: flex;
    gap: 16px;
    font-size: 0.85rem;
  }

  .stage-meta .wer {
    font-weight: 700;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.85rem;
  }

  .wer.good { background: rgba(34,197,94,0.15); color: #22c55e; }
  .wer.ok { background: rgba(250,204,21,0.15); color: #facc15; }
  .wer.bad { background: rgba(239,68,68,0.15); color: #ef4444; }

  .stage-time { color: #666; }

  .stage-text {
    color: #aaa;
    font-size: 0.9rem;
    line-height: 1.6;
    max-height: 80px;
    overflow: hidden;
    position: relative;
  }

  .stage-text.expanded { max-height: none; }

  .expand-btn {
    background: none;
    border: none;
    color: #6366f1;
    cursor: pointer;
    font-size: 0.85rem;
    margin-top: 4px;
    padding: 0;
  }

  /* Final Output */
  .final-output {
    background: #141414;
    border: 1px solid #6366f1;
    border-radius: 16px;
    padding: 28px;
  }

  .final-output h3 {
    font-size: 1.1rem;
    margin-bottom: 16px;
    color: #fff;
  }

  .final-text {
    color: #ddd;
    line-height: 1.8;
    font-size: 0.95rem;
    white-space: pre-wrap;
    max-height: 300px;
    overflow-y: auto;
  }

  .summary-bar {
    display: flex;
    gap: 24px;
    margin-top: 20px;
    padding-top: 16px;
    border-top: 1px solid #262626;
    flex-wrap: wrap;
  }

  .summary-stat {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .summary-stat .label { font-size: 0.75rem; color: #666; text-transform: uppercase; letter-spacing: 0.5px; }
  .summary-stat .value { font-size: 1.3rem; font-weight: 700; }
  .summary-stat .value.green { color: #22c55e; }
  .summary-stat .value.purple { color: #6366f1; }

  .footer {
    text-align: center;
    margin-top: 48px;
    color: #444;
    font-size: 0.85rem;
  }

  .footer a { color: #6366f1; text-decoration: none; }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>🎤 Rap <span>Transcriber</span></h1>
    <p>AI-powered lyric transcription for rap music</p>
  </header>

  <div class="upload-section">
    <div class="file-drop" id="fileDrop">
      <input type="file" id="audioFile" accept="audio/*,video/*,.mp3,.wav,.mp4,.m4a,.flac">
      <div class="icon">🎵</div>
      <div class="label">Drop audio file here or click to browse</div>
      <div class="filename" id="fileName"></div>
    </div>

    <div class="form-row">
      <div class="form-group">
        <label>Song Title (optional — enables Genius lyrics fetch)</label>
        <input type="text" id="songTitle" placeholder="e.g. Plant Life">
      </div>
      <div class="form-group">
        <label>Artist (optional — improves search)</label>
        <input type="text" id="artistName" placeholder="e.g. 6 Dogs">
      </div>
    </div>

    <button class="btn" id="transcribeBtn" disabled onclick="transcribe()">
      Upload audio to begin
    </button>
  </div>

  <div class="results" id="results">
    <div class="pipeline-stages" id="stages"></div>
    <div class="final-output" id="finalOutput" style="display:none">
      <h3>📝 Final Transcription</h3>
      <div class="final-text" id="finalText"></div>
      <div class="summary-bar" id="summaryBar"></div>
    </div>
  </div>

  <div class="footer">
    Built by Zachary Mills · <a href="https://github.com/zmills1212/rap-transcriber" target="_blank">GitHub</a>
  </div>
</div>

<script>
const fileInput = document.getElementById('audioFile');
const fileDrop = document.getElementById('fileDrop');
const fileName = document.getElementById('fileName');
const btn = document.getElementById('transcribeBtn');

fileInput.addEventListener('change', () => {
  if (fileInput.files.length) {
    const name = fileInput.files[0].name;
    fileName.textContent = name;
    fileDrop.classList.add('has-file');
    btn.disabled = false;
    btn.textContent = 'Transcribe';
  }
});

fileDrop.addEventListener('dragover', e => { e.preventDefault(); fileDrop.classList.add('dragover'); });
fileDrop.addEventListener('dragleave', () => fileDrop.classList.remove('dragover'));
fileDrop.addEventListener('drop', e => {
  e.preventDefault();
  fileDrop.classList.remove('dragover');
  fileInput.files = e.dataTransfer.files;
  fileInput.dispatchEvent(new Event('change'));
});

async function transcribe() {
  const file = fileInput.files[0];
  if (!file) return;

  const song = document.getElementById('songTitle').value.trim();
  const artist = document.getElementById('artistName').value.trim();

  btn.disabled = true;
  btn.textContent = 'Running pipeline...';
  btn.classList.add('running');

  const resultsDiv = document.getElementById('results');
  const stagesDiv = document.getElementById('stages');
  const finalDiv = document.getElementById('finalOutput');
  resultsDiv.classList.add('visible');
  stagesDiv.innerHTML = '';
  finalDiv.style.display = 'none';

  // Show loading stage
  addStage(stagesDiv, { name: 'Processing', text: 'Running Whisper ASR + pipeline...', loading: true });

  const formData = new FormData();
  formData.append('audio', file);
  formData.append('song', song);
  formData.append('artist', artist);

  try {
    const resp = await fetch('/transcribe', { method: 'POST', body: formData });
    const data = await resp.json();

    if (data.error) {
      stagesDiv.innerHTML = '';
      addStage(stagesDiv, { name: 'Error', text: data.error });
      btn.disabled = false;
      btn.textContent = 'Transcribe';
      btn.classList.remove('running');
      return;
    }

    // Render stages with animation
    stagesDiv.innerHTML = '';
    for (let i = 0; i < data.stages.length; i++) {
      setTimeout(() => {
        addStage(stagesDiv, data.stages[i]);
      }, i * 300);
    }

    // Show final output
    setTimeout(() => {
      finalDiv.style.display = 'block';
      document.getElementById('finalText').textContent = data.final_text;

      const bar = document.getElementById('summaryBar');
      bar.innerHTML = '';

      if (data.summary.whisper_wer !== null) {
        bar.innerHTML += stat('Whisper WER', data.summary.whisper_wer + '%', '');
        bar.innerHTML += stat('Post-Proc WER', data.summary.postproc_wer + '%', '');
        bar.innerHTML += stat('Final WER', data.summary.final_wer + '%', 'green');
        bar.innerHTML += stat('Improvement', data.summary.improvement + '%', 'green');
        if (data.confidence) bar.innerHTML += stat('Confidence', data.confidence + '%', 'purple');
      } else {
        bar.innerHTML += stat('Mode', 'No reference lyrics', '');
        bar.innerHTML += `<div class="summary-stat"><span class="label">Tip</span><span class="value" style="font-size:0.9rem;color:#888">Add song title for Genius lookup</span></div>`;
      }
    }, data.stages.length * 300 + 200);

  } catch (err) {
    stagesDiv.innerHTML = '';
    addStage(stagesDiv, { name: 'Error', text: err.message });
  }

  btn.disabled = false;
  btn.textContent = 'Transcribe Again';
  btn.classList.remove('running');
}

function addStage(container, stage) {
  const div = document.createElement('div');
  div.className = 'stage';

  let werHTML = '';
  if (stage.wer !== undefined && stage.wer !== null) {
    const cls = stage.wer <= 5 ? 'good' : stage.wer <= 40 ? 'ok' : 'bad';
    werHTML = `<span class="wer ${cls}">${stage.wer}% WER</span>`;
  }
  if (stage.words) {
    werHTML += `<span style="color:#22c55e;font-size:0.85rem">${stage.words} words</span>`;
  }
  if (stage.status === 'not found') {
    werHTML = `<span class="wer bad">not found</span>`;
  }

  const timeHTML = stage.time ? `<span class="stage-time">${stage.time}s</span>` : '';
  const confHTML = stage.confidence ? `<span style="color:#6366f1;font-size:0.85rem">${stage.confidence}% conf</span>` : '';

  const textId = 'text-' + Math.random().toString(36).slice(2);

  div.innerHTML = `
    <div class="stage-header">
      <div class="stage-name"><div class="dot"></div>${stage.name}</div>
      <div class="stage-meta">${werHTML}${confHTML}${timeHTML}</div>
    </div>
    <div class="stage-text" id="${textId}">${stage.loading ? '<em style="color:#6366f1">Processing...</em>' : escapeHtml(stage.text || 'No output')}</div>
    ${!stage.loading && stage.text && stage.text.length > 200 ? `<button class="expand-btn" onclick="toggleExpand('${textId}', this)">Show more</button>` : ''}
  `;

  container.appendChild(div);
  requestAnimationFrame(() => div.classList.add('visible'));
}

function toggleExpand(id, btn) {
  const el = document.getElementById(id);
  el.classList.toggle('expanded');
  btn.textContent = el.classList.contains('expanded') ? 'Show less' : 'Show more';
}

function stat(label, value, colorClass) {
  return `<div class="summary-stat"><span class="label">${label}</span><span class="value ${colorClass}">${value}</span></div>`;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    print("\\n  🎤 Rap Transcriber Web UI")
    print("  Open http://localhost:8000 in your browser\\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
