"""
Build a page for hand-checking the test set.

Picks two clips from each held-out song, including ones Whisper struggled
with, and shows each clip next to its likely lyrics for correction by ear.

Usage:
    python -m training.make_review_page
    open training_data/test_review/review.html
"""

import html
import json
import random
import shutil

from training.prepare_dataset import load_splits
from training.realign_segments import ALL_ROWS, DATA_DIR, lyric_tokens

OUT = DATA_DIR / "test_review"
CLIPS_PER_SONG = 2
CONTEXT = 15  # lyric words shown on either side, in case a label starts late or ends early

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Test set review</title>
<style>
body{font:16px/1.5 system-ui;max-width:760px;margin:2rem auto;padding:0 1rem;color:#1c1c1e;background:#fff}
section{border-top:1px solid #d8d8dc;padding:1.25rem 0}h2{font-size:1rem;margin:0 0 .5rem}
audio{width:100%}textarea{width:100%;box-sizing:border-box;font:inherit;padding:.6rem;min-height:9rem}
.ctx{color:#5f5f66;font-size:.9rem;margin:.4rem 0}label{margin-right:1.25rem}
#bar{position:sticky;top:0;background:#fff;padding:.75rem 0;border-bottom:1px solid #d8d8dc}
button{font:inherit;padding:.4rem 1rem}
</style>
<h1>Test set review</h1>
<p>Play each clip and edit the text until it is exactly what you hear, including ad-libs. Grey words are
the lyrics just before and after, in case the clip covers them. Tick "Checked" when it is right, or "Skip" if
nobody could tell what is said. Your work is kept in this browser; press Save when finished.</p>
<div id="bar"><span id="count"></span> <button id="save">Save results</button></div>
__CLIPS__
<script>
const KEY='rap-test-review',saved=JSON.parse(localStorage.getItem(KEY)||'{}'),all=[...document.querySelectorAll('section')];
const read=s=>({text:s.querySelector('textarea').value,checked:s.querySelector('.ok').checked,skip:s.querySelector('.skip').checked});
function update(){const o={};all.forEach(s=>o[s.dataset.clip]=read(s));localStorage.setItem(KEY,JSON.stringify(o));
document.getElementById('count').textContent=Object.values(o).filter(x=>x.checked||x.skip).length+' of '+all.length+' done';return o}
all.forEach(s=>{const v=saved[s.dataset.clip];if(v){s.querySelector('textarea').value=v.text;s.querySelector('.ok').checked=v.checked;s.querySelector('.skip').checked=v.skip}
s.addEventListener('input',update)});update();
document.getElementById('save').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify(update(),null,1)],{type:'application/json'}));a.download='test_set_checked.json';a.click()};
</script></html>"""


def main():
    test_songs = set(load_splits()["test"])
    samples = {s["id"]: s for s in json.loads((DATA_DIR / "manifest.json").read_text())["samples"]}
    by_song = {}
    for row in json.loads(ALL_ROWS.read_text()):
        # Skip only clips with nothing to check; hard clips belong in a fair test
        if row["original_sample_id"] in test_songs and row["text"] and row["alignment_score"] >= 0.25:
            by_song.setdefault(row["original_sample_id"], []).append(row)

    rng = random.Random(42)
    OUT.mkdir(exist_ok=True)
    clips = []
    for sid in sorted(by_song):
        picks = rng.sample(by_song[sid], min(CLIPS_PER_SONG, len(by_song[sid])))
        words = [w for w, _ in lyric_tokens((DATA_DIR / samples[sid]["transcript_file"]).read_text(errors="replace"))]
        for row in sorted(picks, key=lambda r: r["chunk_index"]):
            name = f"{sid}_{row['chunk_index']:03d}.wav"
            shutil.copyfile(row["audio_path"], OUT / name)
            label = row["text"].split()
            at = next((i for i in range(len(words)) if words[i:i + len(label)] == label), None)
            before = " ".join(words[max(0, at - CONTEXT):at]) if at is not None else ""
            after = " ".join(words[at + len(label):][:CONTEXT]) if at is not None else ""
            e = html.escape
            clips.append(f'<section data-clip="{name}"><h2>Clip {len(clips) + 1}</h2>'
                         f'<audio controls preload="none" src="{name}"></audio><p class="ctx">{e(before)}</p>'
                         f'<textarea aria-label="Lyrics for clip {len(clips) + 1}">{e(row["text"])}</textarea><p class="ctx">{e(after)}</p>'
                         f'<label><input type="checkbox" class="ok"> Checked</label>'
                         f'<label><input type="checkbox" class="skip"> Skip</label></section>')
    (OUT / "review.html").write_text(PAGE.replace("__CLIPS__", "\n".join(clips)))
    print(f"{len(clips)} clips from {len(by_song)} songs: {OUT / 'review.html'}")


if __name__ == "__main__":
    main()
