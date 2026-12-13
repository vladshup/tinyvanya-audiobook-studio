const $ = id => document.getElementById(id);
const KEY = 'tinyvanya-voice-markup-v1';
let last = null;

function load() {
  try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { return {}; }
}
function save() {
  localStorage.setItem(KEY, JSON.stringify({
    endpoint: $('endpoint').value, model: $('model').value,
    chunk_chars: Number($('chunk_chars').value),
  }));
}
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}

document.addEventListener('DOMContentLoaded', () => {
  const s = load();
  $('endpoint').value = s.endpoint || 'http://127.0.0.1:8080/v1/chat/completions';
  $('model').value = s.model || 'gemma-4-31b';
  $('chunk_chars').value = s.chunk_chars || 10000;
  ['endpoint', 'model', 'chunk_chars'].forEach(id => $(id).addEventListener('change', save));

  $('file').addEventListener('change', async e => {
    const f = e.target.files[0];
    if (!f) return;
    const raw = await f.text();
    if (f.name.toLowerCase().endsWith('.fb2')) {
      const doc = new DOMParser().parseFromString(raw, 'application/xml');
      $('source').value = [...doc.getElementsByTagNameNS('*', 'p')]
        .map(p => p.textContent.trim()).filter(Boolean).join('\n\n');
    } else {
      $('source').value = raw;
    }
  });

  $('run').addEventListener('click', async () => {
    $('run').disabled = true; $('log').textContent = 'Разметка…';
    try {
      const r = await fetch('/api/mark', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: $('source').value, endpoint: $('endpoint').value.trim(),
          model: $('model').value.trim(), chunk_chars: Number($('chunk_chars').value),
        }),
      });
      const j = await r.json();
      if (j.error) { $('log').textContent = j.error; return; }
      last = j;
      $('result').value = j.text;
      $('log').textContent = (j.log || []).join('\n');
      $('download').disabled = $('download_json').disabled = false;
    } catch (err) {
      $('log').textContent = 'Ошибка: ' + err;
    } finally {
      $('run').disabled = false;
    }
  });

  $('download').addEventListener('click', () => {
    if (last) download('marked.txt', last.text, 'text/plain;charset=utf-8');
  });
  $('download_json').addEventListener('click', () => {
    if (last) download('marked.json', JSON.stringify(last, null, 2), 'application/json');
  });
});
