const $ = id => document.getElementById(id);
const STORAGE_KEY = 'tinyvanya-audiobook-ui-v1';
const LANG_KEY = 'tinyvanya-lang-v1';
let cfg = null;
let polling = null;
let runtimeBusy = false;
let LANG = localStorage.getItem(LANG_KEY) || 'ru';

const I18N = {
  ru: {
    page_title: 'Tiny Vanya · Аудиокниги', title_suffix: 'Аудиокниги',
    subtitle: 'Локальная озвучка книг · ONNX на CPU · два голоса · главы в MP3',
    sec_folders: '1. Папки', input_dir: 'Входная папка (.txt, .fb2, .fb2.zip)',
    browse: 'Выбрать…', output_dir: 'Выходная папка',
    preview: 'Предпросмотр глав', preview_hint: 'Главы → куски по абзацам → один MP3 на главу',
    sec_voice: '2. Голос и модель', voice_label: 'Голос', device: 'Устройство', threads: 'Потоки CPU',
    chunk_chars: 'Кусок, знаков',
    voice_hint: 'M1 — мужской, F1 — женский. Клонирования нет. GPU (CUDA) работает только с onnxruntime-gpu и библиотеками CUDA/cuDNN; без них приложение само откатится на CPU. Куски нужны только для прогресса.',
    sec_pauses: '3. Паузы',
    duration_guard: 'Коррекция пауз в дефисных словах (Duration Guard)',
    particle_to: 'Коррекция частицы -то (t_ʌ → t_ə)',
    autofill_dict: 'Автодополнение словаря dic.txt',
    demagog: 'Предобработка Demagog-RS (ударения, числа, ё)',
    dialog_voices: 'Диалоги на два голоса (метки ♂/♀)',
    alternate_dialog: 'Чередовать реплики без меток',
    voice_mode: 'Режим загрузки голосов',
    voice_mode_single: 'одна модель',
    voice_mode_two: 'две модели',
    pauses_hint: 'Duration Guard патчит ONNX-граф и убирает аномальные паузы, не меняя фонемы и ударения. По умолчанию включён; коррекция -то по умолчанию выключена — записи из dic.txt имеют приоритет.',
    sec_speech: '4. Параметры речи', speed: 'Скорость', pitch_shift: 'Сдвиг тона',
    pitch_range: 'Размах тона',
    speech_hint: '1.0 — скорость как при обучении (дефолт); 0.000 — родной тон модели; размах 1.0 — как предсказано моделью. Ударение правится знаком «+» перед гласным, вопрос — «^» перед словом.',
    sec_mp3: '4. MP3', mode: 'Режим', cbr_bitrate: 'Битрейт CBR',
    vbr_quality: 'Качество VBR', vbr_hint: '(0 — лучшее)',
    skip_existing: 'Пропускать готовые MP3', yes: 'да', no: 'нет',
    stop: 'Остановить', reset: 'Сбросить настройки', exit: 'Выход', start: 'Начать озвучивание',
    no_files: 'файлы не найдены', chapters: 'глав', chars: 'знаков',
    engine_label: 'движок:', engine_on: 'ONNX ·', engine_off: 'движок: выключен',
    runtime: 'загрузка:', st_idle: 'ожидание', st_starting: 'загрузка модели…',
    st_running: 'озвучивание…', st_done: 'готово', st_error: 'ошибка', st_cancelled: 'остановлено',
    eta_calc: 'ETA: считаем…', unit_s: 'с', unit_min: 'мин', unit_h: 'ч',
    closed: 'Приложение закрыто. Можно закрыть вкладку.',
  },
  en: {
    page_title: 'Tiny Vanya · Audiobooks', title_suffix: 'Audiobooks',
    subtitle: 'Local book narration · ONNX on CPU · two voices · one MP3 per chapter',
    sec_folders: '1. Folders', input_dir: 'Input folder (.txt, .fb2, .fb2.zip)',
    browse: 'Browse…', output_dir: 'Output folder',
    preview: 'Preview chapters', preview_hint: 'Chapters → paragraph chunks → one MP3 per chapter',
    sec_voice: '2. Model and voice', voice_label: 'Voice', device: 'Device', threads: 'CPU threads',
    chunk_chars: 'Chunk, chars',
    voice_hint: 'M1 — male, F1 — female. No voice cloning. GPU (CUDA) needs onnxruntime-gpu plus CUDA/cuDNN libraries; without them the app falls back to CPU automatically. Chunks are for progress only.',
    sec_pauses: '3. Pauses',
    duration_guard: 'Fix pauses in hyphenated words (Duration Guard)',
    particle_to: 'Fix the -то particle (t_ʌ → t_ə)',
    autofill_dict: 'Auto-fill dic.txt dictionary',
    demagog: 'Demagog-RS preprocessing (stress, numbers, ё)',
    dialog_voices: 'Two-voice dialogues (♂/♀ markers)',
    alternate_dialog: 'Alternate unmarked replies',
    voice_mode: 'Voice model mode',
    voice_mode_single: 'one model',
    voice_mode_two: 'two models',
    pauses_hint: 'Duration Guard patches the ONNX graph and removes abnormal pauses without changing phonemes or stress. Enabled by default; -то correction is off by default — dic.txt entries take priority.',
    sec_speech: '4. Speech settings', speed: 'Speed', pitch_shift: 'Pitch shift',
    pitch_range: 'Pitch range',
    speech_hint: '1.0 is the trained tempo (default); 0.000 is the model\'s native pitch; range 1.0 is as predicted. Put «+» before a stressed vowel and «^» before the word a question is about.',
    sec_mp3: '4. MP3', mode: 'Mode', cbr_bitrate: 'CBR bitrate',
    vbr_quality: 'VBR quality', vbr_hint: '(0 = best)',
    skip_existing: 'Skip existing MP3', yes: 'yes', no: 'no',
    stop: 'Stop', reset: 'Reset settings', exit: 'Exit', start: 'Start narration',
    no_files: 'no files found', chapters: 'chapters', chars: 'chars',
    engine_label: 'engine:', engine_on: 'ONNX ·', engine_off: 'engine: off',
    runtime: 'download:', st_idle: 'idle', st_starting: 'loading model…',
    st_running: 'narrating…', st_done: 'done', st_error: 'error', st_cancelled: 'stopped',
    eta_calc: 'ETA: estimating…', unit_s: 's', unit_min: 'min', unit_h: 'h',
    closed: 'Application closed. You can close this tab.',
  },
};

function t(key) {
  return (I18N[LANG] && I18N[LANG][key]) || I18N.ru[key] || key;
}

function applyLang(lang) {
  LANG = lang;
  localStorage.setItem(LANG_KEY, lang);
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = t(el.dataset.i18n); });
  $('btn_lang').textContent = lang === 'ru' ? 'EN' : 'RU';
  $('btn_lang').title = lang === 'ru' ? 'Switch to English' : 'Переключиться на русский';
  refreshRuntime();
  poll();
}

function saveState() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(collect())); } catch (e) {}
}

function loadState() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || 'null'); } catch (e) { return null; }
}

function restoreState(saved) {
  if (!saved) return;
  for (const [k, v] of Object.entries(saved)) {
    const el = $(k);
    if (!el) continue;
    if (k === 'skip_existing' || k === 'duration_guard' || k === 'particle_to'
        || k === 'autofill_dict' || k === 'demagog'
        || k === 'dialog_voices' || k === 'alternate_dialog') { el.value = v ? '1' : '0'; continue; }
    if (el.tagName === 'SELECT') {
      if ([...el.options].some(o => o.value === v)) el.value = v;
    } else {
      el.value = v;
    }
  }
}

function setVoices(el, items, selected) {
  el.innerHTML = '';
  items.forEach(v => {
    const o = document.createElement('option');
    o.value = v.name;
    o.textContent = v.name + (v.available ? '' : ' (↓)');
    if (o.value === selected) o.selected = true;
    el.appendChild(o);
  });
}

function syncLabels() {
  $('threads_v').textContent = $('threads').value;
  $('chunk_chars_v').textContent = $('chunk_chars').value;
  $('speed_v').textContent = Number($('speed').value).toFixed(2);
  $('pitch_shift_v').textContent = Number($('pitch_shift').value).toFixed(3);
  $('pitch_range_v').textContent = Number($('pitch_range').value).toFixed(2);
}

function applyDefaults(d) {
  $('input_dir').value = d.input_dir;
  $('output_dir').value = d.output_dir;
  setVoices($('voice'), d.voices, d.defaults.voice);
  Object.entries(d.defaults).forEach(([k, v]) => {
    const el = $(k);
    if (!el || k === 'voice') return;
    if (typeof v === 'boolean') el.value = v ? '1' : '0';
    else el.value = v;
  });
  syncLabels();
}

function collect() {
  return {
    voice: $('voice').value,
    device: $('device').value,
    duration_guard: $('duration_guard').value === '1',
    particle_to: $('particle_to').value === '1',
    autofill_dict: $('autofill_dict').value === '1',
    demagog: $('demagog').value === '1',
    dialog_voices: $('dialog_voices').value === '1',
    alternate_dialog: $('alternate_dialog').value === '1',
    voice_mode: $('voice_mode').value,
    input_dir: $('input_dir').value.trim(),
    output_dir: $('output_dir').value.trim(),
    threads: Number($('threads').value),
    chunk_chars: Number($('chunk_chars').value),
    speed: Number($('speed').value),
    pitch_shift: Number($('pitch_shift').value),
    pitch_range: Number($('pitch_range').value),
    mp3_mode: $('mp3_mode').value,
    mp3_kbps: Number($('mp3_kbps').value),
    mp3_vbr_q: Number($('mp3_vbr_q').value),
    skip_existing: $('skip_existing').value === '1',
  };
}

async function refreshVersion() {
  try {
    const j = await (await fetch('/api/version')).json();
    $('version').textContent = 'v. ' + j.version;
  } catch (e) {}
}

async function pickFolder(target) {
  try {
    const r = await fetch('/api/pick', { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ target }) });
    const j = await r.json();
    if (j.path) { $(target).value = j.path; saveState(); }
  } catch (e) {}
}

async function preview() {
  const r = await fetch('/api/preview', { method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ input_dir: $('input_dir').value.trim(),
      demagog: $('demagog').value === '1' }) });
  const j = await r.json();
  const box = $('preview');
  if (!j.files || !j.files.length) { box.innerHTML = `<div class="hint">${t('no_files')}</div>`; return; }
  const rows = j.files.map(f => f.error
    ? `<tr><td>${f.file}</td><td colspan="2" style="color:var(--danger)">${f.error}</td></tr>`
    : `<tr><td>${f.file}</td><td>${f.chapters} ${t('chapters')}</td><td>${(f.chars/1000).toFixed(1)}k ${t('chars')} · ${f.first}</td></tr>`).join('');
  box.innerHTML = `<table>${rows}</table>`;
}

async function refreshRuntime() {
  const pill = $('engine-pill');
  try {
    const rt = await (await fetch('/api/runtime')).json();
    if (['checking', 'downloading'].includes(rt.status)) {
      runtimeBusy = true;
      pill.textContent = `${t('runtime')} ${rt.progress || 0}%`;
      pill.className = 'pill';
      $('btn_start').disabled = true;
      return;
    }
    runtimeBusy = false;
    if (rt.status === 'error') {
      pill.textContent = `${t('runtime')} ${t('st_error')}`;
      pill.className = 'pill off';
      return;
    }
    const j = await (await fetch('/api/engine')).json();
    const voice = j.voice || $('voice').value;
    const device = j.device === 'GPU' ? 'GPU' : 'CPU';
    pill.textContent = `${t('engine_label')} ${t('engine_on')} ${device} · ${voice}`
      + (j.duration_guard ? ' · DG' : '');
    pill.className = 'pill on';
    const gpuOption = $('device').options[1];
    if (gpuOption) gpuOption.textContent = j.cuda_available ? 'GPU (CUDA)' : 'GPU (нет CUDA)';
    $('btn_start').disabled = false;
  } catch (e) {}
}

function fmtEta(sec, status) {
  if (status !== 'running' && status !== 'starting') return '';
  if (!sec || !isFinite(sec)) return t('eta_calc');
  sec = Math.max(0, Math.round(sec));
  if (sec < 60) return `ETA ≈ ${sec} ${t('unit_s')}`;
  const m = Math.floor(sec / 60), s = sec % 60;
  if (m < 60) return `ETA ≈ ${m} ${t('unit_min')} ${s} ${t('unit_s')}`;
  return `ETA ≈ ${Math.floor(m / 60)} ${t('unit_h')} ${m % 60} ${t('unit_min')}`;
}

async function poll() {
  const j = await (await fetch('/api/status')).json();
  const active = ['starting', 'running'].includes(j.status);
  const statuses = { idle: t('st_idle'), starting: t('st_starting'), running: t('st_running'),
                     done: t('st_done'), error: t('st_error'), cancelled: t('st_cancelled') };
  $('status_text').textContent = statuses[j.status] || j.status;
  $('counter').textContent = `${j.done} / ${j.total || 0}`;
  $('eta').textContent = fmtEta(j.eta_seconds, j.status);
  $('rtf').textContent = j.rtf ? `RTF ${j.rtf.toFixed(3)}` : '';
  $('progress_bar').style.width = j.total ? `${100 * j.done / j.total}%` : '0%';
  $('current').textContent = [j.book, j.chapter].filter(Boolean).join(' · ');
  $('log').textContent = j.log.join('\n');
  $('log').scrollTop = $('log').scrollHeight;
  $('btn_start').disabled = active || runtimeBusy;
  $('btn_cancel').disabled = !active;
  if (!active && polling) { clearInterval(polling); polling = null; refreshRuntime(); }
}

async function startJob() {
  const r = await fetch('/api/start', { method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(collect()) });
  const j = await r.json();
  if (!j.ok) { alert(j.message); return; }
  $('btn_start').disabled = true;
  $('btn_cancel').disabled = false;
  if (!polling) polling = setInterval(poll, 1000);
  poll();
}

async function cancelJob() {
  await fetch('/api/cancel', { method: 'POST' });
}

document.addEventListener('DOMContentLoaded', async () => {
  refreshVersion();
  cfg = await (await fetch('/api/defaults')).json();
  applyDefaults(cfg.defaults ? { ...cfg, ...cfg.defaults } : cfg);
  restoreState(loadState());
  applyLang(LANG);
  syncLabels();
  ['threads', 'chunk_chars', 'speed', 'pitch_shift', 'pitch_range'].forEach(id =>
    $(id).addEventListener('input', syncLabels));
  document.querySelectorAll('input, select').forEach(el => {
    el.addEventListener('change', saveState);
    el.addEventListener('input', saveState);
  });
  $('voice').addEventListener('change', () => { saveState(); refreshRuntime(); });
  document.querySelectorAll('[data-pick]').forEach(b =>
    b.addEventListener('click', () => pickFolder(b.dataset.pick)));
  $('btn_preview').addEventListener('click', preview);
  $('btn_start').addEventListener('click', startJob);
  $('btn_cancel').addEventListener('click', cancelJob);
  $('btn_lang').addEventListener('click', () => applyLang(LANG === 'ru' ? 'en' : 'ru'));
  $('btn_reset').addEventListener('click', () => {
    localStorage.removeItem(STORAGE_KEY);
    location.reload();
  });
  $('btn_exit').addEventListener('click', async () => {
    await fetch('/api/shutdown', { method: 'POST' });
    document.body.innerHTML = `<div style="padding:40px;font:16px sans-serif">${t('closed')}</div>`;
  });
  setInterval(refreshRuntime, 5000);
  refreshRuntime();
  poll();
});
