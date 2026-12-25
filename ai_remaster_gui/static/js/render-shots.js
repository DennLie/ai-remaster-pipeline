function drawShots() {
  drawShotStage({
    key: 'shots',
    heading: 'Shots',
    runLabel: state.shot_scenes?.taken && !state.shot_scenes.found ? 'Take over the scenes' : 'Run Shot Detection',
    outputLimit: null,
  });
}

/* The page "Single Scenes" has divided the film already, and a person may have corrected it there. */
function shotScenesHtml() {
  const { scenes, taken, found, different, divided } = state.shot_scenes || {};
  if (!scenes) return '';
  if (found && !different) return divided
    ? '<p class="field-help">The film is divided here as on the page “Single Scenes”. Long scenes are divided further, so that every part gets a still that suits it.</p>'
    : '<p class="field-help">The film is divided here as on the page “Single Scenes”.</p>';
  if (!found) return `<p class="field-help">${taken ? `The page “Single Scenes” has found ${scenes} scenes in this film already. They are taken over, not searched for again.` : 'Shot Detection has settings of its own here, so it searches for the scenes again.'}</p>`;
  return `
    <div class="inline-note">
      <p>${esc(`The film is divided differently here than on the page “Single Scenes”, at ${different} ${different === 1 ? 'place' : 'places'}.`)}</p>
      <button type="button" onclick="takeScenesOver()" ${state.running || state.queue_running ? 'disabled' : ''}>Divide the film like there</button>
      <p class="field-help">Scenes that begin and end as before keep their coloured still. What you divided or joined on this page is lost.</p>
    </div>`;
}

async function takeScenesOver() {
  const result = await postJson('/api/scenes/to-shots', {});
  if (!result.ok) return alert(result.error);
  await refresh(true);
}

function drawReferences() {
  drawShotStage({
    key: 'references',
    heading: 'References',
    runLabel: 'Run Reference Generation',
    outputLimit: 8,
    afterRender: wireReferenceTimeControls,
  });
}

function drawColour() {
  drawShotStage({
    key: 'colour',
    heading: 'Shot Segments',
    runLabel: 'Run Colorization',
    outputLimit: null,
  });
}

function outputExists(stageKey, path) {
  if (!path) return false;
  const needle = normalizeStatePath(path);
  const outputs = (state.existing_outputs && state.existing_outputs[stageKey]) || [];
  return outputs.some(existing => {
    const current = normalizeStatePath(existing);
    return current === needle || current.endsWith('/' + needle) || needle.endsWith('/' + current);
  });
}

function normalizeStatePath(path) {
  return String(path || '').replace(/\\/g, '/').replace(/^\.\//, '').toLowerCase();
}

function drawShotStage({ key, heading, runLabel, outputLimit, afterRender }) {
  const st = stage(key);
  const s = settings(key);
  const expected = (state.expected_outputs && state.expected_outputs[key]) || [];
  const sp = stageProgress(key);
  const visibleFields = shotStageVisibleFields(st, s);
  const fields = wanted => visibleFields.filter(f => isEssentialField(key, f) === wanted)
    .map(f => fieldHtml(st, f, shotFieldOptions(key, f, s))).join('');

  document.getElementById('app').innerHTML = `
    <div class="shot-page">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${stageActionsHtml(key, runLabel)}
        ${key === 'shots' ? shotScenesHtml() : ''}
        ${fields(true)}
        ${key === 'references' ? referenceGenerationOptionsHtml(s) : ''}
        ${key === 'colour' ? colourQcSummaryHtml() : ''}
        ${key === 'colour' && s.method !== 'osi_masked_lab' ? colorizationMethodWarning(s) : ''}
        ${advancedHtml(`
          ${key === 'shots' ? shotDetectionInputStatus(s) : ''}
          ${key === 'references' ? renderDdcolorEnvStatusHtml(s) : ''}
          ${(key === 'references' || key === 'colour') ? activeColorBibleBannerHtml(key) : ''}
          ${key === 'colour' ? osiMaskStatusHtml(s) : ''}
          ${fields(false)}
          ${shotOutputList(expected, outputLimit)}
          ${stageCheckboxes(s)}
          <div class="command" id="cmd"></div>`)}
      </section>
      <section class="card">
        <h2>${heading}</h2>
        <div id="shotCards">${shotCards(key)}</div>
      </section>
    </div>
  `;

  bindStageFields(key);
  if (afterRender) afterRender();
  showCommand(key);
  if (key === 'shots') {
    lastShotsStructure = shotsStructureSignature();
    ensureShotSheets((state.shot_views || {}).shots_manifest || '');
  }
}

// ── Scrub sheets ────────────────────────────────────────────────────────────
// The server tiles every frame of the shot video into small contact sheets once
// (scrub_sheets.py). Scrubbing then only moves a background window over a sheet
// the browser already holds, so a slider drag never waits on a request.

const shotSheets = {};
let lastShotsStructure = '';
let shotPointerDown = false;
let shotBoundarySavesInFlight = 0;

document.addEventListener('pointerdown', event => {
  if (event.target && event.target.matches && event.target.matches('input[type=range]')) shotPointerDown = true;
}, true);
['pointerup', 'pointercancel'].forEach(type => document.addEventListener(type, () => { shotPointerDown = false; }, true));

function shotInteractionActive() {
  return shotPointerDown || shotBoundarySavesInFlight > 0 || isEditingField();
}

function shotsStructureSignature() {
  const view = state.shot_views || {};
  return JSON.stringify({
    manifest: view.shots_manifest || '',
    rows: (view.shots || []).map(row => [row.start_frame, row.end_boundary_frame, row.enabled, row.fade_to_next, row.crossfade_seconds]),
    running: state.running,
    running_stage: state.running_stage,
  });
}

function updateShotsDynamicStatus() {
  const sp = stageProgress('shots');
  const progressEl = document.querySelector('.shot-page > section:first-child .phase-progress');
  if (progressEl) progressEl.outerHTML = progressHtml(sp.percent, sp.label);
  if (shotsStructureSignature() === lastShotsStructure || shotInteractionActive()) return;
  const snap = captureScrollState();
  draw(false);
  restoreScrollState(snap);
}

async function ensureShotSheets(manifest) {
  if (!manifest) return;
  const known = shotSheets[manifest];
  if (known && (known.ready || known.error)) return paintAllShotThumbs(manifest);
  if (known && known.polling) return;
  shotSheets[manifest] = { polling: true };
  try {
    for (;;) {
      const result = await api('/api/shot-sheets?manifest=' + encodeURIComponent(manifest));
      if (!result.ok || result.error) {
        shotSheets[manifest] = { error: result.error || 'Scrub previews unavailable' };
        break;
      }
      if (result.ready) {
        shotSheets[manifest] = result;
        break;
      }
      await new Promise(resolve => setTimeout(resolve, 700));
    }
  } catch (error) {
    shotSheets[manifest] = { error: String(error) };
  }
  paintAllShotThumbs(manifest);
}

function readyShotSheets(manifest) {
  const info = shotSheets[manifest];
  return info && info.ready ? info : null;
}

function sheetUrl(info, sheet) {
  return media(`${info.directory}/sheet_${String(sheet).padStart(5, '0')}.jpg`);
}

// Sheets decoded ahead for a slider being dragged. Bounded: a decoded 5x5 sheet is ~8 MB.
const SCRUB_DECODED_SHEETS = 8;
const decodedSheets = new Map();
const prefetchedSheets = new Set();

function decodedSheet(url) {
  let image = decodedSheets.get(url);
  if (image) {
    decodedSheets.delete(url);
  } else {
    image = new Image();
    image.decoding = 'async';
    image.src = url;
    image.ready = image.decode().catch(() => {});
  }
  decodedSheets.set(url, image);
  while (decodedSheets.size > SCRUB_DECODED_SHEETS) decodedSheets.delete(decodedSheets.keys().next().value);
  return image;
}

function prefetchSheet(url) {
  // Downloads into the HTTP cache (sheets are served immutable) without forcing a decode.
  if (prefetchedSheets.has(url)) return;
  prefetchedSheets.add(url);
  new Image().src = url;
}

function paintShotThumb(manifest, elementId, frame, fallbackPath = '', scrubbing = false) {
  const el = document.getElementById(elementId);
  if (!el) return;
  const target = Math.max(0, Math.round(Number(frame) || 0));
  el.dataset.frame = String(target);
  const info = readyShotSheets(manifest);
  if (!info) {
    const img = el.querySelector('img');
    if (img && fallbackPath) {
      const url = media(fallbackPath);
      if (img.getAttribute('src') !== url) img.src = url;
    } else if ((shotSheets[manifest] || {}).error) {
      requestShotThumb(manifest, elementId, target);
    }
    return;
  }
  const per = info.frames_per_sheet;
  const sheet = Math.min(info.sheet_count - 1, Math.floor(target / per));
  const tile = target - sheet * per;
  const col = tile % info.columns;
  const row = Math.floor(tile / info.columns);
  const url = sheetUrl(info, sheet);
  const apply = () => {
    if (el.dataset.frame !== String(target)) return;
    el.style.backgroundImage = `url("${url}")`;
    el.style.backgroundSize = `${info.columns * 100}% ${info.rows * 100}%`;
    el.style.backgroundPosition = `${info.columns > 1 ? (col / (info.columns - 1)) * 100 : 0}% ${info.rows > 1 ? (row / (info.rows - 1)) * 100 : 0}%`;
    el.style.aspectRatio = `${info.tile_width} / ${info.tile_height}`;
    el.classList.add('sheet-ready');
  };
  if (!scrubbing) return apply();
  // While dragging, keep showing the previous tile until a newly needed sheet has decoded,
  // so crossing a sheet boundary never flashes an empty box; fetch the neighbours ahead.
  const image = decodedSheet(url);
  if (image.complete && image.naturalWidth) apply();
  else image.ready.then(apply);
  for (const neighbour of [sheet - 2, sheet - 1, sheet + 1, sheet + 2]) {
    if (neighbour >= 0 && neighbour < info.sheet_count) prefetchSheet(sheetUrl(info, neighbour));
  }
}

function shotThumbFrames(row) {
  const start = Number(row.start_frame || 0);
  const endExclusive = Number(row.end_boundary_frame || (Number(row.end_frame || 0) + 1));
  return {
    start,
    middle: start + Math.max(0, Math.floor((endExclusive - start - 1) / 2)),
    end: Math.max(start, endExclusive - 1),
  };
}

function splitFrame(row) {
  const slider = document.getElementById(`shotSplitRange_${row.index}`);
  return slider ? Number(slider.value) : shotThumbFrames(row).middle;
}

function paintShotRowThumbs(manifest, row) {
  const frames = shotThumbFrames(row);
  paintShotThumb(manifest, `shotBoundaryImg_start_${row.index}`, frames.start, row.start_preview);
  paintShotThumb(manifest, `shotMiddleImg_${row.index}`, splitFrame(row), row.middle_preview);
  paintShotThumb(manifest, `shotBoundaryImg_end_${row.index}`, frames.end, row.end_preview);
}

let shotThumbObserver = null;

// Paint cards as they approach the viewport, so a long shot list only downloads the
// sheets someone actually looks at.
function paintAllShotThumbs(manifest) {
  if (active !== 'shots') return;
  const view = state.shot_views || {};
  if ((view.shots_manifest || '') !== manifest) return;
  if (shotThumbObserver) shotThumbObserver.disconnect();
  shotThumbObserver = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      shotThumbObserver.unobserve(entry.target);
      const row = ((state.shot_views || {}).shots || [])[Number(entry.target.dataset.shotCardIndex)];
      if (row) paintShotRowThumbs(manifest, row);
    }
  }, { rootMargin: '800px 0px' });
  document.querySelectorAll('[data-shot-card-mode="shots"]').forEach(card => shotThumbObserver.observe(card));
}

function scrubThumbHtml(elementId, frame, fallbackPath) {
  return `<div class="scrub-thumb" id="${elementId}" data-frame="${Number(frame) || 0}">${fallbackPath ? `<img src="${media(fallbackPath)}" alt="">` : '<img alt="">'}</div>`;
}

function shotStageVisibleFields(st, s = {}) {
  if (st.key === 'shots') return st.fields.filter(field => field[0] !== 'outpainted_video');
  if (st.key === 'references') {
    const method = s.method || 'qwen';
    const runner = s.reference_runner || 'guided_only';
    const showDdcolor = method === 'ddcolor' || runner !== 'guided_only';
    const ddcolorFields = new Set(['ddcolor_model', 'ddcolor_model_path', 'ddcolor_strength', 'further_stills']);
    const qwenOnlyFields = new Set(['compute', 'prompt', 'prompt_suffix']);
    return st.fields.filter(field => {
      const k = field[0];
      if (k === 'manifest') return false;
      if (ddcolorFields.has(k) && !showDdcolor) return false;
      if (method === 'ddcolor' && qwenOnlyFields.has(k)) return false;
      return true;
    });
  }
  if (st.key === 'colour') {
    const common = new Set(['compute', 'manifest', 'method', 'processing_height']);
    const cloud = new Set(['openai_image_model', 'openai_previous_frames', 'openai_image_size', 'openai_image_quality', 'openai_prompt']);
    const deep = new Set(['frame_propagate', 'use_half_resolution', 'use_torch_compile', 'use_sage_attention']);
    const legacyColorMNet = new Set(['use_torch_compile', 'colormnet_memory_mode', 'colormnet_feature_encoder', 'colormnet_text_guidance', 'colormnet_text_guidance_weight']);
    const osiMaskedLab = new Set(['masks_dir', 'image_segmenter', 'segmenter', 'segmenter_text_prompts', 'color_bible_db', 'film_id', 'osi_flow_scale', 'osi_anchor_strength', 'guided_radius', 'guided_eps', 'osi_run_qc', 'osi_workers']);
    const method = s.method || 'osi_masked_lab';
    if (method === 'osi_masked_lab') return st.fields.filter(field => common.has(field[0]) || osiMaskedLab.has(field[0]));
    if (method === 'openai') return st.fields.filter(field => common.has(field[0]) || cloud.has(field[0]));
    if (method === 'cmnet2') return st.fields.filter(field => common.has(field[0]));
    if (method === 'ltx') return st.fields.filter(field => (common.has(field[0]) && field[0] !== 'processing_height') || field[0].startsWith('ltx_'));
    if (method === 'colormnet') return st.fields.filter(field => common.has(field[0]) || legacyColorMNet.has(field[0]));
    if (method === 'deepexemplar') return st.fields.filter(field => common.has(field[0]) || deep.has(field[0]));
    return st.fields.filter(field => !cloud.has(field[0]) && !field[0].startsWith('ltx_') && !osiMaskedLab.has(field[0]));
  }
  return st.fields;
}

// OpenAI can be shown nearby colour references (up to 9). Qwen 2511 takes a single image, so it
// gets no such option. Qwen-Image-2.1 copies reference shots into the new still unless the still's
// own content is described in the prompt (tested 2026-10-09 on The Most Dangerous Game), so its
// references need "Describe each still" and are held to two; see qwen21_generate_reference.py.
function referenceGenerationOptionsHtml(s) {
  const method = s.method || 'qwen';
  const runner = s.reference_runner || 'guided_only';
  // DDColor takes no seed and no prompt: the same still always gives the same colours.
  if (method === 'ddcolor' || (method === 'qwen' && runner === 'ddcolor_only')) return '';
  return referenceModelOptionsHtml(s, method) + (method === 'openai' ? '' : referenceSeedHtml(s));
}

// OpenAI has no seed: every request already differs.
function referenceSeedHtml(s) {
  return `
    <div class="checks">
      <label>
        Seed
        <input data-field="reference_seed" type="number" min="-1" step="1" value="${esc(s.reference_seed || '-1')}" class="inline-number" aria-label="Reference generation seed">
      </label>
    </div>
    <p class="field-help">-1 picks a new random seed every time, so regenerating a reference gives a different take.
    Each take logs the seed it used; enter that number to make the same take again.</p>
  `;
}

function referenceModelOptionsHtml(s, method) {
  if (method === 'qwen') {
    return `
      <div class="checks">
        <label>
          <input data-field="qwen_send_references" type="checkbox" ${s.qwen_send_references === 'true' ? 'checked' : ''}>
          Also send
          <input data-field="qwen_reference_count" type="number" min="1" max="2" step="1" value="${esc(s.qwen_reference_count || '2')}" class="inline-number" aria-label="Number of nearby shots' references to send">
          nearby shots' references
        </label>
      </div>
      <p class="field-help">Qwen 2511 is always shown the shot's own colour references for its other frames, so a new
      reference frame keeps the same colours. It takes at most two, and nearby shots' references fill any free slot.
      Each one's colours are also described in words (Qwen3-VL, cached per image): shown only as a picture, the scenery
      colours carried over but not the characters'. A still that still comes out with another frame's composition is
      coloured again with the described colours only.</p>
    `;
  }
  if (method === 'qwen21') {
    const describe = s.qwen21_describe !== 'false';
    return `
      ${qwen21LicenseWarning('colour references')}
      <div class="checks">
        <label>
          <input data-field="qwen21_describe" type="checkbox" ${describe ? 'checked' : ''}>
          Describe each still (Qwen3-VL, about 4 s each)
        </label>
        <label>
          <input data-field="qwen21_send_references" type="checkbox" ${s.qwen21_send_references !== 'false' ? 'checked' : ''} ${describe ? '' : 'disabled'}>
          Also send
          <input data-field="qwen21_reference_count" type="number" min="1" max="2" step="1" value="${esc(s.qwen21_reference_count || '2')}" class="inline-number" aria-label="Number of previous images to send" ${describe ? '' : 'disabled'}>
          previous images as references
        </label>
      </div>
      <p class="field-help">The description of each still (who is in frame, poses, framing, background) is what stops
      Qwen-Image-2.1 copying the reference shots instead of colouring its own frame, so references are only sent with it,
      at most two. A still whose composition still changes is coloured again without references.</p>
    `;
  }
  if (method !== 'openai') return '';
  const count = esc(s.previous_reference_count || '3');
  return `
    <div class="checks">
      <label>
        <input data-field="openai_send_references" type="checkbox" ${s.openai_send_references === 'true' ? 'checked' : ''}>
        Also send
        <input data-field="previous_reference_count" type="number" min="1" max="9" step="1" value="${count}" class="inline-number" aria-label="Number of previous images to send">
        previous images as references
      </label>
    </div>
  `;
}

function qwen21LicenseWarning(useLabel) {
  return `
    <div class="inline-warning">
      <strong>Qwen-Image-2.1 is licensed for research and evaluation only.</strong>
      Its Qwen Research License does not allow commercial use without a separate licence from Alibaba,
      and that includes ${esc(useLabel)} for a remaster you sell or monetise. Use Qwen 2511 for commercial
      work. The first run downloads about 17 GB of model files.
      <a href="https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE" target="_blank" rel="noopener">View licence</a>.
    </div>
  `;
}

function shotDetectionInputStatus(s) {
  const source = s.outpainted_video || '';
  if (!source) {
    return earlierStepHtml('shots', '<div class="inline-warning">Complete the previous step first, or choose source material on the Overview tab.</div>');
  }
  return `
    <div class="source-info">
      <div>
        <span>Input video</span>
        <strong>${esc(source)}</strong>
      </div>
    </div>
  `;
}

function workflowConceptBannerHtml(stageKey) {
  const text = stageKey === 'colour'
    ? 'Two-step colorization: 1. Reference Generation colors keyframe stills; 2. Colorization spreads those colors across all video frames.'
    : 'Two-step colorization: 1. Reference Generation colors keyframe stills per shot; 2. Colorization spreads those colors across all video frames.';
  return `<div class="inline-note">${esc(text)}</div>`;
}

function shotFieldOptions(stageKey, field, s = {}) {
  const key = field[0];
  const ctx = (typeof state !== 'undefined' && state && state.color_bible_context) || {};
  const g = settings('global');
  const resolvedDb = ctx.db_path || g.color_bible_db || 'manifests/color_bible.db';
  const resolvedFilm = ctx.film_id || g.color_bible_film_id || '';

  if (key === 'color_bible_db') {
    return { placeholder: `Auto: ${resolvedDb}${ctx.exists === false ? ' (not created yet)' : ''}` };
  }
  if (key === 'film_id') {
    return { placeholder: resolvedFilm ? `Auto: ${resolvedFilm}` : 'Auto (select or sync a film in Color Bible)' };
  }
  if (stageKey === 'colour' && key === 'masks_dir') {
    return { placeholder: 'Auto: intermediate/shot_masks' };
  }
  if (stageKey === 'colour' && key === 'image_segmenter') {
    const imgSeg = s.image_segmenter || 'birefnet';
    if (imgSeg === 'sam3_image' || imgSeg === 'sam31_image') {
      const guardOff = String(g.commercial_model_guard || 'true').toLowerCase() === 'false'
        || String(g.non_commercial_benchmark_override || 'false').toLowerCase() === 'true';
      return {
        note: guardOff
          ? 'Non-Commercial / Benchmark Only (Meta SAM License) — active via benchmark override; logged as non-commercial.'
          : 'Blocked by Commercial Model Guard (Meta SAM License — Non-Commercial / Benchmark Only).',
      };
    }
    return {};
  }
  if (stageKey === 'colour' && key === 'segmenter') {
    const seg = s.segmenter || 'sam21';
    if (seg === 'sam3' || seg === 'sam31') {
      const guardOff = String(g.commercial_model_guard || 'true').toLowerCase() === 'false'
        || String(g.non_commercial_benchmark_override || 'false').toLowerCase() === 'true';
      return {
        note: guardOff
          ? 'Non-Commercial / Benchmark Only (Meta SAM License) — active via benchmark override; logged as non-commercial.'
          : 'Blocked by Commercial Model Guard (Meta SAM License — non-commercial / benchmark-only).',
      };
    }
    return {};
  }
  if (stageKey === 'colour' && key === 'segmenter_text_prompts') {
    const seg = s.segmenter || 'sam21';
    if (['grounded_sam2', 'sam3', 'sam31'].includes(seg)) {
      return { placeholder: 'e.g. man in coat. red car.' };
    }
    return {
      disabled: true,
      note: 'Text prompts require Grounded-SAM-2, SAM 3, or SAM 3.1.',
    };
  }

  if (stageKey !== 'references') return {};

  const method = s.method || 'qwen';
  const runner = s.reference_runner || 'guided_only';

  if (key === 'reference_runner') {
    if (method === 'ddcolor') {
      return { disabled: true, note: 'Method is DDColor — always runs local DDColor only.' };
    }
    if (method === 'qwen21' || method === 'openai') {
      return { disabled: true, note: 'Always runs the selected Method directly. Auto DDColor + Qwen routing applies to Qwen 2511.' };
    }
    if (method === 'qwen' && runner === 'auto') {
      return { note: 'Auto: shots without Color Bible entities use fast local DDColor; matched shots use Qwen 2511.' };
    }
  }
  if (method === 'qwen' && runner === 'ddcolor_only' && ['compute', 'prompt', 'prompt_suffix'].includes(key)) {
    return { disabled: true, note: 'Bypassed while Reference runner is set to DDColor only.' };
  }
  if (method === 'openai' && key === 'confidence_threshold') {
    return { disabled: true, note: 'Not used by OpenAI Cloud reference generation.' };
  }
  return {};
}

function activeColorBibleBannerHtml(stageKey = 'references') {
  const ctx = (state && state.color_bible_context) || {};
  const g = settings('global');
  const stageCfg = settings(stageKey);
  const filmId = stageCfg.film_id || ctx.film_id || g.color_bible_film_id || '';
  const dbPath = stageCfg.color_bible_db || ctx.db_path || g.color_bible_db || 'manifests/color_bible.db';
  const sourceTag = stageCfg.film_id
    ? 'stage override'
    : ctx.film_id_source === 'auto_source'
      ? 'auto from source'
      : ctx.film_id_source === 'auto_single'
        ? 'auto from DB'
        : ctx.film_id_source === 'global'
          ? 'from Color Bible'
          : '';
  return `
    <div class="source-info" style="margin-bottom:8px;">
      <div>
        <span>Active Color Bible${sourceTag ? ` (${esc(sourceTag)})` : ''}</span>
        <strong>${filmId ? `${esc(filmId)} (${esc(dbPath)})` : `None selected (${esc(dbPath)}) — pick or sync a film in Color Bible`}</strong>
      </div>
      <div class="actions" style="margin:0;">
        <button type="button" class="compact-btn" onclick="openColorBibleForShot('${esc(filmId)}', null)">Open Color Bible</button>
      </div>
    </div>
  `;
}

const MODEL_TO_ENV_MAP = {
  florence2: 'transformers_seg',
  birefnet: 'transformers_seg',
  mask2former: 'transformers_seg',
  oneformer: 'transformers_seg',
  rf_detr_seg: 'transformers_seg',
  sam21: 'sam2_family',
  sam21_image: 'sam2_family',
  samurai: 'sam2_family',
  edgetam: 'sam2_family',
  evf_sam2: 'sam2_family',
  grounded_sam2: 'sam2_family',
  grounding_dino: 'sam2_family',
  ddcolor: 'ddcolor_env',
  cutie: 'vos_matting',
  videomama: 'noncommercial_research',
  sam3: 'noncommercial_research',
  sam3_image: 'noncommercial_research',
  sam31: 'noncommercial_research',
  sam31_image: 'noncommercial_research',
};

function modelEnvFor(modelId) {
  const norm = String(modelId || '').trim().toLowerCase().replace(/-/g, '_');
  return MODEL_TO_ENV_MAP[norm] || '';
}

function modelEnvStatusFor(modelIdOrEnv) {
  const envName = MODEL_TO_ENV_MAP[String(modelIdOrEnv || '').trim().toLowerCase().replace(/-/g, '_')] || String(modelIdOrEnv || '').trim();
  const envs = (typeof state !== 'undefined' && state && state.model_envs) || {};
  const info = envs[envName] || null;
  const g = settings('global');
  const commercialGuardOn = String(g.commercial_model_guard || 'true').toLowerCase() !== 'false'
    || String(g.non_commercial_benchmark_override || 'false').toLowerCase() !== 'true';
  const isNc = envName === 'noncommercial_research';
  const status = info ? String(info.status || 'missing') : 'missing';
  const ready = Boolean(info && (info.ready || status === 'ready'));
  const installing = Boolean(typeof state !== 'undefined' && state && state.running && String(state.running_stage || '').includes(`Install model env: ${envName}`));
  return {
    envName,
    status: installing ? 'installing' : status,
    ready,
    installing,
    isNonCommercial: isNc,
    policyBlocked: isNc && commercialGuardOn,
    torchFlavor: (info && info.torch_flavor) || '',
    error: (info && info.error) || '',
  };
}

function renderModelEnvInlinePillHtml(modelIdOrEnv) {
  const st = modelEnvStatusFor(modelIdOrEnv);
  if (!st.envName) return '';
  let pillClass = 'missing';
  let pillText = 'Not installed';
  if (st.installing) {
    pillClass = 'installing';
    pillText = `Installing (${st.envName})`;
  } else if (st.ready) {
    pillClass = 'ready';
    pillText = 'Ready (managed env)';
  } else if (st.status === 'error') {
    pillClass = 'error';
    pillText = 'Install error';
  }
  const btnDisabled = (typeof state !== 'undefined' && state && state.running) || st.installing || st.policyBlocked;
  const btnTitle = st.policyBlocked
    ? 'Blocked while Commercial Model Guard is ON. Disable Commercial Guard with benchmark override in Settings.'
    : `Install isolated environment '${st.envName}' under .cache/model_envs/${st.envName}`;
  const btnHtml = st.ready
    ? ''
    : `<button type="button" class="compact-btn" onclick="installModelEnv(${jsArg(st.envName)}, ${st.isNonCommercial ? 'true' : 'false'})" ${btnDisabled ? 'disabled' : ''} title="${esc(btnTitle)}">Install Environment</button>`;
  return `
    <span class="env-pill ${pillClass}" data-model-env="${esc(st.envName)}" title="Managed env: ${esc(st.envName)}">${esc(pillText)}</span>
    ${btnHtml}
  `;
}

function renderDdcolorEnvStatusHtml(s = {}) {
  const method = s.method || 'qwen';
  const runner = s.reference_runner || 'guided_only';
  if (method !== 'ddcolor' && runner === 'guided_only') return '';
  const st = modelEnvStatusFor('ddcolor');
  return `
    <div class="source-info" style="margin:8px 0;">
      <div>
        <span>DDColor Runtime (<code>${esc(st.envName)}</code>)</span>
        <strong>${st.ready ? `Ready (isolated Python env · ${esc(st.torchFlavor || 'cpu/cuda')})` : 'Using main .venv fallback or not installed yet'}</strong>
      </div>
      <div class="osi-masks-controls" style="margin:0;">
        ${renderModelEnvInlinePillHtml('ddcolor')}
      </div>
    </div>
    <div data-env-status="ddcolor_env" class="shot-empty"></div>
  `;
}

function segmenterShortLabel(segmenter) {
  const labels = {
    sam21: 'SAM 2.1',
    samurai: 'SAMURAI',
    edgetam: 'EdgeTAM',
    cutie: 'Cutie',
    grounded_sam2: 'Grounded-SAM-2',
    rf_detr_seg: 'RF-DETR-Seg',
    videomama: 'VideoMaMa (Benchmark Only)',
    sam3: 'SAM 3 (Benchmark Only)',
    sam31: 'SAM 3.1 (Benchmark Only)',
  };
  return labels[segmenter] || segmenter || 'SAM 2.1';
}

function segmenterPolicyFor(s = {}) {
  const seg = (s && s.segmenter) || 'sam21';
  const map = (typeof state !== 'undefined' && state && state.segmenter_policies) || {};
  if (map[seg]) return map[seg];
  if (['videomama', 'sam3', 'sam31'].includes(seg)) {
    const g = settings('global');
    const guardOff = String(g.commercial_model_guard || 'true').toLowerCase() === 'false'
      || String(g.non_commercial_benchmark_override || 'false').toLowerCase() === 'true';
    return {
      allowed: guardOff,
      reason: guardOff ? '' : seg === 'videomama'
        ? 'VideoMaMa code is CC BY-NC 4.0 (non-commercial / benchmark-only).'
        : `${seg} is governed by the Meta SAM License (non-commercial / benchmark-only).`,
    };
  }
  return (typeof state !== 'undefined' && state && state.sam2_policy) || { allowed: true, reason: '' };
}

function imageSegmenterCapabilities(name) {
  const seg = name || 'birefnet';
  const textCapable = ['evf_sam2', 'florence2', 'grounding_dino', 'sam3_image', 'sam31_image'].includes(seg);
  const classCapable = ['mask2former', 'oneformer', 'rf_detr_seg'].includes(seg);
  const nonCommercial = ['mask2former', 'sam3_image', 'sam31_image'].includes(seg);
  const labels = {
    evf_sam2: 'EVF-SAM-2',
    florence2: 'Florence-2',
    birefnet: 'BiRefNet',
    mask2former: 'Mask2Former',
    oneformer: 'OneFormer',
    grounding_dino: 'Grounding DINO',
    rf_detr_seg: 'RF-DETR-Seg',
    sam21_image: 'SAM 2.1 Still',
    sam3_image: 'SAM 3 Still',
    sam31_image: 'SAM 3.1 Still',
  };
  return {
    name: seg,
    label: labels[seg] || seg,
    textCapable,
    classCapable,
    nonCommercial,
  };
}

function imageSegmenterPolicyFor(s = {}) {
  const seg = (s && s.image_segmenter) || 'birefnet';
  const map = (typeof state !== 'undefined' && state && state.image_segmenter_policies) || {};
  if (map[seg]) return map[seg];
  if (['mask2former', 'sam3_image', 'sam31_image'].includes(seg)) {
    const g = settings('global');
    const guardOff = String(g.commercial_model_guard || 'true').toLowerCase() === 'false'
      || String(g.non_commercial_benchmark_override || 'false').toLowerCase() === 'true';
    return {
      allowed: guardOff,
      reason: guardOff ? '' : seg === 'mask2former'
        ? 'Mask2Former weights are CC BY-NC 4.0 (Non-Commercial / Benchmark Only).'
        : `${seg} is governed by the Meta SAM License (Non-Commercial / Benchmark Only).`,
    };
  }
  return { allowed: true, reason: '' };
}

function osiMaskStatusHtml(s) {
  if ((s.method || 'osi_masked_lab') !== 'osi_masked_lab') return '';
  const rows = (state && state.shot_views && state.shot_views.colour) || [];
  const totalCount = rows.length;
  const maskedCount = rows.filter(r => Boolean(r.has_masks)).length;
  const segmenter = s.segmenter || 'sam21';
  const segLabel = segmenterShortLabel(segmenter);
  const segPolicy = segmenterPolicyFor(s);
  const imgCaps = imageSegmenterCapabilities(s.image_segmenter || 'birefnet');
  const imgPolicy = imageSegmenterPolicyFor(s);
  const firstUnmasked = rows.find(r => !r.has_masks) || rows[0];
  const defaultIdx = firstUnmasked ? firstUnmasked.index : 0;

  let badgeClass = 'pending';
  let badgeText = 'No manifest shots';
  if (totalCount > 0) {
    if (maskedCount === totalCount) {
      badgeClass = 'approved';
      badgeText = `All masks ready (${maskedCount}/${totalCount})`;
    } else if (maskedCount > 0) {
      badgeClass = 'warn';
      badgeText = `Partial masks (${maskedCount}/${totalCount})`;
    } else {
      badgeText = `No .masks.npz yet (0/${totalCount} — optical flow fallback)`;
    }
  }

  const optionsHtml = rows.map(r => {
    const label = `Shot ${r.index + 1} (${r.has_masks ? 'masks ready' : 'unmasked'})`;
    return `<option value="${r.index}"${r.index === defaultIdx ? ' selected' : ''}>${esc(label)}</option>`;
  }).join('');

  const imgBtnDisabled = state.running || !totalCount || !imgPolicy.allowed;
  const btnDisabled = state.running || !totalCount || !segPolicy.allowed;
  const btnTitle = !segPolicy.allowed
    ? String(segPolicy.reason || 'Blocked by Commercial Model Guard')
    : (!totalCount ? 'Run Shot Detection first' : `Generate ${segLabel} .masks.npz archive for the selected shot`);
  const isNonCommercial = ['videomama', 'sam3', 'sam31'].includes(segmenter);
  const lastSeedMask = (typeof keyframeSegState !== 'undefined' && keyframeSegState.lastMaskPath) || '';

  return `
    <div class="osi-masks-box seg-two-step">
      <div class="seg-section">
        <div class="osi-masks-header">
          <div>
            <span class="seg-section-badge">Step 1 · Keyframe Still</span>
          <span class="osi-masks-title">Keyframe Image Segmenter (${esc(imgCaps.label)})</span>
          ${imgCaps.nonCommercial ? '<span class="seg-nc-badge">Non-Commercial</span>' : '<span class="approval-badge approved">OSI Commercial-Safe</span>'}
          ${renderModelEnvInlinePillHtml(s.image_segmenter || 'birefnet')}
        </div>
          <div class="osi-masks-controls">
            ${(imgCaps.textCapable || imgCaps.classCapable) ? `<input id="osiKeyframeSegInput" type="text" placeholder="${imgCaps.classCapable ? 'Scene classes (e.g. person, coat, sky)' : 'Text prompt (e.g. man in coat)'}" style="min-width:190px;padding:4px 8px;font-size:12px;">` : ''}
            <button type="button" class="compact-btn" onclick="segmentSelectedShotKeyframe()" ${imgBtnDisabled ? 'disabled' : ''}>Segment Reference Still</button>
            ${lastSeedMask ? `<button type="button" class="compact-btn" onclick="useKeyframeMaskInColorBible()">Use Mask in Color Bible</button>` : ''}
          </div>
        </div>
        ${!imgPolicy.allowed ? `<div class="inline-warning" style="margin-top:6px;">${esc(imgPolicy.reason || `${imgCaps.label} is blocked by Commercial Model Guard.`)}</div>` : ''}
        <div id="osiKeyframeSegStatus" class="shot-empty">${lastSeedMask ? `Keyframe seed mask ready: ${esc(lastSeedMask)}` : ''}</div>
      </div>

      <div class="seg-section">
        <div class="osi-masks-header">
          <div>
            <span class="seg-section-badge">Step 2 · Video Tracking</span>
            <span class="osi-masks-title">Video Mask Tracker (${esc(segLabel)})</span>
            <span class="approval-badge ${badgeClass}">${esc(badgeText)}</span>
            ${isNonCommercial ? '<span class="seg-nc-badge">Non-Commercial</span>' : ''}
            ${renderModelEnvInlinePillHtml(segmenter)}
          </div>
          <div class="osi-masks-controls">
            ${totalCount ? `<select id="osiSam2ShotSelect" aria-label="Select shot for mask tracking">${optionsHtml}</select>` : ''}
            <button type="button" class="compact-btn" onclick="trackSelectedOsiShotMasks()" ${btnDisabled ? 'disabled' : ''} title="${esc(btnTitle)}">Track Shot Masks (${esc(segLabel)})</button>
          </div>
        </div>
        <div class="shot-empty" id="osiVideoSeedMaskLabel">${lastSeedMask ? `Seed mask queued for Video Mask Tracker: ${esc(lastSeedMask)}` : 'Tracks keyframe seed masks or spatial/text prompts shot-wide into compressed .masks.npz.'}</div>
        ${!segPolicy.allowed ? `<div class="inline-warning" style="margin-top:6px;">${esc(segPolicy.reason || `${segLabel} is blocked by Commercial Model Guard.`)}</div>` : ''}
        ${(segPolicy.allowed && isNonCommercial) ? '<div class="inline-warning" style="margin-top:6px;">Non-Commercial / Benchmark Only mode active (Meta SAM License) — logged in compliance_report.json.</div>' : ''}
        <div id="osiSam2Status" class="shot-empty"></div>
      </div>
    </div>
  `;
}

function colourQcSummaryHtml() {
  const rows = (state && state.shot_views && state.shot_views.colour) || [];
  let passCount = 0;
  let warnCount = 0;
  let failCount = 0;
  for (const r of rows) {
    const st = String(r.qc_status || '').toLowerCase();
    if (st === 'pass') passCount++;
    else if (st === 'warn') warnCount++;
    else if (st === 'fail') failCount++;
  }
  const hasFailures = failCount + warnCount > 0;
  if (!rows.some(row => row.colorized_video || row.qc_status) && !state.existing_outputs?.colour?.length) return '';
  return `
    <div class="colour-check">
      <strong>Colour check</strong>
      <p>${passCount || hasFailures ? `${passCount} fine · ${warnCount} worth a look · ${failCount} wrong` : 'Not run yet'}</p>
      <div class="actions">
        <button type="button" class="compact-btn" onclick="runColorQc()" ${state.running || !rows.length ? 'disabled' : ''}>Check the colours</button>
        <button type="button" class="compact-btn" onclick="fixMarkedShots()" title="Adds a coloured still where each marked shot goes wrong, then colours these shots again" ${state.running || !hasFailures ? 'disabled' : ''}>Fix marked shots</button>
      </div>
    </div>
  `;
}

function colorizationMethodWarning(s) {
  const method = s.method || 'osi_masked_lab';
  if (method === 'osi_masked_lab') {
    return '<div class="inline-note">OSI Masked LAB propagates shot reference chromaticity bidirectionally using Apache-2.0 DIS optical flow, strict L* luminance preservation, and optional SAM 2.1 + Color Bible anchors. Runs locally without ComfyUI.</div>';
  }
  if (method === 'openai') {
    return '<div class="inline-warning">OpenAI Cloud makes one paid image-edit request per video frame. Completed frames are cached for safe resume. The existing colour is retained as evidence, unlike the compulsory grayscale input used by Deep Exemplar and ColorMNet.</div>';
  }
  if (method === 'ltx') {
    return '<div class="inline-warning">LTX Colorizer redraws each shot with Lightricks\' LTX-2.3 Colorization IC-LoRA (LTX-2 Community License), guided by the shot\'s colour reference at its frame. Unlike Deep Exemplar and ColorMNet it can change brightness, so a white garment can turn red: raise <b>Luminance from colour layer</b> in Recomposition to keep that. Roughly 1-2 minutes per 5-second chunk on a 24 GB GPU.</div>';
  }
  if (method === 'cmnet2') {
    return '<div class="inline-warning">CMNET2 preloads every approved reference frame for each shot into permanent memory. It inherits ColorMNet\'s non-commercial CC BY-NC-SA 4.0 terms.</div>';
  }
  if (!['colormnet', 'both'].includes(method)) return '';
  return '<div class="inline-warning">ColorMNet uses Reference 1 only. Its custom node reports a CC BY-NC-SA 4.0 license; use it only for non-commercial work unless you have separate rights.</div>';
}

function shotCards(mode) {
  const view = state.shot_views || {};
  const rows = view[mode] || [];
  const manifest = view[mode + '_manifest'] || '';

  if (!rows.length) {
    const empty = '<p class="shot-empty">No shot manifest yet. Run Shot Detection first.</p>';
    return mode === 'shots' ? empty : earlierStepHtml(mode, empty);
  }

  const listed = shotAttentionOnly && mode !== 'shots' ? rows.filter(row => shotNeedsAttention(mode, row)) : rows;
  const last = Math.max(0, Math.ceil(listed.length / SHOTS_PER_PAGE) - 1);
  shotPage = Math.min(shotPage, last);
  const page = listed.slice(shotPage * SHOTS_PER_PAGE, (shotPage + 1) * SHOTS_PER_PAGE);
  return `
    ${shotPagerHtml(mode, rows, listed, last)}
    <div class="shot-list">${page.map(row => shotListEntry(mode, manifest, row)).join('')}</div>
    ${last ? shotPagerHtml(mode, rows, listed, last, false) : ''}
  `;
}

// A feature film has a thousand shots; one page of them stays quick to draw and to scroll.
const SHOTS_PER_PAGE = 30;
let shotPage = 0;
let shotAttentionOnly = false;

function shotNeedsAttention(mode, row) {
  if (String(row.enabled || 'true').toLowerCase() === 'false') return false;
  const missing = !row.color_reference || !row.color_reference_mtime;
  return missing || (mode === 'colour' && ['warn', 'fail'].includes(String(row.qc_status || '').toLowerCase()));
}

function shotPagerHtml(mode, rows, listed, last, withTools = true) {
  const attention = mode === 'shots' ? 0 : rows.filter(row => shotNeedsAttention(mode, row)).length;
  if (rows.length <= SHOTS_PER_PAGE && !attention && !shotAttentionOnly) return '';
  const first = shotPage * SHOTS_PER_PAGE;
  return `
    <div class="shot-pager">
      ${last ? `
        <button type="button" onclick="showShotPage(${shotPage - 1})" ${shotPage ? '' : 'disabled'}>Previous</button>
        <span>${first + 1} to ${Math.min(listed.length, first + SHOTS_PER_PAGE)} of ${listed.length}</span>
        <button type="button" onclick="showShotPage(${shotPage + 1})" ${shotPage < last ? '' : 'disabled'}>Next</button>` : ''}
      ${withTools && last ? `<label>Go to shot <input type="number" min="1" max="${rows.length}" onchange="goToShot(Number(this.value))"></label>` : ''}
      ${withTools && mode !== 'shots' && (attention || shotAttentionOnly) ? `<label><input type="checkbox" ${shotAttentionOnly ? 'checked' : ''} onchange="shotAttentionOnly=this.checked;showShotPage(0)">Only shots that need attention (${attention})</label>` : ''}
      ${listed.length ? '' : '<span>None.</span>'}
    </div>
  `;
}

function showShotPage(page) {
  shotPage = Math.max(0, page);
  const list = document.getElementById('shotCards');
  if (!list) return;
  list.innerHTML = shotCards(active);
  list.closest('section').scrollIntoView({ block: 'start' });
  if (active === 'shots') paintAllShotThumbs((state.shot_views || {}).shots_manifest || '');
  if (active === 'references') wireReferenceTimeControls();
}

function goToShot(number) {
  if (!Number.isInteger(number) || number < 1) return;
  shotAttentionOnly = false;
  showShotPage(Math.floor((number - 1) / SHOTS_PER_PAGE));
  document.querySelector(`[data-shot-card-index="${number - 1}"]`)?.scrollIntoView({ block: 'center' });
}

function shotListEntry(mode, manifest, row) {
  return shotCard(mode, manifest, row) + shotTransitionControl(mode, manifest, row);
}

function shotCard(mode, manifest, row) {
  const context = shotCardContext(mode, manifest, row);

  if (mode === 'shots') return shotBoundaryCard(context);
  if (mode === 'colour') return colourSegmentCard(context);
  return referenceCard(context);
}

function shotCardContext(mode, manifest, row) {
  const idx = row.index;
  const src = row.source_reference || '';
  const col = row.color_reference || '';
  const srcReady = src && row.source_reference_mtime;
  const colReady = col && row.color_reference_mtime;

  return {
    mode,
    manifest,
    row,
    idx,
    enabled: String(row.enabled || 'true').toLowerCase() !== 'false',
    sourceUrl: srcReady ? media(src) + '&t=' + (row.source_reference_mtime || 0) : '',
    colorUrl: colReady ? media(col) + '&t=' + (row.color_reference_mtime || 0) : '',
    sourceReady: srcReady,
    colorReady: colReady,
  };
}

function shotSummary({ manifest, row, idx, enabled }, extra = '') {
  return `
    <div>
      <div class="shot-number">Shot ${idx + 1}</div>
      <div class="shot-time">${esc(row.start_label)} to ${esc(row.end_label)}</div>
      <label>
        <input type="checkbox" ${enabled ? 'checked' : ''} onchange="saveShotEnabled('${esc(manifest)}',${idx},this.checked)">
        Use shot
      </label>
      ${extra}
    </div>
  `;
}

function shotBoundaryCard(context) {
  const { manifest, row, idx } = context;
  const mergeButton = row.can_merge_next
    ? `<button type="button" onclick="mergeShot(${jsArg(manifest)},${idx},this)">Merge Next</button>`
    : '';
  return `
    <article class="shot-card" data-shot-card-mode="shots" data-shot-card-index="${idx}">
      ${shotSummary(context, `<div class="shot-tools">${mergeButton}</div>`)}
      ${boundaryFrameCard(context, 'start')}
      ${splitFrameCard(context)}
      ${boundaryFrameCard(context, 'end')}
    </article>
  `;
}

/* The picture in the middle, or the one that the slider shows: there the shot is split. */
function splitFrameCard({ manifest, row, idx }) {
  const { start, middle, end } = shotThumbFrames(row);
  const picture = scrubThumbHtml(`shotMiddleImg_${idx}`, middle, row.middle_preview);
  if (!row.can_split) return `<div><label>Middle</label>${picture}</div>`;
  return `
    <div>
      <label id="shotSplitLabel_${idx}">In between: frame ${middle}</label>
      ${picture}
      <input
        id="shotSplitRange_${idx}"
        type="range"
        min="${start + 1}"
        max="${end}"
        step="1"
        value="${Math.max(start + 1, middle)}"
        aria-labelledby="shotSplitLabel_${idx}"
        data-fps="${Math.max(1, Number(row.fps || 24))}"
        oninput="updateShotSplitPreview('${esc(manifest)}',${idx},this.value,this.dataset)"
      >
      <div class="shot-tools">
        <button type="button" onclick="splitShot(${jsArg(manifest)},${idx},this)">Split at this picture</button>
      </div>
    </div>
  `;
}

function shotTransitionControl(mode, manifest, row) {
  if (mode !== 'shots' || !row.can_fade_next) return '';
  const checked = String(row.fade_to_next || '').toLowerCase() === 'true';
  const value = row.crossfade_seconds || '1.0';
  return `
    <div class="shot-transition" data-shot-transition-mode="${mode}" data-shot-transition-index="${row.index}">
      <span>Between shot ${row.index + 1} and ${row.index + 2}</span>
      <label>
        <input
          type="checkbox"
          id="fade_${row.index}"
          ${checked ? 'checked' : ''}
          onchange="saveShotFade('${esc(manifest)}',${row.index},this.checked,document.getElementById('crossfade_${row.index}').value)"
        >
        Fading transition
      </label>
      <label class="compact-field" ${checked ? '' : 'hidden'}>
        Crossfade seconds
        <input
          id="crossfade_${row.index}"
          type="number"
          min="0.041"
          step="0.041"
          value="${esc(value)}"
          onchange="saveShotFade('${esc(manifest)}',${row.index},document.getElementById('fade_${row.index}')?.checked ?? ${checked},this.value)"
        >
      </label>
    </div>
  `;
}

function boundaryGeometry(row, edge) {
  const isStart = edge === 'start';
  const frame = isStart ? Number(row.start_frame || 0) : Number(row.end_boundary_frame || (Number(row.end_frame || 0) + 1));
  return {
    frame,
    displayFrame: isStart ? frame : Math.max(0, frame - 1),
    min: isStart ? Math.max(0, Number(row.previous_start_frame ?? (Number(row.start_frame || 0) - 1)) + 1) : Number(row.start_frame || 0) + 1,
    max: isStart ? Number(row.end_boundary_frame || (Number(row.end_frame || 0) + 1)) - 1 : Number(row.next_end_boundary_frame ?? (frame + 1)) - 1,
    label: isStart ? 'Start' : 'End',
  };
}

function boundaryFrameCard({ manifest, row, idx }, edge) {
  const isStart = edge === 'start';
  const { frame, displayFrame, min, max, label } = boundaryGeometry(row, edge);
  const preview = isStart ? row.start_preview : row.end_preview;
  const disabled = isStart && idx === 0 ? 'disabled' : '';
  const fps = Math.max(1, Number(row.fps || 24));
  const imgId = `shotBoundaryImg_${edge}_${idx}`;
  const labelId = `shotBoundaryLabel_${edge}_${idx}`;
  const previewOffsetFrames = isStart ? 0 : -1;

  return `
    <div>
      <label id="${labelId}">${label} frame ${displayFrame}</label>
      ${scrubThumbHtml(imgId, displayFrame, preview)}
      <input
        id="shotBoundaryRange_${edge}_${idx}"
        type="range"
        min="${min}"
        max="${max}"
        step="1"
        value="${frame}"
        ${disabled}
        data-edge="${edge}"
        data-fps="${fps}"
        data-preview-offset-frames="${previewOffsetFrames}"
        oninput="updateShotBoundaryPreview('${esc(manifest)}',${idx},this.value,'${imgId}','${labelId}',this.dataset)"
        onchange="setShotBoundary('${esc(manifest)}',${idx},'${edge}',this.value)"
      >
      <div class="shot-tools">
        <button type="button" ${disabled} onclick="nudgeShotBoundary('${esc(manifest)}',${idx},'${edge}',-1)">-1 frame</button>
        <button type="button" ${disabled} onclick="nudgeShotBoundary('${esc(manifest)}',${idx},'${edge}',1)">+1 frame</button>
      </div>
    </div>
  `;
}

function colourSegmentCard(context) {
  const { row, idx, enabled, colorReady, colorUrl } = context;
  const start = Math.max(0, Number(row.start) || 0).toFixed(3);
  const end = Math.max(0, Number(row.end) || 0).toFixed(3);
  const expectedVideos = (state.expected_outputs && state.expected_outputs.colour) || [];
  const candidateVideos = [
    row.colorized_video,
    settings('recomp').colorized_video,
    ...expectedVideos,
  ].filter(Boolean);
  const colourVideo = candidateVideos.find(path => outputExists('colour', path)) || '';
  const method = settings('colour').method || 'osi_masked_lab';
  const status = !enabled ? 'Switched off' : colorReady ? '' : 'No coloured still yet';
  const hasMasks = Boolean(row.has_masks);
  const qcStatus = String(row.qc_status || '').trim().toLowerCase();
  const qcBadge = qcStatus
    ? `<span class="approval-badge ${esc(qcStatus)}">${{ pass: 'Colours fine', warn: 'Worth a look', fail: 'Colours wrong', approved: 'Approved' }[qcStatus] || 'Check the still'}</span>`
    : '';
  const fps = Number(row.fps || 24) || 24;
  const qcNote = row.qc_note && qcStatus !== 'pass'
    ? `<p class="shot-time">${esc(row.qc_note)}${row.qc_frame ? ` <span>At ${formatSeconds(Number(row.qc_frame) / fps)}.</span>` : ''}</p>` : '';
  const maskBadge = hasMasks
    ? `<span class="approval-badge approved">Masks ready</span>`
    : '<span class="shot-time expert-only">No Color Bible object</span>';
  const colourCfg = settings('colour');
  const segmenter = colourCfg.segmenter || 'sam21';
  const segLabel = segmenterShortLabel(segmenter);
  const segPolicy = segmenterPolicyFor(colourCfg);
  const maskActionHtml = method === 'osi_masked_lab'
    ? `
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:6px;">
          ${maskBadge}
          ${qcBadge}
          <button type="button" class="compact-btn expert-only" onclick="trackShotMasksSam2(${idx}, '${esc(row.shot_id || '')}')" ${state.running || !segPolicy.allowed ? 'disabled' : ''} title="${esc(segPolicy.allowed ? `Track ${segLabel} masks for this shot` : segPolicy.reason)}">Track Shot Masks (${esc(segLabel)})</button>
        </div>
        ${qcNote}
      `
    : (qcBadge ? `<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:6px;">${qcBadge}</div>${qcNote}` : '');

  return `
    <article class="shot-card" data-shot-card-mode="colour" data-shot-card-index="${idx}">
      ${shotSummary(context, `${status ? `<p class="shot-empty">${status}</p>` : ''}`)}
      <div>
        <label>Color reference</label>
        ${colorReady ? `<img src="${colorUrl}" alt="">` : missingImage('Image not present')}
      </div>
      <div>
        <label>Colorized shot video</label>
        ${colourVideo ? `<video src="${mediaClip(colourVideo, start, end, 'colour_' + idx)}" controls preload="metadata"></video>` : missingImage('Not coloured yet')}
      </div>
      <div>
        <label>Colour check</label>
        ${maskActionHtml}
      </div>
      ${method === 'ltx' ? ltxShotControlsHtml(context.manifest, row) : ''}
    </article>
  `;
}

// A shot's own LTX Colorizer strength, and each reference frame's own guide strength. A blank
// value follows the Colour tab's setting.
function ltxShotControlsHtml(manifest, row) {
  const s = settings('colour');
  const own = value => String(value ?? '').trim() !== '';
  const globalLora = Number(s.ltx_lora_strength || 1);
  const globalReference = Number(s.ltx_reference_strength || 1);
  const idx = row.index;
  const control = (id, label, value, min, max, inherited, inheritNote, onchange, resetLabel, onreset) => `
    <div class="ltx-strength-control">
      <label for="${id}">${label} <output>${value.toFixed(2)}</output></label>
      <input id="${id}" type="range" min="${min}" max="${max}" step="0.05" value="${value}"
        oninput="this.previousElementSibling.querySelector('output').value=Number(this.value).toFixed(2)"
        onchange="${onchange}">
      <div class="upscale-shot-actions">
        <small>${inherited ? inheritNote : 'Set here'}</small>
        <button type="button" onclick="${onreset}" ${inherited ? 'disabled' : ''}>${resetLabel}</button>
      </div>
    </div>`;
  const references = (row.reference_items || []).map(item => {
    const ri = Number(item.reference_index || 0);
    const inherited = !own(item.guide_strength);
    const value = inherited ? globalReference : Number(item.guide_strength);
    return control(
      `ltxRefStrength_${idx}_${ri}`, `Reference ${ri + 1} (frame ${esc(item.selected_frame)})`, value, 0, 1, inherited,
      `Using the ${globalReference.toFixed(2)} default`,
      `saveReferenceLtxStrength(${jsArg(manifest)},${idx},${ri},this.value)`,
      'Use Default', `saveReferenceLtxStrength(${jsArg(manifest)},${idx},${ri},'')`,
    );
  }).join('');
  return `
    <div class="ltx-shot-controls">
      <label>LTX Colorizer for this shot</label>
      ${control(`ltxLora_${idx}`, 'Colorizer strength', own(row.ltx_lora_strength) ? Number(row.ltx_lora_strength) : globalLora, 0, 1.5,
        !own(row.ltx_lora_strength), `Using the ${globalLora.toFixed(2)} default`,
        `saveShotLtxStrength(${jsArg(manifest)},${idx},'ltx_lora_strength',this.value)`,
        'Use Default', `saveShotLtxStrength(${jsArg(manifest)},${idx},'ltx_lora_strength','')`)}
      ${references ? `<label>Reference frame strength</label>${references}` : ''}
    </div>`;
}

function colorizationLabel(method) {
  if (method === 'osi_masked_lab') return 'OSI Masked LAB';
  if (method === 'openai') return 'OpenAI Cloud';
  if (method === 'cmnet2') return 'CMNET2';
  if (method === 'ltx') return 'LTX Colorizer';
  if (method === 'colormnet') return 'ColorMNet';
  if (method === 'both') return 'Deep Exemplar and ColorMNet';
  return 'Deep Exemplar';
}

function colorBibleChips(entities) {
  if (!entities || !entities.length) return '';
  const chips = entities.map(item => {
    const asgn = (item && item.assignment) ? item.assignment : item;
    const entity = (item && item.entity) ? item.entity : {};
    const variant = (item && item.variant) ? item.variant : {};
    const name = entity.name || item.name || item.entity_name || item.entity_id || asgn.entity_id || 'Entity';
    const variantId = variant.variant_name || variant.name || variant.variant_id || item.variant_id || asgn.variant_id || '';
    const rawConf = (asgn && asgn.confidence !== undefined) ? asgn.confidence : item.confidence;
    const confStr = (rawConf !== undefined && rawConf !== null && rawConf !== '') ? ` (${Number(rawConf).toFixed(2)})` : '';
    const status = (asgn && asgn.approval_status) || item.approval_status || '';
    const variantPart = variantId ? ` [${esc(variantId)}]` : '';
    const statusPart = status ? ` · <span class="approval-badge ${esc(status.toLowerCase())}" style="font-size:0.75em;padding:1px 5px;">${esc(status)}</span>` : '';
    return `<span class="chip cb-chip" style="display:inline-flex;align-items:center;gap:4px;padding:2px 8px;margin:2px 4px 2px 0;background:#2c2c2c;border:1px solid #454545;border-radius:12px;font-size:0.82em;color:#ededed;"><strong>${esc(name)}</strong>${variantPart}${confStr}${statusPart}</span>`;
  }).join('');
  return `<div class="color-bible-chips-list" style="margin:6px 0;"><strong>Color Bible:</strong> <div style="display:inline-flex;flex-wrap:wrap;gap:4px;vertical-align:middle;margin-left:4px;">${chips}</div></div>`;
}

function referenceCard(context) {
  const { manifest, row, idx } = context;
  const items = row.reference_items || [];
  const coloured = items.filter(item => item.color_reference && item.color_reference_mtime).length;
  const primaryTime = Number(row.selected_time || row.start || 0);
  const primaryFrame = Number(row.selected_frame || row.start_frame || 0);

  const needsReview = Boolean(row.needs_review && String(row.needs_review).toLowerCase() !== 'false');
  const reviewBadge = needsReview
    ? `<span class="badge badge-warn" style="background:#ffd27d;color:#161616;padding:2px 8px;border-radius:4px;font-size:0.85em;font-weight:600;">Needs Review</span>`
    : '';
  const reviewReasonsHtml = (needsReview && row.review_reasons && row.review_reasons.length)
    ? `<div class="inline-warning" style="margin:8px 0;"><strong>Review needed:</strong><ul style="margin:4px 0 0 16px;padding:0;">${row.review_reasons.map(r => `<li>${esc(r)}</li>`).join('')}</ul></div>`
    : '';
  const hasEntities = Boolean(row.color_bible_entities && row.color_bible_entities.length);
  const entitiesChipsHtml = hasEntities ? colorBibleChips(row.color_bible_entities) : '';
  const colorBibleBtn = (needsReview || hasEntities)
    ? `<button type="button" class="compact-btn" onclick="openColorBibleForShot('${esc(row.color_bible_film_id || '')}', ${idx})">Review in Color Bible &rarr;</button>`
    : '';

  const reviewSection = (needsReview || hasEntities)
    ? `
        <div class="reference-review-panel" style="margin-bottom:12px;padding:8px 12px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);border-radius:6px;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            ${reviewBadge}
            ${colorBibleBtn}
          </div>
          ${reviewReasonsHtml}
          ${entitiesChipsHtml}
        </div>
      `
    : '';

  return `
    <article class="shot-card reference-shot-card" data-shot-card-mode="references" data-shot-card-index="${idx}">
      ${shotSummary(context, `<p class="shot-empty">${coloured ? `${coloured} reference frame${coloured === 1 ? '' : 's'}` : 'No coloured still yet'}</p>`)}
      <div class="reference-shot-workspace">
        ${reviewSection}
        <div class="reference-use-note expert-only">
          <strong>Reference frames</strong>
          <span>OSI Masked LAB uses all shot reference keyframes bidirectionally (local, commercial-safe). CMNET2 and OpenAI Cloud also use every reference frame; ColorMNet and Deep Exemplar use Reference 1 only.</span>
        </div>
        <div class="reference-anchor-grid">
          ${items.map(item => referenceAnchorCard(manifest, row, idx, item)).join('')}
        </div>
        <div class="shot-tools reference-add-row">
          <button type="button" onclick="addReferenceAtCurrentFrame('${esc(manifest)}',${idx},${primaryTime},${primaryFrame})">+ Add Reference</button>
          <span class="shot-time">Add a reference, then scrub its frame slider and press Use Frame.</span>
        </div>
        ${referenceRunHtml(context)}
      </div>
    </article>
  `;
}

function referenceAnchorCard(manifest, row, idx, item) {
  const takesPrompt = (settings('references').method || 'qwen') !== 'ddcolor';
  const referenceIndex = Number(item.reference_index || 0);
  const sourceReady = item.source_reference && item.source_reference_mtime;
  const colorReady = item.color_reference && item.color_reference_mtime;
  const sourceUrl = sourceReady ? media(item.source_reference) + '&t=' + item.source_reference_mtime : '';
  const colorUrl = colorReady ? media(item.color_reference) + '&t=' + item.color_reference_mtime : '';
  const fps = Math.max(1, Number(row.fps || 24));
  const frame = Math.max(Number(row.start_frame || 0), Math.min(Number(row.end_frame || 0), Number(item.selected_frame || row.start_frame || 0)));
  const slider = `referenceSlider_${idx}_${referenceIndex}`;
  const label = `referenceLabel_${idx}_${referenceIndex}`;
  const image = `referenceImage_${idx}_${referenceIndex}`;
  const regenerating = state.running_reference
    && state.running_reference.index === idx
    && state.running_reference.manifest === manifest;
  return `
    <section class="reference-anchor-card">
      <div class="reference-anchor-heading">
        <strong>Reference ${referenceIndex + 1}</strong>
        <span class="shot-time" id="${label}">Frame ${frame} · ${esc(item.selected_label || '')}</span>
      </div>
      <div class="reference-anchor-images">
        <div>
          <label>Source frame</label>
          ${sourceReady ? `<div class="thumb-wrap"><img id="${image}" src="${sourceUrl}" alt="B&W keyframe" onclick="openImageModal(this.src,${jsArg('B&W keyframe')})"><button class="icon-button" type="button" title="Save source frame" onclick="exportMedia('${esc(item.source_reference)}')">${ICON_SAVE}</button></div>` : `<img id="${image}" alt="Scrub to preview this source frame">`}
        </div>
        <div>
          <label>Colour reference</label>
          ${colorReady ? colorReferenceThumb(manifest, idx, colorUrl, item, referenceIndex) : missingImage('Colour reference missing')}
        </div>
      </div>
      <label>Reference frame</label>
      <input
        id="${slider}"
        type="range"
        min="${Number(row.start_frame || 0)}"
        max="${Number(row.end_frame || 0)}"
        step="1"
        value="${frame}"
        data-reference-anchor-slider="true"
        data-shot-index="${idx}"
        data-reference-index="${referenceIndex}"
        data-fps="${fps}"
        oninput="this.dataset.referenceTimeDirty='true';updateReferenceAnchorPreview('${esc(manifest)}',${idx},${referenceIndex},this.value,'${image}','${label}',${fps})"
      >
      <label ${takesPrompt ? '' : 'hidden'}>Prompt</label>
      <textarea ${takesPrompt ? '' : 'hidden'} data-reference-prompt="${idx}_${referenceIndex}" onblur="saveShotPrompt('${esc(manifest)}',${idx},this.value,${referenceIndex})" placeholder="Optional extra direction for this reference frame">${esc(item.prompt || '')}</textarea>
      <div class="shot-tools">
        <button type="button" onclick="useReferenceAnchorFrame('${esc(manifest)}',${idx},${referenceIndex},document.getElementById('${slider}').value,${fps})">Use Frame</button>
        <button type="button" onclick="chooseCustomReference('${esc(manifest)}',${idx},${referenceIndex})">Use Custom Image</button>
        <button type="button" onclick="regenerateReference('${esc(manifest)}',${idx},${referenceIndex})" ${state.running ? 'disabled' : ''}>${regenerating ? 'Generating...' : 'Generate Reference'}</button>
        ${colorReady || referenceIndex > 0 ? `<details class="more-tools"><summary>More</summary><div>
        ${colorReady ? `<button type="button" title="Every other still that shows the same place or person takes over these colours. Revert in the editor of a still takes it back." onclick="leadOtherStills('${esc(manifest)}',${idx},${referenceIndex})" ${state.running ? 'disabled' : ''}>Use these colours in matching shots</button>` : ''}
        ${colorReady ? `<button type="button" onclick="deleteReference('${esc(manifest)}',${idx},${referenceIndex})">Delete Colour</button>` : ''}
        ${referenceIndex > 0 ? `<button type="button" class="danger" onclick="removeAdditionalReference('${esc(manifest)}',${idx},${referenceIndex})">Remove Reference</button>` : ''}
        </div></details>` : ''}
      </div>
    </section>
  `;
}

function refreshShotRows(mode, indices) {
  const view = state.shot_views || {};
  const rows = view[mode] || [];
  const manifest = view[mode + '_manifest'] || '';
  const unique = [...new Set(indices)]
    .filter(index => Number.isInteger(index) && index >= 0 && index < rows.length)
    .sort((a, b) => a - b);

  for (const index of unique) {
    const row = rows[index];
    const card = document.querySelector(`[data-shot-card-mode="${mode}"][data-shot-card-index="${index}"]`);
    if (card) {
      card.outerHTML = shotCard(mode, manifest, row);
      if (mode === 'shots') paintShotRowThumbs(manifest, row);
    }

    const transition = document.querySelector(`[data-shot-transition-mode="${mode}"][data-shot-transition-index="${index}"]`);
    const transitionHtml = shotTransitionControl(mode, manifest, row);
    if (transition && transitionHtml) {
      transition.outerHTML = transitionHtml;
    } else if (transition) {
      transition.remove();
    } else if (transitionHtml) {
      const updatedCard = document.querySelector(`[data-shot-card-mode="${mode}"][data-shot-card-index="${index}"]`);
      if (updatedCard) updatedCard.insertAdjacentHTML('afterend', transitionHtml);
    }
  }

  if (mode === 'references') wireReferenceTimeControls();
}

// Update a shot card's boundaries without replacing its DOM, so a slider the user is
// dragging (or has focused) survives a save of a neighbouring edge.
function patchShotBoundaryCard(manifest, row) {
  const card = document.querySelector(`[data-shot-card-mode="shots"][data-shot-card-index="${row.index}"]`);
  if (!card) return false;
  const time = card.querySelector('.shot-time');
  if (time) time.textContent = `${row.start_label} to ${row.end_label}`;
  const frames = shotThumbFrames(row);
  for (const edge of ['start', 'end']) {
    const geometry = boundaryGeometry(row, edge);
    const input = document.getElementById(`shotBoundaryRange_${edge}_${row.index}`);
    if (input) {
      input.min = String(geometry.min);
      input.max = String(geometry.max);
    }
    if (input && shotPointerDown && document.activeElement === input) continue;
    if (input) input.value = String(geometry.frame);
    const label = document.getElementById(`shotBoundaryLabel_${edge}_${row.index}`);
    if (label) label.textContent = `${geometry.label} frame ${geometry.displayFrame}`;
    paintShotThumb(manifest, `shotBoundaryImg_${edge}_${row.index}`, frames[edge], row[edge + '_preview']);
  }
  const split = document.getElementById(`shotSplitRange_${row.index}`);
  if (split) {
    split.min = String(frames.start + 1);
    split.max = String(frames.end);
    document.getElementById(`shotSplitLabel_${row.index}`).textContent = `In between: frame ${splitFrame(row)}`;
  }
  paintShotThumb(manifest, `shotMiddleImg_${row.index}`, splitFrame(row), row.middle_preview);
  return true;
}

function updateReferencesDynamicStatus() {
  const sp = stageProgress('references');
  const progressEl = document.querySelector('.shot-page > section:first-child .phase-progress');
  if (progressEl) progressEl.outerHTML = progressHtml(sp.percent, sp.label);

  const dirtyRows = new Set(
    [...document.querySelectorAll('[data-reference-anchor-slider][data-reference-time-dirty="true"]')]
      .map(el => Number(el.dataset.shotIndex))
      .filter(Number.isInteger)
  );
  const rows = ((state.shot_views && state.shot_views.references) || [])
    .map(row => row.index)
    .filter(index => !dirtyRows.has(index));
  refreshShotRows('references', rows);
}

// reference is the shot row (reference 1) or one of its reference_items; both carry color_reference_edited.
function colorReferenceThumb(manifest, idx, colorUrl, reference, referenceIndex = 0) {
  return `
    <div class="thumb-wrap">
      <img src="${colorUrl}" alt="" onclick="openReferenceEditor('${esc(manifest)}',${idx},${referenceIndex})" title="Open advanced reference editor">
      ${reference.color_reference_edited ? '<span class="edit-badge">Edited</span>' : ''}
      <button class="icon-button" type="button" title="Delete color reference" onclick="deleteReference('${esc(manifest)}',${idx},${referenceIndex})">${ICON_BIN}</button>
    </div>
  `;
}

// The buttons themselves stand below each still.
function referenceRunHtml({ manifest, idx }) {
  const running = state.running_reference
    && state.running_reference.index === idx
    && state.running_reference.manifest === manifest;
  return running ? referenceProgress(stageProgress('references')) : '';
}

function referenceProgress(progress) {
  const percent = Math.max(5, Math.min(100, Number(progress.percent) || 5));
  return `
    <div class="mini-progress">
      <div>${esc(progress.label || 'Regenerating reference')}</div>
      <progress value="${percent}" max="100"></progress>
    </div>
  `;
}

function missingImage(text) {
  return `
    <div class="missing-image" role="img" aria-label="${esc(text)}">
      <div>${esc(text)}</div>
    </div>
  `;
}

function wireReferenceTimeControls() {
  document.querySelectorAll('[data-reference-anchor-slider]').forEach(slider => { slider.disabled = false; });
}

function wireColourShotVideos() {
  if (active !== 'colour') return;
  document.querySelectorAll('.shot-card video').forEach((video, index) => {
    try {
      const url = new URL(video.getAttribute('src'), window.location.href);
      const hash = url.hash || '';
      if (!hash.startsWith('#t=')) return;
      const parts = hash.slice(3).split(',');
      if (parts.length < 2) return;
      video.src = mediaClip(url.searchParams.get('path') || '', parts[0], parts[1], 'colour_' + index);
      video.removeAttribute('data-cued');
    } catch {
      // Leave the original source in place if a card has an invalid media URL.
    }
  });
}

function formatSeconds(value) {
  const total = Math.max(0, Number(value) || 0);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = (total % 60).toFixed(3).padStart(6, '0');
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${s}`;
}

function parseDuration(value) {
  const text = String(value || '').trim();
  if (!text) return 0;

  const parts = text.split(':').map(Number);
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  if (parts.length === 2) return parts[0] * 60 + parts[1];

  const n = Number(text);
  return Number.isFinite(n) ? n : 0;
}

let aspectPreviewTimer = null;

function updateAspectPreview(time) {
  const label = document.getElementById('aspectPreviewLabel');
  if (label) label.textContent = formatSeconds(time);

  clearTimeout(aspectPreviewTimer);
  aspectPreviewTimer = setTimeout(async () => {
    const r = await api('/api/aspect-preview?time=' + encodeURIComponent(time));
    const img = document.getElementById('aspectPreviewImg');
    if (r.ok && r.path && img) img.src = media(r.path) + '&t=' + Date.now();
    if (r.ok) syncFramePatchPreview(r.frame || 0);
  }, 160);
}
