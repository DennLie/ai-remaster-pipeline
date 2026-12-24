/* What everybody needs stands first, everything else in groups under "Advanced settings".
   A field with data-setting="group.name" saves itself when it is changed; no page of ARP has a button for that. */

const openSettingsGroups = new Set();
let settingsNeeds = null;   // what the steps that are still open need, as the server said it last

function drawSettings() {
  const refs = settings('references'), cloud = settings('cloud'), global = settings('global');
  document.getElementById('app').innerHTML = `
    <section class="card settings-page" onchange="saveSetting(event.target)">
      <h1>Settings</h1>
      <p>Whatever you change here is saved by itself.</p>
      <h2>Language</h2>
      ${languageSwitchHtml()}
      <h2>Protection of licences</h2>
      ${settingTick('global.commercial_model_guard', 'Use only AI models that are allowed for commercial use', settingOn(global, 'commercial_model_guard', 'true'))}
      <p class="field-help">Important if you want to earn money with the film. ARP then blocks AI models that are not allowed for that or were never checked. Whether you may use the film itself is another question.
        <a href="https://github.com/DennLie/ai-remaster-pipeline/blob/main/docs/commercial-model-guard.md" target="_blank" rel="noopener">More about the licences</a></p>
      <h2>What your film still needs</h2>
      <div id="settingsNeeds">${settingsNeedsHtml()}</div>
      ${advancedHtml(`
        ${settingsGroup('envs', 'Programs for single AI models', managedModelEnvsSettingsHtml())}
        ${settingsGroup('licences', 'Licences of single AI models', commercialPolicySettingsHtml())}
        ${settingsGroup('files', 'Working files and memory', workingFilesSettingsHtml(cloud))}
        ${settingsGroup('comfy', 'ComfyUI', comfySettingsHtml())}
        ${settingsGroup('cloud', 'Cloud Compute', cloudSettingsHtml(cloud))}
        ${settingsGroup('qwen', 'Qwen Reference Generation', qwenSettingsHtml(refs))}
        ${settingsGroup('openai', 'OpenAI Reference Generation', openAISettingsHtml(refs))}
        ${settingsGroup('defaults', 'Pipeline Defaults', pipelineDefaultsHtml(settings('outpaint'), settings('recomp')))}`)}
    </section>
  `;
  loadSettingsNeeds();
}

function settingsGroup(key, title, body) {
  return `<details class="settings-group" id="settings-${key}" ${openSettingsGroups.has(key) ? 'open' : ''}
    ontoggle="openSettingsGroups[this.open?'add':'delete']('${key}')"><summary>${title}</summary>${body}</details>`;
}

/* From another page to one group, with everything around it unfolded. */
async function openSettings(key) {
  openSettingsGroups.add(key);
  showAdvanced(true);
  await selectTab('settings');
  document.getElementById(`settings-${key}`)?.scrollIntoView({ block: 'start' });
}

const settingOn = (values, name, fallback = 'false') => String(values[name] ?? fallback) === 'true';

function settingTick(place, label, on) {
  return `<label class="setting-tick"><input type="checkbox" data-setting="${place}" ${on ? 'checked' : ''}> <span>${label}</span></label>`;
}

function mayUnlockModels() {
  return confirm("Disabling the Commercial Model Guard permits non-commercial, academic, and unaudited AI models (e.g., Qwen-Image-2.1, ColorMNet). Outputs generated in this mode cannot be certified commercial-safe under Apache-2.0 / MIT terms. Proceed with benchmark override?");
}

async function saveSetting(field) {
  const place = field?.dataset?.setting;
  if (!place) return;
  const [group, name] = place.split('.'), guard = name === 'commercial_model_guard';
  if (guard && !field.checked && !mayUnlockModels()) {
    field.checked = true;
    return;
  }
  if (field.type !== 'checkbox' && !field.value.trim() && field.dataset.default) field.value = field.dataset.default;
  const value = field.type === 'checkbox' ? String(field.checked) : field.value.trim();
  const saved = await saveOrSay('/api/settings', { stage: group, values: { [name]: value, ...(guard ? { non_commercial_benchmark_override: String(!field.checked) } : {}) } });
  state = await api(stateUrl());
  drawTabs();
  // The protection locks programs further down, and a refused value must not stay in the field.
  if (guard || !saved) drawSettings();
  else loadSettingsNeeds();
  lastRenderSignature = renderSignature();
  if (saved) saySaved(document.querySelector(`[data-setting="${place}"]`));
}

function saySaved(field) {
  document.querySelectorAll('.saved-note').forEach(note => note.remove());
  const note = document.createElement('small');
  note.className = 'saved-note';
  note.setAttribute('role', 'status');
  note.textContent = 'Saved';
  (field?.closest('label') || field)?.after(note);
}

/* The list that the server also makes before a run, for all steps that are still open. */
async function loadSettingsNeeds() {
  if (!settings('global').source) return;
  const { missing = [] } = await postJson('/api/start-check', { goal: 'all' });
  settingsNeeds = missing;
  const place = document.getElementById('settingsNeeds'), html = settingsNeedsHtml();
  if (place && !place.contains(document.activeElement) && place.dataset.drawn !== html) {
    place.dataset.drawn = html;
    place.innerHTML = html;
  }
}

function settingsNeedsHtml() {
  if (!settings('global').source) return '<p>Choose a film first. Then this says what is still missing for its steps.</p>';
  if (!settingsNeeds) return '<p>ARP looks at what is there…</p>';
  if (!settingsNeeds.length) return '<p>Nothing is missing. Every step that is switched on can run.</p>';
  return missingHtml(settingsNeeds, item => {
    if (item.install) return `<button type="button" onclick="installModelEnv('${esc(item.install)}')" ${state.running ? 'disabled' : ''}>Install</button><div data-env-status="${esc(item.install)}" class="field-inline-note"></div>`;
    if (item.key) return `<input type="password" autocomplete="off" aria-label="${esc(item.what)}" data-setting="${esc(item.key)}">`;
    return item.page ? `<button type="button" onclick="selectTab('${esc(item.page)}')">${esc(`Go to ${missingPage(item.page)}`)}</button>` : '';
  });
}

function commercialPolicySettingsHtml() {
  const g = settings('global');
  return `
    <p class="field-help">Some models may be used commercially only under conditions. Read their licences and tick what applies to you. ARP does not check your answers.</p>
    <p class="field-help">For LTX, the revenue of affiliated companies counts too. LTX 2.3 uses Gemma 3 (Google's Gemma terms), LTX 2.5 uses Gemma 4 (Apache 2.0, the file also under the LTX-2.x license). The finished film must say that it contains machine generated content. Graphic violence and sex scenes are not allowed; the license names no exception for old films.</p>
    ${settingTick('global.company_revenue_under_10m_usd', 'Company revenue under $10M USD/yr (LTX Community eligibility)', settingOn(g, 'company_revenue_under_10m_usd'))}
    ${settingTick('global.ic_lora_audited', 'LTX IC-LoRA audited', settingOn(g, 'ic_lora_audited'))}
    ${settingTick('global.gemma_encoder_audited', 'Gemma encoder audited (LTX 2.3: Gemma 3, LTX 2.5: Gemma 4)', settingOn(g, 'gemma_encoder_audited'))}
    ${settingTick('global.qwen_2511_audited', 'Qwen Image Edit 2511 (Apache-2.0) audited', settingOn(g, 'qwen_2511_audited'))}
    ${settingTick('global.weight_vgg19_audited', 'VGG19 weights audited (Deep Exemplar)', settingOn(g, 'weight_vgg19_audited'))}
  `;
}

function managedModelEnvsSettingsHtml() {
  const envs = (typeof state !== 'undefined' && state && state.model_envs) || {};
  const g = settings('global');
  const guardOn = String(g.commercial_model_guard || 'true').toLowerCase() !== 'false'
    || String(g.non_commercial_benchmark_override || 'false').toLowerCase() !== 'true';
  const defaults = [
    ['transformers_seg', 'Transformers Segmentation & Matting (OSI)', 'florence2, birefnet, mask2former, oneformer, rf_detr_seg', true],
    ['sam2_family', 'Official SAM 2.1 / EdgeTAM / Grounding Ecosystem (OSI)', 'sam21, sam21_image, samurai, edgetam, evf_sam2, grounded_sam2, grounding_dino', true],
    ['ddcolor_env', 'DDColor Reference Generator (Apache-2.0)', 'ddcolor', true],
    ['vos_matting', 'Cutie VOS (MIT)', 'cutie', true],
    ['noncommercial_research', 'SAM 3 / SAM 3.1 Research Only (Non-Commercial)', 'sam3, sam3_image, sam31, sam31_image, videomama', false],
  ];

  const rowsHtml = defaults.map(([name, label, modelsStr, isSafe]) => {
    const info = envs[name] || {};
    const status = String(info.status || 'missing');
    const ready = Boolean(info.ready || status === 'ready');
    const blocked = (!isSafe) && guardOn;
    const pillClass = ready ? 'ready' : (status === 'error' ? 'error' : 'missing');
    const pillLabel = ready ? `Ready (${info.torch_flavor || 'installed'})` : (status === 'error' ? 'Install error' : 'Not installed');
    const btnDisabled = (typeof state !== 'undefined' && state && state.running) || blocked;
    const modelsText = Array.isArray(info.models) && info.models.length ? info.models.join(', ') : modelsStr;
    return `
      <div class="model-env-row">
        <div>
          <strong>${esc(info.label || label)}</strong> <code>${esc(name)}</code>
          <span class="env-pill ${pillClass}">${esc(pillLabel)}</span>
          ${!isSafe ? '<span class="seg-nc-badge">Non-Commercial</span>' : ''}
          <div class="field-inline-note">Models: ${esc(modelsText)}</div>
          ${blocked ? '<div class="field-inline-note">Blocked while Commercial Model Guard is ON.</div>' : ''}
          ${info.error ? `<div class="field-inline-note">${esc(info.error)}</div>` : ''}
          <div data-env-status="${esc(name)}" class="field-inline-note"></div>
        </div>
        <div>
          <button type="button" class="compact-btn" onclick="installModelEnv('${esc(name)}', ${isSafe ? 'false' : 'true'})" ${btnDisabled ? 'disabled' : ''}>${ready ? 'Reinstall Environment' : 'Install Environment'}</button>
        </div>
      </div>
    `;
  }).join('');

  return `
    <p class="field-help">Isolated Python environments stored under <code>.cache/model_envs/&lt;env_name&gt;/</code> so DDColor and segmenter packages never pollute ARP's main Python 3.13 environment.</p>
    <div class="model-env-grid">${rowsHtml}</div>
  `;
}

function cloudSettingsHtml(cloud) {
  return `
    <p class="field-help">RunPod stages use a secure reusable CUDA 13 worker. Paste an API key; ARP creates an SSH key, provisions the Pod, installs its worker, transfers only job assets, and retrieves the results automatically. A saved Pod ID reuses an existing worker.</p>
    <label>RunPod API key</label>
    <input data-setting="cloud.runpod_api_key" type="password" autocomplete="off" value="${esc(cloud.runpod_api_key || '')}" placeholder="RunPod API key">
    <label>Existing Pod ID (optional)</label>
    <input data-setting="cloud.runpod_pod_id" value="${esc(cloud.runpod_pod_id || '')}" placeholder="Leave blank to provision automatically">
    <label>Compatible GPU pool (RunPod chooses by live availability)</label>
    <input data-setting="cloud.runpod_gpu_types" value="${esc(cloud.runpod_gpu_types || '')}">
    <label>CUDA 13 worker image</label>
    <input data-setting="cloud.runpod_image" value="${esc(cloud.runpod_image || '')}">
    <label>Persistent storage</label>
    <select data-setting="cloud.runpod_storage_mode">
      <option value="network" ${(cloud.runpod_storage_mode || 'network') === 'network' ? 'selected' : ''}>Portable network volume — recommended</option>
      <option value="pod" ${cloud.runpod_storage_mode === 'pod' ? 'selected' : ''}>Pod volume — cheaper but tied to one physical host</option>
    </select>
    <small class="field-help">A network volume survives Pod replacement and is mounted at /workspace. If its ID is blank, ARP creates it once and remembers it. Standard storage is currently $0.07/GB/month.</small>
    <label>Storage size (GB)</label>
    <input data-setting="cloud.runpod_volume_gb" data-default="100" type="number" min="50" step="10" value="${esc(cloud.runpod_volume_gb || '100')}">
    <label>Network volume data centre</label>
    <input data-setting="cloud.runpod_data_center_id" data-default="EU-RO-1" value="${esc(cloud.runpod_data_center_id || 'EU-RO-1')}" placeholder="EU-RO-1">
    <label>Existing network volume ID (optional)</label>
    <input data-setting="cloud.runpod_network_volume_id" value="${esc(cloud.runpod_network_volume_id || '')}" placeholder="Blank = create and remember automatically">
    <label>Keep Pod running after a stage (0 = stop automatically, 1 = keep running)</label>
    <input data-setting="cloud.runpod_idle_minutes" data-default="0" type="number" min="0" max="1" step="1" value="${esc(cloud.runpod_idle_minutes || '0')}">
    <label>Hugging Face token (only needed for gated weights)</label>
    <input data-setting="cloud.huggingface_token" type="password" autocomplete="off" value="${esc(cloud.huggingface_token || '')}">
  `;
}

function workingFilesSettingsHtml(cloud) {
  const legacy = {h264_standard: 'low', h264_high: 'high', hevc_high: 'high', hevc_lossless: 'lossless'};
  const format = legacy[cloud.intermediate_format] || cloud.intermediate_format || 'high';
  return `
    <label for="intermediateFormat">Intermediate Stage Video</label>
    <select id="intermediateFormat" data-setting="cloud.intermediate_format">
      ${[
        ['low', 'Low bitrate — VP9 10-bit, CRF 36'],
        ['medium', 'Medium bitrate — VP9 10-bit, CRF 27'],
        ['high', 'High bitrate — VP9 10-bit, CRF 18 (recommended)'],
        ['lossless', 'Lossless — FFV1 v3'],
      ].map(([value, label]) => `<option value="${value}" ${format === value ? 'selected' : ''}>${label}</option>`).join('')}
    </select>
    <small class="field-help">Applied to Matroska stage masters and processing-chain conversions, including the model-safe 720p→704p outpainting canvas. Low/Medium/High use VP9; Lossless uses preservation-oriented FFV1 v3. Browser-only previews and final MP4/MOV exports stay separate.</small>
    ${settingTick('global.auto_free_vram', 'Auto-free ComfyUI &amp; in-process VRAM after stages', settingOn(settings('global'), 'auto_free_vram', 'true'))}
    <label for="colorBibleDb">Default Color Bible DB path</label>
    <input id="colorBibleDb" data-setting="global.color_bible_db" data-default="manifests/color_bible.db" value="${esc(settings('global').color_bible_db || 'manifests/color_bible.db')}">
  `;
}

function comfySettingsHtml() {
  return `
    <label for="comfyUrl">What ComfyUI has to do at this address</label>
    <div class="row">
      <input id="comfyUrl" value="http://127.0.0.1:8188">
      <button type="button" onclick="loadComfy()">Refresh Queue</button>
    </div>
    <pre class="log" id="queue"></pre>
    <label for="comfyLog">Log file</label>
    <div class="row">
      <input id="comfyLog" value="output/logs/comfyui-startup.log" placeholder="path/to/comfy.log">
      <button type="button" onclick="loadLogFile()">Load</button>
    </div>
    <pre class="log" id="comfyLogText"></pre>
  `;
}

function qwenSettingsHtml(refs) {
  return `
    <label>Workflow</label>
    <input value="${esc(refs.workflow || '')}" readonly>
    <label>Masked edit workflow</label>
    <input data-setting="references.masked_workflow" value="${esc(refs.masked_workflow || '')}" placeholder="Bundled Qwen inpaint workflow JSON">
    <label>Model backend</label>
    <input value="${esc(refs.model_backend || 'gguf')}" readonly>
    <label>GGUF model</label>
    <input value="${esc(refs.gguf_model || 'qwen-image-edit-2511-Q4_K_M.gguf')}" readonly>
    <label>Prompt</label>
    <textarea readonly>${esc(refs.prompt || '')}</textarea>
    <label>Prompt suffix</label>
    <textarea readonly>${esc(refs.prompt_suffix || '')}</textarea>
  `;
}

function openAISettingsHtml(refs) {
  return `
    <label>API key</label>
    <input id="openaiApiKey" data-setting="references.openai_api_key" type="password" autocomplete="off" value="${esc(refs.openai_api_key || '')}" placeholder="sk-...">
    <label>Image model</label>
    <div class="row">
      <input id="openaiImageModel" data-setting="references.openai_image_model" data-default="gpt-image-2.5-sunburst" value="${esc(refs.openai_image_model || 'gpt-image-2.5-sunburst')}">
      <button type="button" onclick="refreshOpenAIModels()">Query Models</button>
    </div>
    <label>Discovered image models</label>
    <select id="openaiModelList" onchange="selectOpenAIModel(this.value)">
      <option value="">No query run</option>
    </select>
    <label>Size</label>
    <select data-setting="references.openai_image_size">
      ${[
        ['auto', 'Auto'],
        ['max', 'Maximum (source aspect, up to 4K; costs much more)'],
        ['3840x2160', '3840x2160 (4K landscape)'],
        ['2160x3840', '2160x3840 (4K portrait)'],
        ['2048x2048', '2048x2048 (2K square)'],
        ['1536x1024', '1536x1024 (landscape)'],
        ['1024x1536', '1024x1536 (portrait)'],
        ['1024x1024', '1024x1024 (square)'],
      ].map(([value, label]) => `<option value="${value}" ${(refs.openai_image_size || 'auto') === value ? 'selected' : ''}>${label}</option>`).join('')}
    </select>
    <small class="field-help">Auto lets OpenAI pick a size and is the cheapest choice. Maximum preserves the extracted frame's aspect ratio and requests the largest supported multiple-of-16 dimensions; it uses far more credit per image.</small>
    <label>Quality</label>
    <select data-setting="references.openai_image_quality">
      ${['auto', 'low', 'medium', 'high', 'xhigh', 'max'].map(value => `<option value="${value}" ${(refs.openai_image_quality || 'auto') === value ? 'selected' : ''}>${value}</option>`).join('')}
    </select>
  `;
}

function pipelineDefaultsHtml(outpaint, recomp) {
  return `
    <div class="source-info">
      <div><span>Outpaint aspect</span><strong>${esc(outpaint.target_aspect || '16:9')}</strong></div>
      <div><span>Outpaint height</span><strong>${esc(outpaint.target_height || '720')}</strong></div>
      <div><span>Feather pixels</span><strong>${esc(recomp.feather_pixels || '80')}</strong></div>
    </div>
  `;
}

async function loadComfy() {
  const url = document.getElementById('comfyUrl').value;
  const result = await api('/api/comfy?url=' + encodeURIComponent(url));
  document.getElementById('queue').textContent = result.ok
    ? JSON.stringify(result.queue, null, 2)
    : result.error;
}

async function loadLogFile() {
  const path = document.getElementById('comfyLog').value;
  const result = await api('/api/logfile?path=' + encodeURIComponent(path));
  document.getElementById('comfyLogText').textContent = result.text;
}

function selectOpenAIModel(model) {
  if (!model) return;
  const input = document.getElementById('openaiImageModel');
  if (!input) return;
  input.value = model;
  saveSetting(input);
}

async function refreshOpenAIModels() {
  await saveSetting(document.getElementById('openaiApiKey'));
  const select = document.getElementById('openaiModelList');
  if (select) select.innerHTML = '<option value="">Querying...</option>';
  const result = await api('/api/openai-models');
  if (!result.ok) {
    if (select) select.innerHTML = '<option value="">Query failed</option>';
    return alert(result.error || 'Could not query OpenAI models');
  }
  const models = result.models || [];
  if (select) {
    select.innerHTML = models.length
      ? models.map(model => `<option value="${esc(model)}">${esc(model)}</option>`).join('')
      : '<option value="">No image models returned</option>';
  }
}
