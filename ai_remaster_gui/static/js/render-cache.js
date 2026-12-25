const cacheOpen = new Set();  // groups whose files are shown; it survives a redraw

function drawCache() {
  const cache = state.cache || { categories: [], count: 0, total_label: '0 B' };
  const kept = (cache.categories || []).filter(category => category.files?.length);

  document.getElementById('app').innerHTML = `
    <section class="card cache-page">
      <div class="cache-header">
        <div>
          <h2>Cached Files</h2>
          <p class="shot-empty">What ARP keeps so that it does not have to compute everything again. Deleting makes room; ARP makes these files again when it needs them, and that can take long. Your film, the coloured stills and the lists of shots are not among them.</p>
        </div>
        <div class="cache-summary">
          <strong>${esc(cache.total_label)}</strong>
          <span>${cache.count || 0} files</span>
          <button class="warn" type="button" onclick="clearAllCache()" ${kept.some(category => category.key !== 'output') ? '' : 'disabled'}>Delete temporary files</button>
        </div>
      </div>
      <div class="cache-categories">
        ${kept.map(cacheCategoryHtml).join('') || '<p class="shot-empty">There is nothing here yet.</p>'}
      </div>
    </section>
  `;
}

function cacheCategoryHtml(category) {
  return `
    <section class="cache-category">
      <div class="cache-category-head">
        <div>
          <h3>${esc(category.title)}</h3>
          <p>${esc(category.description || '')}</p>
        </div>
        <div class="cache-category-total">
          <strong>${esc(category.total_label)}</strong>
          <span>${category.count || 0} files</span>
          <button type="button" aria-label="Delete ${esc(category.title)}" onclick='clearCacheCategory(${jsArg(category.key)},${jsArg(category.title)})'>Delete</button>
        </div>
      </div>
      <details ${cacheOpen.has(category.key) ? 'open' : ''} ontoggle='cacheOpen[this.open ? "add" : "delete"](${jsArg(category.key)})'><summary>Show the files</summary>${cacheFileTable(category)}</details>
    </section>
  `;
}

function cacheFileTable(category) {
  const rows = (category.files || []).map(file => `
    <tr>
      <td class="cache-path">${esc(file.path)}</td>
      <td>${esc(file.size_label)}</td>
      <td>
        <button class="icon-button inline" type="button" title="Delete file" onclick='deleteCacheFile(${jsArg(file.path)})'>${ICON_BIN}</button>
      </td>
    </tr>
  `).join('');

  return `
    <table class="cache-table">
      <tr><th>File</th><th>Size</th><th></th></tr>
      ${rows}
    </table>
  `;
}
