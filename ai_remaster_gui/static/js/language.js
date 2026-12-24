/* Shows the program in German or English. The pages are written in English; this file puts the
   German text from german.js in the place of the English one as soon as it appears on the page. */

const LANGUAGE_KEY = 'arp-language';
const TRANSLATED_ATTRIBUTES = ['title', 'placeholder', 'aria-label', 'alt'];
const NOT_TRANSLATED = 'script, style, pre, code, textarea, [data-run-log], [translate="no"]';

function programLanguage() {
  let kept = '';
  try { kept = localStorage.getItem(LANGUAGE_KEY) || ''; } catch { /* private window */ }
  const asked = new URLSearchParams(location.search).get('lang') || kept;
  if (asked === 'de' || asked === 'en') return asked;
  return String(navigator.language || '').toLowerCase().startsWith('de') ? 'de' : 'en';
}

function changeLanguage(language) {
  try { localStorage.setItem(LANGUAGE_KEY, language); } catch { /* lasts until the page is closed */ }
  const address = new URL(location.href);
  address.searchParams.delete('lang');
  location.replace(address);
}

const german = (() => {
  const beginnings = new Map();
  for (const [english, text] of Object.entries(GERMAN)) {
    if (!english.endsWith('~')) continue;
    const start = english.slice(0, -1), key = start.slice(0, 6);
    beginnings.set(key, [...(beginnings.get(key) || []), [start, text]]);
  }
  const known = new Map();

  function look(text) {
    if (Object.hasOwn(GERMAN, text)) return GERMAN[text];
    const beginning = (beginnings.get(text.slice(0, 6)) || []).find(([start]) => text.startsWith(start));
    if (beginning) return beginning[1];
    for (const [pattern, template] of GERMAN_PATTERNS) {
      const found = pattern.exec(text);
      if (!found) continue;
      let missing = false;
      const result = template.replace(/\$(\d)|\{(\d)(!?)\}/g, (_, plain, number, needed) => {
        if (plain) return found[plain] || '';
        const part = look(found[number]) ?? list(found[number]);
        if (part === null && needed) missing = true;
        return part ?? found[number];
      });
      if (!missing) return result;
    }
    return parts(text, / · | → /);
  }

  const list = text => parts(text, /, /);

  /* "Pipeline · Balanced": every part for itself, if at least one of them is known. */
  function parts(text, between) {
    const pieces = text.split(new RegExp(`(${between.source})`));
    if (pieces.length < 3) return null;
    const results = pieces.map((piece, index) => index % 2 ? piece : look(piece));
    return results.some((result, index) => index % 2 === 0 && result !== null)
      ? results.map((result, index) => result ?? pieces[index]).join('') : null;
  }

  return function translate(text) {
    const source = String(text ?? '');
    const middle = source.trim();
    if (!/[A-Za-z]{2}/.test(middle)) return source;
    if (!known.has(middle)) {
      if (known.size > 5000) known.clear();
      known.set(middle, look(middle.replace(/\s+/g, ' ')));
    }
    const result = known.get(middle);
    return result === null ? source : source.replace(middle, () => result);
  };
})();

function translateNode(node) {
  if (node.nodeType === Node.TEXT_NODE) {
    const place = node.parentElement;
    if (!place || place.closest(NOT_TRANSLATED)) return;
    const text = german(node.data);
    if (text === node.data) return;
    // Without a value of its own the text of an option is what gets saved.
    if (place.tagName === 'OPTION' && !place.hasAttribute('value')) place.setAttribute('value', place.textContent);
    node.data = text;
    return;
  }
  if (node.nodeType !== Node.ELEMENT_NODE || node.closest(NOT_TRANSLATED + ', svg')) {
    if (node.nodeType === Node.ELEMENT_NODE && node.matches('textarea')) translateAttributes(node);
    return;
  }
  translateAttributes(node);
  for (const child of node.childNodes) translateNode(child);
}

function translateAttributes(element) {
  for (const name of TRANSLATED_ATTRIBUTES) {
    if (!element.hasAttribute(name)) continue;
    const english = element.getAttribute(name), text = german(english);
    if (text !== english) element.setAttribute(name, text);
  }
}

function showGerman() {
  document.documentElement.lang = 'de';
  translateNode(document.body);
  new MutationObserver(changes => {
    for (const change of changes) {
      if (change.type === 'childList') change.addedNodes.forEach(translateNode);
      else if (change.type === 'characterData') translateNode(change.target);
      else if (!change.target.closest('[translate="no"]')) translateAttributes(change.target);
    }
  }).observe(document.body, {
    subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: TRANSLATED_ATTRIBUTES,
  });
  // Questions and messages in the browser's own windows, line by line.
  for (const name of ['alert', 'confirm', 'prompt']) {
    const ask = window[name].bind(window);
    window[name] = (message, ...rest) => ask(String(message ?? '').split('\n').map(german).join('\n'), ...rest);
  }
}

/* Each language is named in itself. */
function languageSwitchHtml() {
  return `<select class="language-choice" aria-label="Language" onchange="changeLanguage(this.value)">${[['de', 'Deutsch'], ['en', 'English']]
    .map(([key, name]) => `<option value="${key}" lang="${key}" translate="no" ${programLanguage() === key ? 'selected' : ''}>${name}</option>`).join('')}</select>`;
}

if (programLanguage() === 'de') showGerman();
