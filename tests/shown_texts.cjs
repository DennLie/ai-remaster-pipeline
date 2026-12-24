/* Finds the texts in the source that a page can show. HOLE stands where the running program puts a value in. */

const HOLE = '\u0001';
const ATTRIBUTES = /\s(title|placeholder|aria-label|alt)=(?:"([^"]*)"|'([^']*)')/g;
const ESCAPES = { n: '\n', t: '\t', r: '\r', '\n': '' };

/* 'a' + 'b' and 'a' + value + 'b' are one text. `strings`: {text, from, to} in the order of the file. */
function join(source, strings) {
  const joined = [];
  for (const string of strings) {
    const last = joined.at(-1);
    const between = last ? source.slice(last.to, string.from) : '';
    const value = /^\s*\+(?:\s*[\w.$]+(?:\([^()]*\))?\s*\+)?\s*$/.exec(between);
    if (last && value) { last.text += (/[\w.$]/.test(between) ? HOLE : '') + string.text; last.to = string.to; }
    else joined.push({ ...string });
  }
  for (const string of joined) {
    if (/[^+]\+\s*$/.test(source.slice(Math.max(0, string.from - 20), string.from))) string.text = HOLE + string.text;
    if (/^\s*\+[^+]/.test(source.slice(string.to, string.to + 20))) string.text += HOLE;
    string.before = source.slice(Math.max(0, string.from - 120), string.from);
  }
  return joined;
}

/* Every string of a JavaScript file with the 120 characters before it. */
function scriptStrings(source) {
  const found = [];
  read(0, false);
  return found;

  function read(start, inside) {
    const strings = [];
    let at = start, depth = 0;
    while (at < source.length) {
      const char = source[at], next = source[at + 1];
      if (char === '/' && next === '/') at = source.indexOf('\n', at) < 0 ? source.length : source.indexOf('\n', at);
      else if (char === '/' && next === '*') at = source.indexOf('*/', at) + 2;
      else if (char === '/' && /(?:^|[=(,:;!&|?{}[]|\breturn|=>)$/.test(source.slice(Math.max(start, at - 80), at).trimEnd())) at = endOfPattern(at);
      else if (char === "'" || char === '"' || char === '`') {
        const string = { text: '', from: at };
        for (at++; source[at] !== char; at++) {
          if (source[at] === '\\') { at++; string.text += ESCAPES[source[at]] ?? source[at]; }
          else if (char === '`' && source.startsWith('${', at)) { at = read(at + 2, true); string.text += HOLE; }
          else string.text += source[at];
        }
        string.to = ++at;
        strings.push(string);
      } else {
        if (char === '{') depth++;
        else if (char === '}' && !depth-- && inside) break;
        at++;
      }
    }
    found.push(...join(source, strings));
    return at;
  }

  function endOfPattern(at) {
    for (let set = false; ;) {
      at++;
      if (source[at] === '\\') at++;
      else if (source[at] === '[') set = true;
      else if (source[at] === ']') set = false;
      else if (source[at] === '/' && !set) return at + 1;
    }
  }
}

/* Every string of a Python file with the 120 characters before it; neighbours are one text, as in Python. */
function pythonStrings(source) {
  const strings = [];
  const pattern = /#[^\n]*|(?:\b([rbfu]{1,2}))?("""|'''|"|')((?:\\[^]|(?!\2)[^\\])*)\2/gi;
  for (let match; (match = pattern.exec(source));) {
    if (match[2] === undefined) continue;
    let text = match[3].replace(/\\([^])/g, (_, char) => ESCAPES[char] ?? char);
    if (/f/i.test(match[1] || '')) text = text.replace(/\{\{|\}\}|\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}/g, hole => (hole === '{{' ? '{' : hole === '}}' ? '}' : HOLE));
    const string = { text, from: match.index, to: pattern.lastIndex }, last = strings.at(-1);
    if (last && /^(?:\s|#[^\n]*)*$/.test(source.slice(last.to, string.from))) { last.text += text; last.to = string.to; }
    else strings.push(string);
  }
  return join(source, strings);
}

const plain = text => text.replace(/&(?:amp|lt|gt|quot|nbsp|hellip|middot|mdash|ndash|#39|times|rarr|larr|lsaquo|rsaquo);/g,
  sign => ({ '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&nbsp;': ' ', '&hellip;': '…', '&middot;': '·', '&mdash;': '—', '&ndash;': '–', '&#39;': "'", '&times;': '×', '&rarr;': '→', '&larr;': '←', '&lsaquo;': '‹', '&rsaquo;': '›' })[sign])
  .replace(/&#x?[0-9a-f]+;/gi, ' ');

/* What a piece of HTML shows: its text between the tags and the attributes that are read out or pop up. */
function htmlTexts(html) {
  const source = html.replace(/<!--[^]*?-->/g, '').replace(/<(script|style|pre|code|svg|textarea)\b[^]*?(?:<\/\1>|$)/g, tag => tag.match(/^<[^>]*>?/)[0]);
  const attributes = [...source.matchAll(ATTRIBUTES)].map(match => match[2] ?? match[3]);
  const texts = source.replace(/<\/?[a-z][^<>]*(?:>|$)/gi, '\u0002').split('\u0002');
  return [...attributes, ...texts].map(text => plain(text).replace(/\s+/g, ' ').trim()).filter(Boolean);
}

/* Two words, or one that stands alone and begins with a capital letter. */
const isText = text => (/[A-Za-z]{2,}[^A-Za-z]* [^ ]*[A-Za-z]/.test(text.replaceAll(HOLE, '7')) || /^[A-Z][a-z]{2,}[\u0001\s\d():,.%#-]*$/.test(text) || /^e\.g\. /.test(text))
  && !/[A-Za-z],[A-Za-z]|^[a-z\d_]+(?:, [a-z\d_]+)+$/.test(text);

/* Strings that only the program itself reads: selectors, names of keys, addresses, styles. */
const SCRIPT_CALLS = 'querySelector(?:All)?|closest|matches|getElementById|classList\\.\\w+|getContext|createElement\\w*|\\w*EventListener|[gs]etItem|removeItem|fetch|\\w+Attribute|DOMException|RegExp|test|split|startsWith|endsWith|includes|has|get|gradients\\.push|api';
const READ_BY_SCRIPT = new RegExp(`(?:\\b(?:${SCRIPT_CALLS})\\(|[=!]==?|\\bcase|className\\s*=|\\.(?:type|font)\\s*=|\\b(?:rootMargin|\\w+_PROMPT)\\s*[:=])\\s*$`);
const LOOKS_LIKE_CODE = /^[.#[]|\[data-|\.[a-z][\w-]*[ ,>]|^[\w-]+(?: [\w-]*-[\w-]*)+$|^[\w-]+="|=\s*$|^\/api|[{};]\s*$|^\w+\([^)]*px\b/;

const textsOfHtml = html => htmlTexts(html).filter(isText);

function textsOfScript(source) {
  return scriptStrings(source).flatMap(({ text, before }) => {
    if (/<\/?[a-z][^<]*>|\s(?:title|placeholder|aria-label|alt)=["']/i.test(` ${text}`))
      return textsOfHtml(` ${text}`).filter(one => !/^[\w-]+=|="|^[^"]*"$/.test(one));
    if (READ_BY_SCRIPT.test(before) || LOOKS_LIKE_CODE.test(text.trim())) return [];
    return text.split(/\n+/).map(line => line.replace(/^[\s·]+|[\s·]+$/g, '')).filter(isText);
  });
}

/* Python texts reach a page as a refusal, as part of an answer, as the name of a running step or as its progress. */
const NAMES = 'label|message|error|title|text|reason|details?|description|status|hint|warning|problem|note|codec_note|cause';
const SHOWN_BY_PYTHON = [
  /\braise [\w.]+\(\s*$/, /\breturn \(?\s*(?:True|False|None),\s*\(?\s*$/,
  new RegExp(`(?:["'](?:${NAMES})["']\\]?\\s*[:=]|\\b(?:${NAMES})\\s*=)\\s*\\(?\\s*$`), /percent, label = [^\n]*,\s*$/,
  /\(\s*"[a-z][^"\n]*",\s*(?:\d+,\s*)?$/, /(?:start_background_command|_start_denoise_matrix)\(\s*$/, /running_stage = \(?\s*$/,
  /set_source_analysis_status\([^\n]*,\s*$/, /\b(?:limits|reasons|problems)\.append\(\s*$/, /\bFinding\("\w+", "\w+",[^\n]*,\s*$/,
];

function textsOfPython(source) {
  return pythonStrings(source)
    .filter(({ before, from }) => SHOWN_BY_PYTHON.some(place => place.test(before)) && !/^[a-z]*["']{3}/i.test(source.slice(from, from + 4)))
    .map(({ text }) => text.replace(/\s+/g, ' ').trim()).filter(isText);
}

module.exports = { HOLE, textsOfHtml, textsOfScript, textsOfPython };
