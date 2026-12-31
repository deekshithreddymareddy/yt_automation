// DOM/event unit harness against the real local API. This is not a browser or
// visual-layout test. Run with node tests/seo_frontend.mjs while preview serves.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const html = fs.readFileSync(new URL('../static/seo.html', import.meta.url), 'utf8');
const script = fs.readFileSync(new URL('../static/seo.js', import.meta.url), 'utf8');
const endpoint = process.env.SEO_TEST_URL || 'http://127.0.0.1:8003';
const nodes = new Map(), tabs = [], regenerate = [], requests = [];
class Element {
  constructor(tag = 'div') {
    this.tagName = tag; this.children = []; this.events = {}; this.dataset = {};
    this.value = ''; this.textContent = ''; this.hidden = false; this.checked = false;
    this.style = {setProperty: (key, value) => { this.style[key] = value; }};
    this.classList = {toggle() {}};
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this[key] = value; }
  addEventListener(name, handler) { (this.events[name] ||= []).push(handler); }
  scrollIntoView() {}
  async emit(name, event = {}) { for (const handler of this.events[name] || []) await handler({target: this, preventDefault() {}, ...event}); }
  click() { return this.emit('click'); }
}
for (const match of html.matchAll(/<([a-z][a-z0-9]*)\b([^>]*\bid="([^"]+)"[^>]*)>/g)) {
  const [, tag, attrs, id] = match;
  assert(!nodes.has(id), `Duplicate HTML id: ${id}`);
  const node = new Element(tag); node.value = attrs.match(/\bvalue="([^"]*)"/)?.[1] || '';
  node.checked = /\bchecked\b/.test(attrs); node.hidden = /\bhidden\b/.test(attrs);
  if (tag === 'select') {
    const inner = html.slice(match.index + match[0].length).split('</select>')[0];
    const options = [...inner.matchAll(/<option([^>]*)>([^<]*)<\/option>/g)];
    const chosen = options.find(o => /\bselected\b/.test(o[1])) || options[0];
    node.value = chosen[1].match(/value="([^"]*)"/)?.[1] ?? chosen[2];
  }
  nodes.set(id, node);
}
for (const [, key] of html.matchAll(/data-tab="([^"]+)"/g)) { const node = new Element('button'); node.dataset.tab = key; tabs.push(node); }
for (const [, key] of html.matchAll(/data-regenerate="([^"]+)"/g)) { const node = new Element('button'); node.dataset.regenerate = key; regenerate.push(node); }
let cookie = '';
const storage = () => { const data = new Map(); return {getItem: key => data.get(key) || null, setItem: (key, value) => data.set(key, value), removeItem: key => data.delete(key)}; };
const context = {document: {documentElement: new Element('html'), getElementById(id) { assert(nodes.has(id), `Missing HTML element: ${id}`); return nodes.get(id); },
  createElement: tag => new Element(tag), querySelectorAll: selector => selector === '[data-tab]' ? tabs : regenerate},
  localStorage: storage(), sessionStorage: storage(), matchMedia: () => ({matches: false}),
  navigator: {clipboard: {writeText: async text => { context.clipboard = text; }}},
  fetch: async (path, options = {}) => {
    requests.push({path, options});
    const response = await fetch(endpoint + path, {...options, headers: {...options.headers, ...(cookie ? {Cookie: cookie} : {})}});
    if (response.headers.get('set-cookie')) cookie = response.headers.get('set-cookie').split(';')[0];
    return response;
  }, setTimeout, clearTimeout, AbortController, TextEncoder, Blob, URL, console, confirm: () => false};
vm.runInNewContext(script, context, {filename: 'seo.js'});
const $ = id => nodes.get(id);
async function until(condition) { const deadline = Date.now() + 10000; while (!condition()) { assert(Date.now() < deadline, 'Timed out waiting for frontend result: ' + $('notice').textContent); await new Promise(resolve => setTimeout(resolve, 20)); } }
await until(() => requests.some(r => r.path === '/api/seo/status'));
$('topic').value = 'Python video editing';
$('script').value = 'Learn Python video editing using FFmpeg. Trim clips, add accurate captions, and export a vertical video locally. Check captions before publishing.';
await $('generate').click();
assert($('keyword-rows').children.length > 5, 'Research table did not render');
assert.equal($('keyword-table-wrap').hidden, false);
await tabs.find(t => t.dataset.tab === 'titles').click();
await $('generate').click();
assert($('title-results').children.length >= 10, 'Titles did not render');
await tabs.find(t => t.dataset.tab === 'metadata').click();
await $('generate').click();
assert($('meta-title').value.includes('Python'));
assert($('meta-description').value.includes('FFmpeg'));
assert($('meta-tags').value.includes('python'));
await until(() => Number($('score-value').textContent) > 30);
const originalTitle = $('meta-title').value;
await regenerate.find(n => n.dataset.regenerate === 'description').click();
assert.equal($('meta-title').value, originalTitle, 'Regenerating description changed the title');
await $('copy-package').click();
assert(context.clipboard.includes(originalTitle));
await tabs.find(t => t.dataset.tab === 'tags').click();
const oldTags = $('tag-results').children.length;
$('new-tag').value = 'caption timing'; await $('add-tag').click();
assert.equal($('tag-results').children.length, oldTags + 1);
await $('tag-results').children.at(-1).children[0].click();
assert.equal($('tag-results').children.length, oldTags);
$('project-name').value = 'Frontend verification'; await $('save-project').click();
assert($('project-list').children.length >= 1);
await $('mobile-theme').click(); assert.equal(context.document.documentElement.dataset.theme, 'dark');
await tabs.find(t => t.dataset.tab === 'score').click();
assert.equal($('metadata-panel').hidden, false); assert.equal($('score-panel').hidden, false);
$('meta-title').value = 'X'.repeat(101); await $('meta-title').emit('input');
await until(() => $('recommendations').children.some(row => row.children.some(child => child.textContent.includes('exceeds 100'))));
assert($('title-count-label').textContent.includes('101'));
console.log('PASS: real API session; research; titles; package; isolated regeneration; live score; tags; copy; project save; theme; limit feedback.');
