'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const state = {csrf: '', tab: 'keywords', keywords: [], titles: [], tags: [], dataset: [], segments: [],
    projectId: null, variation: 0, busy: false, package: {}, score: null};
  const screens = {
    keywords: ['Keyword research', 'Find your next great topic.', 'Explore relevant ideas, understand intent, and build metadata around your content.', 'Research keywords'],
    titles: ['Title generator', 'Make the first impression count.', 'Explore distinct angles grounded in what your video actually covers.', 'Generate titles'],
    tags: ['Tag generator', 'Keep your tags relevant.', 'Discover specific phrases from your content, then refine them yourself.', 'Generate tags'],
    metadata: ['SEO generator', 'Turn your content into a complete package.', 'Create a grounded title, description, tags, and a clear next step.', 'Generate SEO package'],
    score: ['Score analyzer', 'Understand what to improve.', 'Edit your metadata and see exactly how each change affects its quality.', 'Analyze metadata']
  };
  const el = (tag, cls = '', text = '') => { const node = document.createElement(tag); node.className = cls; node.textContent = text; return node; };
  const values = text => text.split(',').map(s => s.trim()).filter(Boolean);
  const characters = text => Array.from(text).length;
  const cost = tags => tags.reduce((n, t) => n + characters(t) + (t.includes(' ') ? 2 : 0), 0) + Math.max(0, tags.length - 1);
  const button = (text, action, cls = 'quiet') => { const node = el('button', cls, text); node.type = 'button'; node.addEventListener('click', action); return node; };
  function notice(message, error = false) { $('notice').textContent = message; $('notice').hidden = !message; $('notice').classList.toggle('error', error); }
  async function api(path, body, options = {}) {
    const controller = options.controller || new AbortController();
    const timer = setTimeout(() => controller.abort(), options.timeout || 300000);
    try {
      const response = await fetch('/api/seo' + path, {method: options.method || (body === undefined ? 'GET' : 'POST'),
        headers: {'Content-Type': 'application/json', 'X-SEO-CSRF': state.csrf},
        body: body === undefined ? undefined : JSON.stringify(body), signal: controller.signal, credentials: 'same-origin'});
      const data = await response.json();
      if (!response.ok) { const error = new Error(typeof data.detail === 'string' ? data.detail : 'The request was not valid. Check your inputs.'); error.status = response.status; throw error; }
      return data;
    } finally { clearTimeout(timer); }
  }
  async function start(token = '') {
    try {
      const response = await fetch('/api/seo/session', {method: 'POST', headers: token ? {Authorization: 'Bearer ' + token} : {}, credentials: 'same-origin'});
      const data = await response.json();
      if (!response.ok) { $('unlock-form').hidden = response.status !== 401; throw new Error(data.detail); }
      state.csrf = data.csrf_token; $('unlock-form').hidden = true; $('access-token').value = ''; notice('');
      const status = await api('/status');
      const claude = (status.providers || []).includes('claude');
      const claudeOption = document.querySelector('#provider option[value="claude"]');
      if (claudeOption) { claudeOption.hidden = !claude; claudeOption.disabled = !claude; }
      $('usage-note').textContent = `${claude ? 'Rules and Ollama are free; Claude is billed per request to your Anthropic account.' : 'Local generation: $0 paid API cost.'} ${status.youtube_configured ? 'YouTube discovery is configured.' : 'YouTube discovery needs a server API key.'}`;
      const incoming = sessionStorage.getItem('shorts-seo-brief');
      if (incoming) {
        sessionStorage.removeItem('shorts-seo-brief');
        const data = JSON.parse(incoming);
        $('topic').value = data.topic || ''; $('script').value = data.script || ''; $('meta-title').value = data.topic || '';
        if (['en', 'hi', 'te'].includes(data.language)) $('language').value = data.language;
        tab('metadata');
      }
      scheduleScore();
    } catch (error) { notice(error.message || 'Could not connect to the local server.', true); }
  }
  function brief(component = 'all') {
    const topic = $('topic').value.trim();
    if (topic.length < 2) throw new Error('Enter a video topic with at least two characters.');
    return {topic, primary_keyword: $('primary-keyword').value.trim(), secondary_keywords: values($('secondary-keywords').value),
      script: $('script').value.trim(), category: $('category').value.trim(), audience: $('audience').value.trim(),
      country: $('country').value, language: $('language').value, video_format: $('video-format').value,
      tone: $('tone').value, provider: $('provider').value, count: Number($('title-count').value), variation: state.variation,
      dataset: state.dataset, discover_public_videos: $('public-discovery').checked,
      timed_transcript: state.segments, duration: $('duration').value ? Number($('duration').value) : null,
      component, retain_history: $('retain-history').checked};
  }
  function metadata() {
    return {topic: $('topic').value.trim(), primary_keyword: $('primary-keyword').value.trim() || $('topic').value.trim().slice(0, 100),
      secondary_keywords: values($('secondary-keywords').value), script: $('script').value.trim(), language: $('language').value,
      audience: $('audience').value.trim(), title: $('meta-title').value, description: $('meta-description').value, tags: values($('meta-tags').value)};
  }
  function tab(name) {
    state.tab = name;
    document.querySelectorAll('[data-tab]').forEach(node => { node.classList.toggle('active', node.dataset.tab === name); node.setAttribute('aria-current', node.dataset.tab === name ? 'page' : 'false'); });
    ['keywords', 'titles', 'tags', 'metadata', 'score'].forEach(key => $(key + '-panel').hidden = key !== name && !(name === 'score' && key === 'metadata'));
    const [label, title, subtitle, action] = screens[name];
    $('breadcrumb').textContent = label; $('page-title').textContent = title; $('page-subtitle').textContent = subtitle; $('generate').textContent = action;
  }
  async function generate(action = state.tab, component = 'all') {
    if (state.busy) return;
    if (action === 'score') { await updateScore(); return; }
    try {
      const input = brief(component);
      state.busy = true; $('generate').disabled = true; $('generate').textContent = 'Working…'; $('action-note').textContent = input.provider === 'ollama' ? 'Local AI can take a few minutes; the page remains responsive.' : input.provider === 'claude' ? 'Claude is writing grounded options; this usually takes under a minute.' : 'Analyzing your content locally…'; notice('');
      const paths = {keywords: '/keywords/research', titles: '/titles/generate', tags: '/tags/generate', metadata: '/metadata/generate'};
      const data = await api(paths[action], input);
      applyResult(data, action);
      notice((data.warnings || []).join('\n') || (data.cached ? 'Reused matching local results. Regenerate titles to explore another variation.' : 'Ready. Review the generated content before publishing.'));
      $('provider-status').textContent = data.provider || data.providers?.titles || 'Local text analysis';
      scheduleScore();
    } catch (error) { notice(error.name === 'AbortError' ? 'This request timed out. The local model may still be finishing; try again shortly.' : error.message, true); }
    finally { state.busy = false; $('generate').disabled = false; $('generate').textContent = screens[state.tab][3]; $('action-note').textContent = 'All scores are explainable metadata assessments.'; }
  }
  function applyResult(data, action) {
    if (data.keywords) { state.keywords = data.keywords; renderKeywords(); }
    if (data.primary_keyword && !$('primary-keyword').value) $('primary-keyword').value = data.primary_keyword;
    if (data.titles || data.alternative_titles) { state.titles = data.titles || data.alternative_titles; renderTitles(); }
    if (action === 'metadata' && data.titles?.length) $('meta-title').value = data.titles[0].text;
    if (data.title !== undefined) $('meta-title').value = data.title;
    if (data.description !== undefined) $('meta-description').value = data.description;
    if (data.tags) { state.tags = data.tags.map(value => typeof value === 'string' ? {text: value} : value); syncTags(); }
    for (const [field, id] of [['hashtags', 'hashtags'], ['audience_suggestions', 'audience-output'], ['cta', 'cta-output'], ['chapters', 'chapter-output']]) {
      if (data[field] !== undefined) {
        state.package[field] = data[field];
        $(id).textContent = field === 'chapters' ? (data[field].map(c => c.timestamp + ' ' + c.title).join('\n') || 'No valid chapters. Use long-form format, a duration, and at least three timed sections starting at 00:00 and ten seconds apart.') : Array.isArray(data[field]) ? data[field].join(field === 'hashtags' ? ' ' : '\n') : data[field];
      }
    }
    if (data.source_note) $('source-note').textContent = data.source_note;
    $('discovery').replaceChildren();
    if (data.public_discovery) {
      $('discovery').append(el('h3', '', 'YouTube public discovery'), el('p', 'helper', data.public_discovery.message));
      data.public_discovery.items.forEach(item => { const row = el('div', 'discovery-item'); const link = el('a', '', item.title); link.href = item.url; link.target = '_blank'; link.rel = 'noopener noreferrer'; row.append(link, el('small', '', 'YouTube · ' + item.channel)); $('discovery').append(row); });
    }
  }
  function filteredKeywords() {
    const term = $('keyword-filter').value.toLocaleLowerCase(), intention = $('intent-filter').value, sort = $('keyword-sort').value;
    return state.keywords.filter(row => row.keyword.toLocaleLowerCase().includes(term) && (!intention || row.intent === intention))
      .sort((a, b) => sort === 'competition' ? (a[sort] ?? Infinity) - (b[sort] ?? Infinity) : (b[sort] ?? -1) - (a[sort] ?? -1));
  }
  function renderKeywords() {
    $('keyword-rows').replaceChildren(); $('keyword-empty').hidden = state.keywords.length > 0; $('keyword-table-wrap').hidden = !state.keywords.length;
    filteredKeywords().forEach(row => {
      const tr = el('tr'), first = el('td');
      first.append(el('div', 'keyword-name', row.keyword), el('small', '', row.source + ' · ' + row.data_status.replaceAll('_', ' ')),
        el('small', '', 'Cluster: ' + row.cluster + (row.stale ? ' · Old measurement' : '')));
      first.title = 'Related: ' + row.related_keywords.join(', ') + '\nUpdated: ' + row.updated_at;
      const intentCell = el('td'); intentCell.append(el('span', 'keyword-intent', row.intent)); tr.append(first, intentCell, el('td', '', Math.round(row.relevance) + '%'));
      tr.append(el('td', '', row.demand === null ? 'Unavailable' : row.demand.toLocaleString() + (row.demand_unit === 'relative_index' ? ' index' : '/mo')),
        el('td', '', row.competition === null ? 'Unavailable' : row.competition + '/100'),
        el('td', '', row.trend || 'Unavailable'), el('td', '', row.opportunity === null ? 'Unavailable' : row.opportunity + '/100'));
      const use = el('td'); use.append(button('Use', () => { $('primary-keyword').value = row.keyword; scheduleScore(); notice('Primary keyword updated. Save the project to keep this choice.'); })); tr.append(use); $('keyword-rows').append(tr);
    });
  }
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); notice('Copied to clipboard.'); }
    catch (_) { notice('Clipboard access is unavailable. Select the text and copy it manually.', true); }
  }
  function renderTitles() {
    $('title-results').replaceChildren();
    state.titles.forEach(item => {
      const card = el('article', 'title-card'), head = el('div', 'title-top');
      head.append(el('span', '', item.style + ' · ' + item.source), el('span', 'quality-badge', item.quality_score + '/100'));
      const actions = el('div', 'title-actions'); actions.append(button('Copy', () => copy(item.text)), button('Use title', () => { $('meta-title').value = item.text; tab('metadata'); scheduleScore(); }));
      card.append(head, el('h3', '', item.text), el('p', '', item.explanation.join(' ')), el('small', '', characters(item.text) + ' / 100 characters'), actions); $('title-results').append(card);
    });
  }
  function syncTags() {
    $('meta-tags').value = state.tags.map(tag => tag.text).join(', '); renderTags(); scheduleScore();
  }
  function renderTags() {
    $('tag-results').replaceChildren();
    state.tags.forEach((tag, index) => { const chip = el('span', 'chip', tag.text); if (tag.relevance !== undefined) chip.title = `Source relevance: ${tag.relevance}%`; const remove = button('×', () => { state.tags.splice(index, 1); syncTags(); }, ''); remove.setAttribute('aria-label', 'Remove tag ' + tag.text); chip.append(remove); $('tag-results').append(chip); });
    const count = cost(state.tags.map(tag => tag.text)); $('tag-count').textContent = `${count} / 500 characters, including separators and phrase quotes.`; $('tag-count').classList.toggle('invalid', count > 500);
  }
  function addTag() {
    const text = $('new-tag').value.trim(); if (!text) return;
    if (state.tags.some(tag => tag.text.toLocaleLowerCase() === text.toLocaleLowerCase())) { notice('That tag is already present.', true); return; }
    if (cost([...state.tags.map(tag => tag.text), text]) > 500) { notice('This tag would exceed the 500-character tag budget.', true); return; }
    state.tags.push({text}); $('new-tag').value = ''; syncTags();
  }
  let scoreTimer, scoreRequest = null, scoreSequence = 0;
  function scheduleScore() {
    const titleSize = characters($('meta-title').value), descriptionSize = new TextEncoder().encode($('meta-description').value).length;
    $('title-count-label').textContent = `${titleSize} / 100 characters`; $('title-count-label').classList.toggle('invalid', titleSize > 100);
    $('description-count').textContent = `${descriptionSize.toLocaleString()} / 5,000 UTF-8 bytes`; $('description-count').classList.toggle('invalid', descriptionSize > 5000);
    clearTimeout(scoreTimer); scoreTimer = setTimeout(updateScore, 180);
  }
  async function updateScore() {
    if (!state.csrf) return;
    if (scoreRequest) scoreRequest.abort(); scoreRequest = new AbortController(); const sequence = ++scoreSequence;
    try { const result = await api('/score', metadata(), {controller: scoreRequest, timeout: 15000}); if (sequence === scoreSequence) renderScore(result); }
    catch (error) { if (error.name !== 'AbortError') { $('score-caption').textContent = 'Score unavailable: ' + error.message; } }
  }
  function renderScore(result) {
    state.score = result;
    $('score-value').textContent = Math.round(result.score); $('score-gauge').style.setProperty('--score', result.score); $('score-gauge').setAttribute('aria-valuenow', result.score);
    $('score-class').textContent = result.classification; $('score-caption').textContent = result.confidence === 'limited_source' ? 'Add your script for a stronger alignment check.' : 'Based on your source and current metadata.';
    $('score-breakdown').replaceChildren();
    result.components.forEach(part => { const row = el('div', 'breakdown-row'); row.append(el('span', '', part.name[0].toUpperCase() + part.name.slice(1)), el('strong', '', `${Math.round(part.score * 10) / 10} / ${part.maximum}`)); $('score-breakdown').append(row); });
    $('recommendations').replaceChildren();
    result.recommendations.forEach(item => { const row = el('div', 'recommendation'); row.append(el('span', 'deduction', `${Number(item.deducted.toFixed(2))} points deducted · ${item.field}`), el('h3', '', item.problem), el('p', '', item.suggestion)); $('recommendations').append(row); });
    if (!result.recommendations.length) $('recommendations').append(el('p', '', 'All automated checks passed. A human review is still needed for factual accuracy.'));
  }
  function download(name, data, type = 'application/json') {
    const url = URL.createObjectURL(new Blob([typeof data === 'string' ? data : JSON.stringify(data, null, 2)], {type}));
    const link = el('a'); link.href = url; link.download = name; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function csvCell(value) { let text = value === null ? 'Unavailable' : String(value ?? ''); if (/^[=+@\-\t\r]/.test(text)) text = "'" + text; return '"' + text.replaceAll('"', '""') + '"'; }
  async function library() {
    $('saved-panel').hidden = false;
    try {
      const [projects, history] = await Promise.all([api('/projects'), api('/history')]);
      $('project-list').replaceChildren(); $('history-list').replaceChildren();
      if (!projects.items.length) $('project-list').append(el('p', 'helper', 'No saved projects yet.'));
      projects.items.forEach(item => { const row = el('div', 'saved-row'), label = el('span', '', item.name); label.append(el('small', '', new Date(item.updated_at).toLocaleString())); row.append(label,
        button('Open', async () => { try { const data = await api('/projects/' + item.id); state.projectId = item.id; $('project-name').value = data.name; loadBrief(data.brief); loadMetadata(data.metadata); $('feedback-form').hidden = false; tab('metadata'); $('page-title').scrollIntoView({behavior: 'smooth'}); } catch (error) { notice(error.message, true); } }),
        button('Delete', async () => { if (!confirm('Delete this saved project and its feedback?')) return; try { await api('/projects/' + item.id, undefined, {method: 'DELETE'}); if (state.projectId === item.id) state.projectId = null; await library(); } catch (error) { notice(error.message, true); } })); $('project-list').append(row); });
      if (!history.items.length) $('history-list').append(el('p', 'helper', 'No search history.'));
      history.items.forEach(item => { const row = el('div', 'saved-row'), label = el('span', '', item.topic); label.append(el('small', '', item.action + ' · ' + new Date(item.created_at).toLocaleString())); row.append(label, button('Restore', async () => { try { const data = await api('/history/' + item.id); loadBrief(data.brief); tab(item.action); applyResult(data.result, item.action); scheduleScore(); } catch (error) { notice(error.message, true); } })); $('history-list').append(row); });
    } catch (error) { notice(error.message, true); }
  }
  function loadBrief(data) {
    const mapping = {topic: 'topic', primary_keyword: 'primary-keyword', script: 'script', category: 'category', audience: 'audience', country: 'country', language: 'language', video_format: 'video-format', tone: 'tone', provider: 'provider', count: 'title-count', duration: 'duration'};
    Object.entries(mapping).forEach(([field, id]) => $(id).value = data[field] ?? '');
    $('secondary-keywords').value = (data.secondary_keywords || []).join(', '); $('retain-history').checked = data.retain_history !== false;
    $('public-discovery').checked = data.discover_public_videos || false;
    state.dataset = data.dataset || []; state.segments = data.timed_transcript || []; state.variation = data.variation || 0;
    $('dataset-status').textContent = `${state.dataset.length} imported measurements.`;
  }
  function loadMetadata(data) {
    $('meta-title').value = data.title; $('meta-description').value = data.description;
    $('primary-keyword').value = data.primary_keyword; $('secondary-keywords').value = data.secondary_keywords.join(', ');
    state.tags = data.tags.map(text => ({text})); syncTags();
  }
  async function saveProject(asNew = false) {
    try { const name = $('project-name').value.trim() || $('topic').value.trim(); const payload = {name, brief: brief(), metadata: metadata()};
      const id = asNew ? null : state.projectId;
      const saved = await api('/projects' + (id ? '/' + id : ''), payload, {method: id ? 'PUT' : 'POST'});
      state.projectId = saved.id; $('project-name').value = name; $('feedback-form').hidden = false; notice('Project saved on this PC.'); await library();
    } catch (error) { notice(error.message, true); }
  }
  function setTheme(theme) { document.documentElement.dataset.theme = theme; localStorage.setItem('seo-theme-v2', theme); $('theme-toggle').textContent = theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'; }
  setTheme(localStorage.getItem('seo-theme-v2') || 'light');
  $('theme-toggle').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
  $('mobile-theme').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
  document.querySelectorAll('[data-tab]').forEach(node => node.addEventListener('click', () => tab(node.dataset.tab)));
  $('generate').addEventListener('click', () => generate()); $('show-analyzer').addEventListener('click', () => tab('score'));
  $('regenerate-titles').addEventListener('click', () => { state.variation++; generate('titles'); });
  document.querySelectorAll('[data-regenerate]').forEach(node => node.addEventListener('click', () => { state.variation++; generate('metadata', node.dataset.regenerate); }));
  ['keyword-filter', 'intent-filter', 'keyword-sort'].forEach(id => $(id).addEventListener('input', renderKeywords));
  ['meta-title', 'meta-description', 'topic', 'script', 'primary-keyword', 'secondary-keywords', 'language', 'audience'].forEach(id => $(id).addEventListener('input', scheduleScore));
  $('meta-tags').addEventListener('input', () => { state.tags = values($('meta-tags').value).map(text => ({text})); renderTags(); scheduleScore(); });
  $('add-tag').addEventListener('click', addTag); $('new-tag').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); addTag(); } });
  $('copy-tags').addEventListener('click', () => copy(state.tags.map(tag => tag.text).join(', ')));
  $('copy-package').addEventListener('click', () => copy(`${$('meta-title').value}\n\n${$('meta-description').value}\n\nTags: ${$('meta-tags').value}\n${$('hashtags').textContent}`));
  $('export-keywords').addEventListener('click', () => { if (!state.keywords.length) { notice('Research keywords before exporting.', true); return; } const keys = ['keyword', 'intent', 'relevance', 'demand', 'demand_unit', 'competition', 'trend', 'opportunity', 'cluster', 'source', 'data_status', 'confidence', 'updated_at']; download('keyword-research.csv', '\ufeff' + [keys.map(csvCell).join(','), ...filteredKeywords().map(row => keys.map(key => csvCell(row[key])).join(','))].join('\r\n'), 'text/csv;charset=utf-8'); });
  $('export-all').addEventListener('click', () => { try { download('seo-workspace.json', {brief: brief(), metadata: metadata(), components: state.package, score: state.score, keywords: state.keywords, titles: state.titles}); } catch (error) { notice(error.message, true); } });
  $('optimize').addEventListener('click', async () => { try { const result = await api('/optimize', metadata()); loadMetadata(result.metadata); renderScore(result.after); notice(result.changes.length ? 'Applied fixes to: ' + result.changes.join(', ') + '. Review the result.' : 'No safe mechanical fixes were available. Follow the content recommendations.'); } catch (error) { notice(error.message, true); } });
  $('saved-toggle').addEventListener('click', async () => { await library(); $('saved-panel').scrollIntoView({behavior: 'smooth'}); });
  $('close-saved').addEventListener('click', () => $('saved-panel').hidden = true);
  $('save-project').addEventListener('click', () => saveProject()); $('new-project').addEventListener('click', () => saveProject(true));
  $('clear-history').addEventListener('click', async () => { if (!confirm('Delete local search history? Saved projects will remain.')) return; try { await api('/history', undefined, {method: 'DELETE'}); await library(); } catch (error) { notice(error.message, true); } });
  $('send-feedback').addEventListener('click', async () => { try { await api('/feedback', {project_id: state.projectId, component: 'title', rating: Number($('feedback-rating').value), note: $('feedback-note').value, consent_to_personalization: $('feedback-consent').checked}); notice('Feedback saved locally. No training or performance prediction has been performed.'); } catch (error) { notice(error.message, true); } });
  $('delete-feedback').addEventListener('click', async () => { if (!confirm('Delete all stored creator feedback?')) return; try { await api('/feedback', undefined, {method: 'DELETE'}); notice('Feedback deleted.'); } catch (error) { notice(error.message, true); } });
  $('dataset-file').addEventListener('change', async event => { try { const file = event.target.files[0]; if (!file) return; if (file.size > 1000000) throw new Error('Dataset must be smaller than 1 MB.'); const data = JSON.parse(await file.text()); if (!Array.isArray(data) || data.length > 200) throw new Error('Dataset must be a JSON array of at most 200 measurements.'); state.dataset = data; $('dataset-status').textContent = `${data.length} measurements loaded; server validation happens on research.`; } catch (error) { state.dataset = []; notice(error.message, true); } });
  $('transcript-file').addEventListener('change', async event => { try { const file = event.target.files[0]; if (!file) return; if (file.size > 10000000) throw new Error('Transcript must be smaller than 10 MB.'); const data = JSON.parse(await file.text()); const segments = Array.isArray(data) ? data : data.segments; if (!Array.isArray(segments) || segments.length > 500) throw new Error('Use a transcript with at most 500 segments.'); state.segments = segments.map(({start, end, text}) => ({start, end, text})); if (data.duration) $('duration').value = data.duration; $('script').value = state.segments.map(s => s.text).join(' ').slice(0, 20000); if (['en', 'te', 'hi'].includes(data.language)) $('language').value = data.language; notice('Transcript imported. Set long-form format to generate chapters.'); scheduleScore(); } catch (error) { state.segments = []; notice(error.message, true); } });
  $('unlock-form').addEventListener('submit', event => { event.preventDefault(); start($('access-token').value); });
  start();
})();
