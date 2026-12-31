"""Grounded multilingual generation with transparent offline and local-model modes."""
from __future__ import annotations

from datetime import date
import json
import math
import re

from seo.models import Brief, Metadata
from seo.nlp import canonical, clean, contains, extract, fit_tags, intent, language_matches, relevance, similarity, tag_cost, tokens, unique, utf8_trim
from seo.scoring import score_metadata
from seo.store import now

COPY = {
 'en': {'guide':'A closer look', 'explain':'explained', 'question':'What should you know about', 'learn':'Understanding',
        'summary':'In this video', 'cta':'What would you like to explore next? Tell us in the comments.',
        'formats':['{k}: explained clearly','Understanding {k}','{k}: a closer look','What should you know about {k}?',
                   '{k}: the key ideas','Exploring {k}','{k}: from the video','A guide to {k}',
                   'Let’s talk about {k}','{k}: questions worth asking','The story behind {k}','{k}: useful context',
                   '{k}: the main takeaways','Getting to know {k}','{k}: a practical overview','Inside {k}',
                   '{k}: the discussion','Making sense of {k}','{k}: what the video covers','A fresh look at {k}']},
 'hi': {'guide':'एक नज़र', 'explain':'की जानकारी', 'question':'क्या आप जानते हैं', 'learn':'समझें',
        'summary':'इस वीडियो में', 'cta':'आप आगे क्या जानना चाहते हैं? कमेंट में बताएं।',
        'formats':['{k}: आसान जानकारी','{k} को समझें','{k}: एक नज़र','{k} के बारे में क्या जानना चाहिए?',
                   '{k}: मुख्य बातें','{k} की पड़ताल','{k}: वीडियो की चर्चा','{k} की गाइड',
                   'आइए बात करें: {k}','{k}: ज़रूरी सवाल','{k} की कहानी','{k}: उपयोगी जानकारी',
                   '{k}: सीखने वाली बातें','{k} से परिचय','{k}: एक अवलोकन','{k} के बारे में जानें',
                   '{k}: खुलकर चर्चा','{k} को जानने का तरीका','{k}: वीडियो में क्या है?','{k}: एक नया नज़रिया']},
 'te': {'guide':'ఒక అవలోకనం', 'explain':'వివరణ', 'question':'ఏం తెలుసుకోవాలి', 'learn':'తెలుసుకుందాం',
        'summary':'ఈ వీడియోలో', 'cta':'తర్వాత ఏ విషయం తెలుసుకోవాలనుకుంటున్నారు? కామెంట్‌లో చెప్పండి.',
        'formats':['{k}: సులభమైన వివరణ','{k} గురించి తెలుసుకుందాం','{k}: ఒక అవలోకనం','{k} గురించి ఏం తెలుసుకోవాలి?',
                   '{k}: ముఖ్యమైన విషయాలు','{k} గురించి అన్వేషణ','{k}: వీడియోలో చర్చ','{k} గురించి మార్గదర్శిని',
                   '{k} గురించి మాట్లాడుకుందాం','{k}: ముఖ్యమైన ప్రశ్నలు','{k} వెనుక కథ','{k}: ఉపయోగకరమైన సమాచారం',
                   '{k}: నేర్చుకునే విషయాలు','{k} పరిచయం','{k}: పూర్తి అవగాహన కోసం','{k} గురించి తెలుసుకోండి',
                   '{k}: విషయంపై చర్చ','{k} ను అర్థం చేసుకుందాం','{k}: వీడియోలో ఏముంది?','{k}: కొత్త దృక్కోణం']},
}
STYLES = ['search-optimized', 'educational', 'professional', 'question-based', 'educational',
          'high-curiosity', 'professional', 'educational', 'entertainment', 'question-based',
          'storytelling', 'professional', 'educational', 'high-curiosity', 'professional',
          'high-curiosity', 'emotional', 'educational', 'shorts-specific', 'entertainment']


def source_text(brief):
    return brief.topic + '\n' + brief.script


def keyword_research(brief: Brief):
    primary = brief.primary_keyword or clean(brief.topic)[:100]
    copy = COPY[brief.language]
    ideas = unique([primary, *brief.secondary_keywords, *extract(source_text(brief), 25),
                    f'{primary} {copy["explain"]}', f'{copy["learn"]} {primary}',
                    f'{copy["question"]} {primary}?'])[:40]
    datasets = {canonical(row.keyword): row for row in brief.dataset
                if row.country == brief.country and row.language == brief.language}
    ideas = unique(ideas + [row.keyword for row in datasets.values()])[:80]
    rows = []
    for idea in ideas:
        match = datasets.get(canonical(idea))
        fit = round(100 * relevance(idea, source_text(brief)), 1)
        trend, opportunity = None, None
        if match and len(match.observations) >= 3:
            first, last = match.observations[0].value, match.observations[-1].value
            change = (last-first)/max(1, first)
            trend = 'rising' if change > .1 else 'falling' if change < -.1 else 'stable'
        if match and match.demand is not None and match.competition is not None:
            demand_signal = min(1, math.log1p(match.demand)/math.log1p(100000)) if match.unit == 'monthly_searches' else min(1, match.demand/100)
            opportunity = round(100 * demand_signal * (1-match.competition/100) * fit/100, 1)
        cluster = next((row['cluster'] for row in rows if similarity(idea, row['keyword']) >= .6), idea)
        rows.append({'keyword': idea, 'demand': match.demand if match else None,
                     'demand_unit': match.unit if match else None, 'competition': match.competition if match else None,
                     'intent': intent(idea), 'trend': trend, 'relevance': fit, 'opportunity': opportunity,
                     'cluster': cluster, 'related_keywords': [], 'source': match.source if match else 'Local text analysis',
                     'data_status': 'user_supplied_unverified' if match else 'generated_idea',
                     'confidence': 'unverified_dataset' if match else 'heuristic', 'updated_at': match.measured_on.isoformat() if match else now(),
                     'stale': bool(match and (date.today()-match.measured_on).days > 90)})
    for row in rows:
        row['related_keywords'] = [other['keyword'] for other in sorted(rows,
            key=lambda other: -similarity(row['keyword'], other['keyword'])) if other is not row][:4]
    return {'keywords': sorted(rows, key=lambda row: (-row['relevance'], row['keyword'])),
            'primary_keyword': primary, 'country': brief.country, 'language': brief.language,
            'method': 'Unicode phrase extraction, curated concepts and lexical clustering',
            'limitations': ['Generated ideas are not measured searches.',
                           'Demand, competition and trends are unavailable without a matching regional dataset.',
                           'Imported measurements and calculated opportunity are unverified; opportunity is a heuristic, not a ranking forecast.']}


def metadata_input(brief, **fields):
    return Metadata(topic=brief.topic, script=brief.script, primary_keyword=brief.primary_keyword or brief.topic[:100],
                    secondary_keywords=brief.secondary_keywords, language=brief.language, audience=brief.audience, **fields)


def title_valid(text, brief):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 100 or re.search(r'[<>\r\n]', text):
        return False
    if not language_matches(text, brief.language):
        return False
    if set(re.findall(r'\d+', text)) - set(re.findall(r'\d+', source_text(brief))):
        return False
    if re.search(r'guaranteed|100%|will make you rich|viral guaranteed', text, re.I):
        return False
    return relevance(text, source_text(brief)) >= .18


def grounded_ai_title(text, brief):
    """Conservative vocabulary gate in addition to exact evidence and numbers.

    Prefer falling back to a grounded template over inventing a named entity,
    outcome or promise. This is deliberately stricter than a semantic model.
    """
    allowed = set(tokens(source_text(brief)))
    allowed.update(tokens(' '.join(COPY[brief.language]['formats']).replace('{k}', '')))
    allowed.update(tokens('simple quick practical overview beginners basics learn learning tips step guide tutorial shorts'))
    return not (set(tokens(text)) - allowed)


def titles(brief, provider=None):
    copy = COPY[brief.language]
    keyword = clean(brief.primary_keyword or brief.topic)[:65].rstrip()
    # Shortening is word-aware for English; Indic combining marks stay intact.
    if len(keyword) == 65 and ' ' in keyword:
        keyword = keyword.rsplit(' ', 1)[0]
    candidates, warnings, origin = [], [], 'local_rules'
    if brief.provider in ('ollama', 'claude') and provider:
        prompt_data = brief.model_dump(include={'topic', 'primary_keyword', 'secondary_keywords', 'script',
            'language', 'audience', 'category', 'tone', 'video_format', 'count', 'variation'}, mode='json')
        # Claude reads long scripts whole; the small local model needs a short excerpt.
        source_limit = 60000 if brief.provider == 'claude' else 4000 if brief.language == 'en' else 1500
        if len(prompt_data['script']) > source_limit:
            prompt_data['script'] = prompt_data['script'][:source_limit]
            warnings.append('The AI model used the beginning of the script to fit its context window. All rules-based checks use the full provided source.')
        schema = {'type': 'object', 'properties': {'titles': {'type': 'array', 'minItems': 10, 'maxItems': 20,
                  'items': {'type': 'object', 'properties': {'text': {'type': 'string'}, 'style': {'type': 'string'},
                   'evidence': {'type': 'string'}}, 'required': ['text', 'style', 'evidence']}}}, 'required': ['titles']}
        for attempt in range(2):
            try:
                payload = provider.generate('Generate ' + str(brief.count) + ' distinct, grounded title options. '
                    'Each title must have <=100 characters, use the requested language and tone, and quote supporting source text in evidence. '
                    'Do not assert trending status. '
                    + ('Previous output did not pass validation. Use only source words plus simple editorial wording, and quote exact source text. ' if attempt else '')
                    + 'Input:\n' + json.dumps(prompt_data, ensure_ascii=False), schema)
                values = payload.get('titles', [])
                if not isinstance(values, list):
                    raise ValueError('Invalid title list.')
                for item in values[:20]:
                    if not isinstance(item, dict):
                        continue
                    evidence = item.get('evidence', '')
                    if (isinstance(evidence, str) and len(evidence) >= 3 and contains(source_text(brief), evidence)
                            and title_valid(item.get('text'), brief) and grounded_ai_title(item['text'], brief)):
                        style = item.get('style') if item.get('style') in STYLES else 'search-optimized'
                        candidates.append({'text': item['text'].strip(), 'style': style,
                                           'evidence': evidence, 'source': brief.provider})
                if len(unique(c['text'] for c in candidates)) >= brief.count:
                    origin = brief.provider; break
            except (RuntimeError, ValueError, OSError, TypeError):
                if attempt == 1:
                    warnings.append('The AI model was unavailable or failed validation. Grounded rule-based alternatives are included.')
        if candidates:
            origin = brief.provider + '_with_validation'
        if len(unique(c['text'] for c in candidates)) < brief.count and not warnings:
            warnings.append('Some AI suggestions did not pass grounding or uniqueness checks; local templates fill the remaining options.')
    formats = list(enumerate(copy['formats']))
    preferred = {'professional': {'professional', 'search-optimized', 'educational'},
                 'friendly': {'educational', 'question-based', 'storytelling'},
                 'energetic': {'entertainment', 'high-curiosity', 'shorts-specific'}}.get(brief.tone, set())
    if preferred:
        formats.sort(key=lambda item: STYLES[item[0]] not in preferred)
    offset = brief.variation % len(formats)
    formats = formats[offset:] + formats[:offset]
    for i, template in formats:
        text = template.format(k=keyword)
        if len(text) > 100:
            text = keyword[:max(1, 100-len(template.format(k='')))].rstrip() + template.format(k='')
        if title_valid(text, brief):
            candidates.append({'text': text, 'style': STYLES[i], 'evidence': keyword,
                               'source': 'local_rules'})
    selected, keys = [], set()
    for item in candidates:
        key = canonical(item['text'])
        # Compare complete strings. Common topic terms alone do not make two
        # differently phrased titles duplicates.
        from difflib import SequenceMatcher
        if key in keys or any(SequenceMatcher(None, key, canonical(v['text'])).ratio() > .94 for v in selected):
            continue
        keys.add(key)
        score = score_metadata(metadata_input(brief, title=item['text']))
        checks = [r for r in score['checks'] if r['component'] == 'title']
        value = round(sum(r['earned'] for r in checks)/30*100, 1)
        item.update(quality_score=value, explanation=[r['suggestion'] for r in checks if r['deducted']] or
                    ['Within the title limit, readable, and contains the primary keyword.'],
                    audience_note=f'Review suitability for {brief.audience}; audience response is not predicted.')
        selected.append(item)
        if len(selected) >= brief.count:
            break
    if len(selected) < brief.count:
        warnings.append(f'Only {len(selected)} unique grounded titles passed validation; shorten the topic or provide more source text for additional options.')
    return {'titles': sorted(selected, key=lambda item: -item['quality_score']), 'provider': origin,
            'warnings': warnings, 'score_label': 'Independent title metadata quality; not predicted CTR.',
            'unsupported_styles': ['Trending-topic titles require verified, relevant trend evidence.']}


def tags(brief):
    primary = brief.primary_keyword or brief.topic[:100]
    candidates = unique([primary, *brief.secondary_keywords, *extract(source_text(brief), 35)])
    ranked = sorted([{'text': t, 'relevance': round(relevance(t, source_text(brief))*100, 1),
                       'kind': 'primary' if canonical(t) == canonical(primary) else 'related'}
                     for t in candidates if relevance(t, source_text(brief)) >= .45], key=lambda row: -row['relevance'])
    chosen = fit_tags([r['text'] for r in ranked])[:25]
    return {'tags': [r for r in ranked if r['text'] in chosen], 'characters': tag_cost(chosen), 'limit': 500,
            'note': 'Tags are a supporting discovery signal. Spelling variants are included only when present in your source.'}


def chapters(brief):
    if brief.video_format == 'shorts' or not brief.timed_transcript or brief.duration is None:
        return []
    candidates = []
    for segment in brief.timed_transcript:
        start = int(segment.start)
        if not candidates:
            if start != 0:
                return []
        elif start - candidates[-1]['seconds'] < 10:
            continue
        if brief.duration-start < 10:
            continue
        stamp = f'{start//3600}:{start//60%60:02}:{start%60:02}' if start >= 3600 else f'{start//60:02}:{start%60:02}'
        candidates.append({'seconds': start, 'timestamp': stamp, 'title': clean(segment.text)[:80], 'source': 'timed_transcript'})
    return candidates if len(candidates) >= 3 else []


def description(brief):
    copy = COPY[brief.language]
    primary = brief.primary_keyword or brief.topic[:100]
    sentences = [clean(s) for s in re.split(r'(?<=[.!?।])\s+|\n+', brief.script) if s.strip()]
    ranked = sorted(enumerate(sentences), key=lambda pair: -relevance(primary, pair[1]))
    # Variation changes the extractive subset only; it never paraphrases facts.
    if len(ranked) > 5 and brief.variation:
        offset = brief.variation % (len(ranked)-4)
        ranked = ranked[offset:offset+5]
    else:
        ranked = ranked[:5]
    summary = ' '.join(s for _, s in sorted(ranked))[:2500] or clean(brief.topic)
    content = f'{copy["summary"]}: {primary}.\n\n{summary}\n\n{copy["cta"]}'
    return utf8_trim(content.replace('<', '').replace('>', ''))


def package(brief, provider=None):
    research = keyword_research(brief)
    generated_titles = titles(brief, provider)
    tag_result = tags(brief)
    tag_values = [row['text'] for row in tag_result['tags']]
    title = generated_titles['titles'][0]['text'] if generated_titles['titles'] else brief.topic[:100]
    desc = description(brief)
    chapter_values = chapters(brief)
    if chapter_values:
        desc = utf8_trim(desc + '\n\n' + '\n'.join(c['timestamp'] + ' ' + c['title'] for c in chapter_values))
    hashtags = ['#' + ''.join(tokens(t, stop=False)) for t in tag_values[:3]]
    metadata = metadata_input(brief, title=title, description=desc, tags=tag_values)
    return {'primary_keyword': research['primary_keyword'],
            'secondary_keywords': [r['keyword'] for r in research['keywords'] if r['keyword'] != research['primary_keyword']][:8],
            'title': title, 'alternative_titles': generated_titles['titles'], 'description': desc, 'tags': tag_values,
            'hashtags': hashtags, 'audience_suggestions': [f'Write for {brief.audience}.', f'Use examples relevant to {brief.country}; regional demand is not inferred.'],
            'search_intent': intent(brief.topic), 'cta': COPY[brief.language]['cta'], 'chapters': chapter_values,
            'score': score_metadata(metadata), 'warnings': generated_titles['warnings'],
            'providers': {'titles': generated_titles['provider'], 'description': 'extractive_local', 'tags': 'local_nlp'},
            'source_note': 'Description sentences are extracted from your source. Check accuracy before publishing.'}


def optimize(data: Metadata):
    before = score_metadata(data)
    title = clean(data.title.replace('<', '').replace('>', ''))[:100]
    title = re.sub(r'([!?])\1+', r'\1', title)
    if title.isupper():
        title = title.capitalize()
    description_value = utf8_trim(data.description.replace('<', '').replace('>', ''))
    source = data.topic + ' ' + data.script
    kept = fit_tags(t for t in data.tags if relevance(t, source) >= .45)
    secondary = unique(t for t in data.secondary_keywords if relevance(t, source) >= .45)
    result = data.model_copy(update={'title': title, 'description': description_value, 'tags': kept, 'secondary_keywords': secondary})
    after = score_metadata(result)
    # Never silently trade away a better metadata score.
    if after['score'] < before['score']:
        result, after = data, before
    return {'metadata': result.model_dump(), 'before': before, 'after': after,
            'changes': [field for field in ('title', 'description', 'tags', 'secondary_keywords') if getattr(result, field) != getattr(data, field)],
            'note': 'Only mechanical fixes applied. Content claims require your review.'}
