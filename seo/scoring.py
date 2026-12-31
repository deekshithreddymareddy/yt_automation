"""Deterministic metadata-quality rubric; never uses platform statistics."""
from __future__ import annotations

import re
from seo.models import Metadata
from seo.nlp import canonical, contains, language_matches, relevance, tag_cost, tokens, unique

VERSION = 'local-quality-1.0'
LABEL = 'Independent metadata quality — not a YouTube score, CTR prediction or ranking guarantee.'
WEIGHTS = {'title': 30, 'keywords': 25, 'description': 25, 'alignment': 15, 'tags': 5}


def score_metadata(data: Metadata, weights=None):
    weights = WEIGHTS if weights is None else weights
    if set(weights) != set(WEIGHTS) or sum(weights.values()) != 100 or any(v <= 0 for v in weights.values()):
        raise ValueError('Scoring weights must contain the five positive components and total 100.')
    title, description, primary = data.title.strip(), data.description.strip(), data.primary_keyword.strip()
    source = data.script.strip() or data.topic.strip()
    reference = data.topic + ' ' + data.script
    rows = []

    def rule(component, key, points, fraction, field, problem, fix, automatic=False):
        maximum = points * weights[component] / WEIGHTS[component]
        if not (title or description or any(data.tags)):
            fraction = 0
        earned = round(maximum * max(0, min(1, fraction)), 3)
        rows.append({'id': key, 'component': component, 'field': field,
                     'earned': earned, 'maximum': maximum, 'deducted': round(maximum-earned, 3),
                     'problem': problem if earned < maximum else None,
                     'suggestion': fix if earned < maximum else None, 'automatic_fix': automatic})

    rule('title', 'title_limit', 8, bool(title) and len(title) <= 100 and not re.search('[<>\r\n]', title), 'title',
         'Title is empty, exceeds 100 characters, or contains unsupported characters.', 'Use a single line of 1–100 characters without angle brackets.', True)
    rule('title', 'title_keyword', 6, contains(title, primary), 'title', 'Primary keyword is missing from the title.', 'Include the primary keyword once, where it reads naturally.')
    title_words = tokens(title, stop=False)
    rule('title', 'title_clarity', 4, bool(title) and 3 <= len(title_words) <= 18, 'title', 'The title is too terse or wordy.', 'Use a clear phrase of roughly 3–18 words describing the actual content.')
    beginner = bool(set(tokens(data.audience)) & {'beginner', 'beginners', 'kids', 'శురువారు', 'शुरुआती'})
    audience_fit = bool(title) and (len(title_words) <= 12 if beginner else relevance(title, reference) >= .3)
    rule('title', 'audience_alignment', 2, audience_fit, 'audience,title',
         'The title may be too complex for beginners or insufficiently connected to the stated content.',
         'For beginners, use a short, concrete title; otherwise align its terms with the source. This is a readability heuristic, not measured audience response.')
    rule('title', 'title_readability', 5, bool(title) and not (title.isupper() or re.search(r'[!?]{2,}', title)), 'title', 'Excessive capitals or repeated punctuation reduce readability.', 'Use normal sentence case and single punctuation.', True)
    hype = bool(re.search(r'\b(guaranteed|100%|cure|secret they|will make you rich|viral guaranteed)\b', title, re.I))
    rule('title', 'title_honesty', 5, bool(title) and not hype, 'title', 'Title is missing or includes an unsupported absolute promise.', 'Replace guarantees with a specific statement supported by your script.')
    rule('keywords', 'keyword_grounding', 10, relevance(primary, reference), 'primary_keyword', 'The primary keyword is not fully supported by the topic or script.', 'Choose a phrase explicitly covered in the content.')
    secondaries = unique(data.secondary_keywords)
    secondary_fit = sum(relevance(k, reference) for k in secondaries)/len(secondaries) if secondaries else (1 if primary else 0)
    rule('keywords', 'secondary_relevance', 7, secondary_fit, 'secondary_keywords', 'Some secondary keywords are unrelated to the source.', 'Remove keywords not discussed in the video.', True)
    # Intent support is based on concrete question/explanation words, not trends.
    question = title.endswith('?')
    rule('keywords', 'intent_alignment', 4, bool(source and title) and (not question or len(tokens(source)) >= 12), 'script', 'There is too little source content to support the question in this title.', 'Provide the explanation or answer in the script.')
    rule('keywords', 'language', 4, language_matches(title + ' ' + description, data.language), 'language', 'Metadata does not contain the selected language script.', 'Write metadata in the selected language; brand names can remain untranslated.')
    desc_bytes = len(description.encode('utf-8'))
    rule('description', 'description_limit', 8, bool(description) and desc_bytes <= 5000 and not re.search('[<>]', description), 'description', 'Description is empty, contains angle brackets, or exceeds the 5,000-byte API limit.', 'Keep a readable summary within 5,000 UTF-8 bytes.', True)
    rule('description', 'opening_keyword', 5, contains(description[:250], primary), 'description', 'The opening does not mention the primary keyword.', 'Introduce the primary topic naturally in the first paragraph.')
    rule('description', 'summary', 6, min(1, len(tokens(description, stop=False))/35) if description else 0, 'description', 'Description gives little context about the video.', 'Add a grounded summary of the key points; aim for at least 35 words when appropriate.')
    cta = bool(re.search(r'\b(comment|subscribe|share|tell|watch)\b|చెప్పండి|పంచుకోండి|కామెంట్|बताएं|बताएँ|साझा|कमेंट', description, re.I))
    rule('description', 'cta', 3, cta, 'description', 'No clear next step for the viewer.', 'Add one relevant call to action, such as a question for comments.')
    phrase = canonical(primary)
    repetitions = canonical(description).count(phrase) if phrase else 0
    rule('description', 'stuffing', 3, bool(description) and repetitions <= max(3, len(tokens(description, stop=False))//35), 'description', 'The description is empty or repeats the primary keyword excessively.', 'Remove repeated keyword blocks and write natural sentences.')
    alignment = (relevance(title, source) + relevance(description, source))/2 if source else 0
    rule('alignment', 'source_alignment', 10, alignment, 'script', 'Some metadata terms are not supported by the source, or no script was provided.', 'Provide the actual script and remove unsupported claims. Lexical matching cannot verify facts.')
    unsupported_numbers = set(re.findall(r'\d+(?:\.\d+)?', title + ' ' + description)) - set(re.findall(r'\d+(?:\.\d+)?', reference))
    rule('alignment', 'numbers', 5, bool(source) and not unsupported_numbers, 'title,description', 'Metadata contains numbers absent from the source, or source evidence is missing.', 'Remove unsupported counts, dates and percentages or provide their source.')
    tags = [t.strip() for t in data.tags if t.strip()]
    rule('tags', 'tag_relevance', 2, sum(relevance(t, reference) for t in tags)/len(tags) if tags else 0, 'tags', 'Some tags do not match the source.', 'Keep only specific tags relevant to the content.', True)
    rule('tags', 'tag_duplicates', 1, bool(tags) and len(tags) == len(unique(tags)), 'tags', 'Tags are missing or duplicated.', 'Remove case-insensitive duplicate tags.', True)
    rule('tags', 'tag_limit', 1, tag_cost(tags) <= 500 and all('<' not in t and '>' not in t for t in tags), 'tags', 'Tags exceed the 500-character budget or include angle brackets.', 'Trim tags, counting commas and quotes around phrases.', True)
    rule('tags', 'tag_presence', 1, bool(tags), 'tags', 'No supporting tags are present.', 'Add a small number of relevant tags. Tags are a minor discovery signal.')
    parts = {key: round(sum(r['earned'] for r in rows if r['component'] == key), 3) for key in weights}
    total = round(sum(parts.values()), 3)
    classification = 'Poor' if total < 40 else 'Needs improvement' if total < 60 else 'Good' if total < 80 else 'Excellent' if total < 90 else 'Highly optimized'
    return {'score': total, 'classification': classification, 'version': VERSION, 'label': LABEL,
            'components': [{'name': key, 'score': parts[key], 'maximum': weights[key]} for key in weights],
            'checks': rows, 'recommendations': [r for r in rows if r['deducted'] > 0],
            'limits': {'title_characters': len(title), 'title_max': 100, 'description_bytes': desc_bytes,
                       'description_max_bytes': 5000, 'tag_characters': tag_cost(tags), 'tags_max': 500},
            'confidence': 'limited_source' if not data.script else 'heuristic',
            'limitations': ['Lexical and curated concept matching; not an embedding model or factual verifier.',
                            'Audience fit and content quality still require creator review.']}
