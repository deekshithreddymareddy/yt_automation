"""Authenticated loopback API for a single local creator workspace."""
from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from local_runtime import ROOT
from seo.generation import COPY, chapters, description, keyword_research, package, tags, titles, optimize
from seo.models import Brief, Feedback, Metadata, Project
from claude_ai import claude_allowed, setting
from seo.providers import ClaudeProvider, LocalProvider, public_discovery
from seo.scoring import score_metadata, WEIGHTS
from seo.store import Store


class SEOService:
    def __init__(self, output_root, *, workspace_root=None):
        self.store = Store((workspace_root or output_root) / 'seo' / 'workspace.sqlite3')
        self.provider = LocalProvider(output_root)
        self.claude = ClaudeProvider()
        self.sessions = {}
        self.rates = defaultdict(deque)
        self.cache = {}
        self.lock = threading.RLock()
        self.generation = threading.BoundedSemaphore(2)
        self.weights = dict(WEIGHTS)
        override = os.environ.get('SEO_SCORE_WEIGHTS')
        if override:
            self.weights = json.loads(override)
            score_metadata(Metadata(), self.weights)  # Validate config at startup.

    def rate(self, key, limit):
        now = time.monotonic()
        with self.lock:
            queue = self.rates[key]
            while queue and queue[0] <= now - 60:
                queue.popleft()
            if len(queue) >= limit:
                raise HTTPException(429, 'Too many requests. Wait a minute before trying again.', headers={'Retry-After': '60'})
            queue.append(now)

    def authorize(self, request):
        cookie = request.cookies.get('seo_session', '')
        token = request.headers.get('x-seo-csrf', '')
        with self.lock:
            expires = self.sessions.get(cookie, 0)
        if expires < time.monotonic() or not cookie or not hmac.compare_digest(cookie, token):
            raise HTTPException(401, 'Open the SEO dashboard to establish a local session.')
        self.rate('api', 300)

    def provider_for(self, brief):
        return self.claude if brief.provider == 'claude' else self.provider

    def run(self, action, brief):
        self.rate('generate', 30)
        fingerprint = hashlib.sha256((action + brief.model_dump_json() + str(self.weights)).encode()).hexdigest()
        if not brief.discover_public_videos:
            with self.lock:
                cached = self.cache.get(fingerprint)
                if cached and cached[0] > time.monotonic():
                    return {**deepcopy(cached[1]), 'cached': True}
        if not self.generation.acquire(blocking=False):
            raise HTTPException(429, 'Two SEO jobs are already running. Try again shortly.')
        started, failed = time.perf_counter(), False
        try:
            if action == 'keywords':
                result = keyword_research(brief)
                if brief.discover_public_videos:
                    result['public_discovery'] = public_discovery(brief, self.store)
            elif action == 'titles':
                result = titles(brief, self.provider_for(brief))
            elif action == 'tags':
                result = tags(brief)
            elif brief.component == 'all':
                result = package(brief, self.provider_for(brief))
            elif brief.component == 'description':
                result = {'description': description(brief), 'provider': 'extractive_local'}
            elif brief.component == 'titles':
                result = titles(brief, self.provider_for(brief))
            elif brief.component == 'tags':
                result = tags(brief)
            elif brief.component == 'keywords':
                result = keyword_research(brief)
            elif brief.component == 'chapters':
                result = {'chapters': chapters(brief)}
            elif brief.component == 'hashtags':
                from seo.nlp import tokens
                result = {'hashtags': ['#' + ''.join(tokens(row['text'], stop=False)) for row in tags(brief)['tags'][:3]]}
            elif brief.component == 'cta':
                result = {'cta': COPY[brief.language]['cta']}
            else:
                result = {'audience_suggestions': [f'Write for {brief.audience}.', f'Use context relevant to {brief.country}.']}
            if 'score' in result:
                result['score'] = score_metadata(Metadata(topic=brief.topic, script=brief.script,
                    primary_keyword=result['primary_keyword'], secondary_keywords=brief.secondary_keywords,
                    language=brief.language, audience=brief.audience, title=result['title'], description=result['description'], tags=result['tags']), self.weights)
            result.update(cached=False, request_id=uuid4().hex)
            if brief.retain_history:
                saved = deepcopy(result)
                saved.pop('public_discovery', None)  # YouTube API snippets never enter storage or caches.
                result['history_id'] = self.store.save_history(action, brief.topic,
                    {'brief': brief.model_dump(mode='json'), 'result': saved})
            if not brief.discover_public_videos:
                with self.lock:
                    if len(self.cache) >= 128:
                        self.cache.pop(next(iter(self.cache)))
                    self.cache[fingerprint] = (time.monotonic()+900, deepcopy(result))
            return result
        except HTTPException:
            failed = True
            raise
        except Exception:
            failed = True
            raise HTTPException(503, 'SEO processing failed. Check the local model or input and retry. Your saved projects were not replaced.') from None
        finally:
            self.generation.release()
            self.store.record('seo_' + action, time.perf_counter()-started, failed)


def install_seo(app):
    router = APIRouter(prefix='/api/seo')

    def service(request: Request):
        instance = request.app.state.seo
        instance.authorize(request)
        return instance

    @router.post('/session')
    def session(request: Request, response: Response):
        instance = request.app.state.seo
        instance.rate('session', 30)
        if request.headers.get('sec-fetch-site') == 'cross-site':
            raise HTTPException(403, 'Open the dashboard directly from the local server.')
        configured = os.environ.get('SEO_ACCESS_TOKEN', '')
        supplied = request.headers.get('authorization', '').removeprefix('Bearer ')
        if configured and not hmac.compare_digest(configured, supplied):
            raise HTTPException(401, 'This workspace requires its configured access token.')
        token = secrets.token_urlsafe(32)
        with instance.lock:
            instance.sessions = {key: expires for key, expires in instance.sessions.items() if expires > time.monotonic()}
            if len(instance.sessions) >= 100:
                instance.sessions.pop(next(iter(instance.sessions)))
            instance.sessions[token] = time.monotonic() + 86400
        response.set_cookie('seo_session', token, httponly=True, samesite='strict',
                            secure=request.url.scheme == 'https' or bool(getattr(request.app.state, 'public_origin', '')),
                            max_age=86400, path='/api/seo')
        return {'csrf_token': token, 'mode': 'single_owner_local', 'expires_in': 86400}

    @router.get('/status')
    def status(instance=Depends(service)):
        claude = claude_allowed()
        return {'providers': ['rules', 'ollama'] + (['claude'] if claude else []), 'default_provider': 'rules',
                'youtube_configured': bool(setting('YOUTUBE_API_KEY')),
                'paid_api_cost_usd': 0,
                'cost_note': ('Rules and Ollama are free; the Claude provider is billed per request to your Anthropic account.'
                              if claude else 'No paid generation API. Local compute/electricity are not metered.'),
                'youtube_budget_calls_per_day': int(os.environ.get('SEO_YOUTUBE_DAILY_SEARCH_LIMIT', '50')),
                'weights': instance.weights, 'history_retention_days': 30,
                'usage': instance.store.usage()}

    @router.post('/keywords/research')
    def research(body: Brief, instance=Depends(service)):
        return instance.run('keywords', body)

    @router.post('/titles/generate')
    def generate_titles(body: Brief, instance=Depends(service)):
        return instance.run('titles', body)

    @router.post('/tags/generate')
    def generate_tags(body: Brief, instance=Depends(service)):
        return instance.run('tags', body)

    @router.post('/metadata/generate')
    def generate_metadata(body: Brief, instance=Depends(service)):
        return instance.run('metadata', body)

    @router.post('/score')
    def score(body: Metadata, instance=Depends(service)):
        return score_metadata(body, instance.weights)

    @router.post('/optimize')
    def optimize_metadata(body: Metadata, instance=Depends(service)):
        result = optimize(body)
        result['before'] = score_metadata(body, instance.weights)
        result['after'] = score_metadata(Metadata.model_validate(result['metadata']), instance.weights)
        if result['after']['score'] < result['before']['score']:
            result.update(metadata=body.model_dump(), after=result['before'], changes=[])
        return result

    @router.get('/history')
    def history(instance=Depends(service)):
        return {'items': instance.store.history()}

    @router.get('/history/{identifier}')
    def history_item(identifier: str, instance=Depends(service)):
        item = instance.store.history_item(identifier)
        if item is None:
            raise HTTPException(404, 'History item not found.')
        return item

    @router.delete('/history')
    def clear_history(instance=Depends(service)):
        instance.store.delete('history')
        with instance.lock:
            instance.cache.clear()
        return {'deleted': True}

    @router.get('/projects')
    def projects(instance=Depends(service)):
        return {'items': instance.store.projects()}

    @router.post('/projects', status_code=201)
    def create_project(body: Project, instance=Depends(service)):
        return instance.store.save_project(body.model_dump(mode='json'))

    @router.get('/projects/{identifier}')
    def project(identifier: str, instance=Depends(service)):
        result = instance.store.project(identifier)
        if result is None:
            raise HTTPException(404, 'Project not found.')
        return result

    @router.put('/projects/{identifier}')
    def update_project(identifier: str, body: Project, instance=Depends(service)):
        result = instance.store.save_project(body.model_dump(mode='json'), identifier)
        if result is None:
            raise HTTPException(404, 'Project not found.')
        return result

    @router.delete('/projects/{identifier}')
    def delete_project(identifier: str, instance=Depends(service)):
        instance.store.delete('projects', identifier)
        return {'deleted': True}

    @router.get('/projects/{identifier}/export')
    def export(identifier: str, instance=Depends(service)):
        result = instance.store.project(identifier)
        if result is None:
            raise HTTPException(404, 'Project not found.')
        return JSONResponse(result, headers={'Content-Disposition': 'attachment; filename="seo-project.json"'})

    @router.post('/feedback', status_code=201)
    def feedback(body: Feedback, instance=Depends(service)):
        result = instance.store.feedback(body.model_dump())
        if result is None:
            raise HTTPException(404, 'Project not found.')
        return result

    @router.delete('/feedback')
    def clear_feedback(instance=Depends(service)):
        instance.store.delete('feedback')
        return {'deleted': True}

    app.include_router(router)

    @app.get('/seo')
    async def dashboard():
        return FileResponse(ROOT / 'static/seo.html', headers={'Cache-Control': 'no-cache'})

    @app.get('/seo-assets/{name}')
    async def seo_asset(name: str):
        if name not in ('seo.js', 'seo.css'):
            raise HTTPException(404, 'Asset not found.')
        return FileResponse(ROOT / 'static' / name, headers={'Cache-Control': 'no-cache'})
