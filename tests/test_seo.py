"""Offline unit, API, persistence, security, multilingual and provider failure tests."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from main import create_app
from seo.generation import chapters, keyword_research, optimize, package, tags, titles
from seo.models import Brief, Metadata
from seo.nlp import contains, language_matches, tag_cost, tokens, utf8_trim
from seo.providers import public_discovery
from seo.scoring import score_metadata
from seo.store import Store

BRIEF = {'topic': 'Python video editing', 'primary_keyword': 'Python video editing',
         'script': 'Learn Python video editing using FFmpeg. Trim a video and add accurate captions. '
                   'Export a vertical video locally. Review the captions before publishing your final clip.',
         'audience': 'Beginner creators'}


class ScoringTests(unittest.TestCase):
    def test_empty_metadata_cannot_earn_points(self):
        self.assertEqual(score_metadata(Metadata())['score'], 0)
        self.assertEqual(score_metadata(Metadata(topic='Python', primary_keyword='Python'))['score'], 0)

    def test_explanation_accounts_for_every_point(self):
        data = Metadata(**BRIEF, title='Python video editing explained', description=BRIEF['script'], tags=['Python video editing'])
        result = score_metadata(data)
        self.assertAlmostEqual(result['score'], sum(row['earned'] for row in result['checks']), places=3)
        self.assertAlmostEqual(100-result['score'], sum(row['deducted'] for row in result['recommendations']), places=3)
        self.assertTrue(all(row['problem'] and row['suggestion'] for row in result['recommendations']))
        self.assertEqual(result, score_metadata(data))

    def test_all_limits_and_unsupported_numbers_are_deducted(self):
        data = Metadata(topic='Python', title='Guaranteed 1000 views ' + 'X'*101,
                        description='తెలుగు '*1000, tags=['tag '*40]*4)
        ids = {r['id'] for r in score_metadata(data)['recommendations']}
        self.assertTrue({'title_limit', 'description_limit', 'tag_limit', 'tag_duplicates', 'numbers'} <= ids)

    def test_byte_limit_not_character_count(self):
        text = 'అ' * 1700
        self.assertGreater(len(text.encode()), 5000)
        self.assertLessEqual(len(utf8_trim(text).encode()), 5000)
        self.assertTrue(any(r['id'] == 'description_limit' for r in score_metadata(Metadata(description=text))['recommendations']))

    def test_keyword_match_requires_word_boundary(self):
        self.assertFalse(contains('cartography', 'art'))
        self.assertTrue(contains('Learn ART today', 'art'))

    def test_custom_weights_are_validated_and_sum_to_100(self):
        weights = {'title': 25, 'keywords': 30, 'description': 20, 'alignment': 20, 'tags': 5}
        result = score_metadata(Metadata(**BRIEF, title='Python video editing'), weights)
        self.assertEqual(sum(r['maximum'] for r in result['checks']), 100)
        with self.assertRaises(ValueError):
            score_metadata(Metadata(), {'title': 100})

    def test_safe_fixes_remove_duplicates_without_inventing_content(self):
        data = Metadata(**BRIEF, title='PYTHON VIDEO EDITING!!!', tags=['Python', 'python', 'unrelated cryptocurrency'])
        result = optimize(data)
        self.assertGreaterEqual(result['after']['score'], result['before']['score'])
        self.assertEqual(result['metadata']['tags'], ['Python'])
        self.assertNotIn('!!!', result['metadata']['title'])
        self.assertEqual(result['metadata']['description'], '')

    def test_realtime_scoring_is_fast_and_repeatable(self):
        data = Metadata(**BRIEF, title='Python video editing explained', description=BRIEF['script'])
        started = time.perf_counter()
        results = [score_metadata(data)['score'] for _ in range(50)]
        self.assertEqual(len(set(results)), 1)
        self.assertLess(time.perf_counter()-started, 3)


class GenerationTests(unittest.TestCase):
    def test_complete_workflow_is_grounded_and_within_limits(self):
        result = package(Brief(**BRIEF))
        self.assertGreaterEqual(len(result['alternative_titles']), 10)
        self.assertLessEqual(len(result['title']), 100)
        self.assertLessEqual(len(result['description'].encode()), 5000)
        self.assertLessEqual(tag_cost(result['tags']), 500)
        self.assertEqual(result['chapters'], [])
        self.assertIn('Trim a video', result['description'])
        self.assertTrue(result['score']['recommendations'])

    def test_telugu_hindi_combining_marks_survive_and_titles_generate(self):
        for language, text in [('te', 'వీడియో ఎడిటింగ్'), ('hi', 'वीडियो एडिटिंग')]:
            with self.subTest(language=language):
                self.assertIn(text.split()[0], tokens(text))
                self.assertTrue(language_matches(text, language))
                result = titles(Brief(topic=text, language=language, count=20))
                self.assertGreaterEqual(len(result['titles']), 10)
                self.assertTrue(all(language_matches(t['text'], language) for t in result['titles']))
                self.assertTrue(all(len(t['text']) <= 100 for t in result['titles']))

    def test_twenty_titles_are_unique_and_regeneration_changes_order(self):
        first = titles(Brief(**BRIEF, count=20))['titles']
        self.assertEqual(len(first), 20)
        self.assertEqual(len({r['text'].casefold() for r in first}), 20)
        alternate = titles(Brief(**BRIEF, variation=5))['titles']
        self.assertNotEqual([r['text'] for r in first[:12]], [r['text'] for r in alternate])

    def test_llm_failure_returns_labeled_rules_not_fake_ai(self):
        provider = Mock()
        provider.generate.side_effect = RuntimeError('secret internal connection error')
        result = titles(Brief(**BRIEF, provider='ollama'), provider)
        self.assertGreaterEqual(len(result['titles']), 10)
        self.assertEqual(result['provider'], 'local_rules')
        self.assertTrue(result['warnings'])
        self.assertNotIn('secret internal', json.dumps(result))
        self.assertEqual(provider.generate.call_count, 2)

    def test_llm_unsupported_numbers_and_bad_evidence_are_rejected(self):
        provider = Mock()
        provider.generate.return_value = {'titles': [
            {'text': 'Python video editing earns 9999 views', 'style': 'search', 'evidence': 'Python video editing'},
            {'text': 'Python video editing wins', 'style': 'search', 'evidence': 'not in this script'}]}
        result = titles(Brief(**BRIEF, provider='ollama'), provider)
        self.assertFalse(any('9999' in r['text'] or r['text'].endswith('wins') for r in result['titles']))

    def test_keyword_measurements_are_unavailable_without_data(self):
        result = keyword_research(Brief(**BRIEF))
        self.assertTrue(all(r['demand'] is None and r['competition'] is None and r['trend'] is None and r['opportunity'] is None for r in result['keywords']))

    def test_llm_cannot_add_an_unsupported_named_entity(self):
        provider = Mock()
        provider.generate.return_value = {'titles': [
            {'text': 'Python video editing with Spielberg', 'style': 'search', 'evidence': 'Python video editing'}]}
        result = titles(Brief(**BRIEF, provider='ollama'), provider)
        self.assertFalse(any('Spielberg' in row['text'] for row in result['titles']))

    def test_dataset_rejects_future_observations_and_restricted_sources(self):
        row = {'keyword': 'Python', 'source': 'Creator dataset', 'measured_on': '2025-01-01'}
        for overrides in [
            {'source': 'YouTube Data API'},
            {'observations': [{'date': '2025-02-01', 'value': 10}]},
            {'measured_on': '2999-01-01'},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValidationError):
                Brief(**BRIEF, dataset=[{**row, **overrides}])

    def test_dataset_provenance_region_and_trends(self):
        row = {'keyword': 'Python video editing', 'source': 'Creator licensed dataset', 'measured_on': '2026-01-01',
               'demand': 100, 'competition': 30, 'country': 'IN', 'language': 'en',
               'observations': [{'date': '2025-10-01', 'value': 50}, {'date': '2025-11-01', 'value': 70}, {'date': '2025-12-01', 'value': 100}]}
        result = keyword_research(Brief(**BRIEF, dataset=[row]))
        matched = next(r for r in result['keywords'] if r['keyword'] == row['keyword'])
        self.assertEqual(matched['data_status'], 'user_supplied_unverified')
        self.assertEqual(matched['trend'], 'rising')
        self.assertIsNotNone(matched['opportunity'])
        other = keyword_research(Brief(**BRIEF, country='US', dataset=[row]))
        self.assertTrue(all(r['demand'] is None for r in other['keywords']))

    def test_tags_exclude_irrelevant_terms_and_count_phrase_quotes(self):
        result = tags(Brief(**BRIEF, secondary_keywords=['mortgage refinance', 'video captions']))
        self.assertNotIn('mortgage refinance', [r['text'] for r in result['tags']])
        self.assertEqual(tag_cost(['video editing', 'python']), len('video editing')+2+1+len('python'))

    def test_chapters_require_true_ordered_times_and_end_duration(self):
        segments = [{'start': i*12, 'end': (i+1)*12, 'text': 'Section ' + str(i)} for i in range(3)]
        brief = Brief(**BRIEF, video_format='long', timed_transcript=segments, duration=36)
        self.assertEqual([c['timestamp'] for c in chapters(brief)], ['00:00', '00:12', '00:24'])
        self.assertEqual(chapters(brief.model_copy(update={'duration': None})), [])
        self.assertEqual(chapters(brief.model_copy(update={'video_format': 'shorts'})), [])
        with self.assertRaises(ValidationError):
            Brief(**BRIEF, timed_transcript=segments[::-1])


class StoreTests(unittest.TestCase):
    def test_migration_persistence_feedback_delete_and_atomic_quota(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'seo.sqlite3'
            store = Store(path)
            item = store.save_project({'name': 'Test', 'brief': BRIEF, 'metadata': {}})
            store = Store(path)
            self.assertEqual(store.project(item['id'])['name'], 'Test')
            feedback = store.feedback({'project_id': item['id'], 'component': 'title', 'rating': 5, 'note': 'Useful', 'consent_to_personalization': False})
            self.assertFalse(feedback['used_for_training'])
            with ThreadPoolExecutor(max_workers=4) as pool:
                decisions = list(pool.map(lambda _: store.reserve('youtube_search', 5), range(12)))
            self.assertEqual(sum(decisions), 5)
            store.delete('projects', item['id'])
            with store.connect() as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM feedback').fetchone()[0], 0)

    def test_youtube_missing_key_and_failure_never_leak_secrets(self):
        with tempfile.TemporaryDirectory() as root:
            store = Store(Path(root)/'seo.sqlite3')
            # Mark .env as already read, so a real key there cannot fill the blanked one (and reach YouTube).
            with patch('claude_ai._env_loaded', True), patch.dict('os.environ', {'YOUTUBE_API_KEY': ''}):
                self.assertEqual(public_discovery(Brief(**BRIEF), store)['status'], 'unavailable')
            with patch.dict('os.environ', {'YOUTUBE_API_KEY': 'SECRET'}), patch('seo.providers.urllib.request.urlopen', side_effect=TimeoutError('SECRET')):
                result = public_discovery(Brief(**BRIEF), store)
                self.assertNotIn('SECRET', json.dumps(result))


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = create_app(output_root=Path(self.temp.name))
        self.client = TestClient(self.app, base_url='http://127.0.0.1')
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        result = self.client.post('/api/seo/session')
        self.assertEqual(result.status_code, 200)
        self.client.headers['X-SEO-CSRF'] = result.json()['csrf_token']

    def post(self, route, data):
        result = self.client.post('/api/seo' + route, json=data)
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    def test_full_creator_workflow_projects_feedback_export_and_history(self):
        keywords = self.post('/keywords/research', BRIEF)
        self.assertTrue(keywords['keywords'])
        self.assertGreaterEqual(len(self.post('/titles/generate', BRIEF)['titles']), 10)
        self.assertTrue(self.post('/tags/generate', BRIEF)['tags'])
        result = self.post('/metadata/generate', BRIEF)
        metadata = {**BRIEF, 'title': result['title'], 'description': result['description'], 'tags': result['tags']}
        score = self.post('/score', metadata)
        self.assertEqual(score['score'], self.post('/score', metadata)['score'])
        self.assertGreaterEqual(self.post('/optimize', metadata)['after']['score'], score['score'])
        response = self.client.post('/api/seo/projects', json={'name': 'First video', 'brief': BRIEF, 'metadata': metadata})
        self.assertEqual(response.status_code, 201)
        identifier = response.json()['id']
        self.assertEqual(self.client.get('/api/seo/projects/' + identifier + '/export').json()['name'], 'First video')
        self.assertEqual(len(self.client.get('/api/seo/history').json()['items']), 4)
        response = self.client.post('/api/seo/feedback', json={'project_id': identifier, 'component': 'title', 'rating': 5})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.client.delete('/api/seo/projects/' + identifier).status_code, 200)
        self.assertEqual(self.client.get('/api/seo/projects/' + identifier).status_code, 404)

    def test_component_regeneration_does_not_regenerate_other_fields(self):
        with patch.object(self.app.state.seo.provider, 'generate') as generation:
            result = self.post('/metadata/generate', {**BRIEF, 'provider': 'ollama', 'component': 'description'})
        generation.assert_not_called()
        self.assertIn('description', result)
        self.assertNotIn('title', result)

    def test_cache_and_history_opt_out(self):
        first = self.post('/keywords/research', {**BRIEF, 'retain_history': False})
        second = self.post('/keywords/research', {**BRIEF, 'retain_history': False})
        self.assertFalse(first['cached']); self.assertTrue(second['cached'])
        self.assertEqual(self.client.get('/api/seo/history').json()['items'], [])

    def test_unauthorized_cross_site_and_csrf_requests_fail(self):
        old = self.client.headers.pop('X-SEO-CSRF')
        self.assertEqual(self.client.get('/api/seo/projects').status_code, 401)
        self.client.headers['X-SEO-CSRF'] = old
        self.assertEqual(self.client.post('/api/seo/score', json={}, headers={'Origin': 'https://evil.example'}).status_code, 403)
        self.assertEqual(self.client.get('/api/seo/history', headers={'Sec-Fetch-Site': 'cross-site'}).status_code, 403)
        self.assertEqual(self.client.delete('/api/seo/history', headers={'Origin': 'https://evil.example'}).status_code, 403)

    def test_optional_workspace_password_is_checked(self):
        with patch.dict('os.environ', {'SEO_ACCESS_TOKEN': 'test-owner-token'}):
            self.assertEqual(self.client.post('/api/seo/session').status_code, 401)
            response = self.client.post('/api/seo/session', headers={'Authorization': 'Bearer test-owner-token'})
            self.assertEqual(response.status_code, 200)
            self.assertNotIn('test-owner-token', response.text)
            self.assertIn('HttpOnly', response.headers['set-cookie'])

    def test_invalid_inputs_unknown_metrics_and_oversize_are_rejected(self):
        for values in ({'topic': ''}, {'language': 'xx'}, {'provider': 'cloud'}, {'count': 99}, {'country': '../../'}, {'live_views': 500}):
            response = self.client.post('/api/seo/keywords/research', json={**BRIEF, **values})
            self.assertEqual(response.status_code, 422, response.text)
        response = self.client.post('/api/seo/score', content=b'x'*2_000_001, headers={'Content-Type': 'application/json'})
        self.assertEqual(response.status_code, 413)

    def test_content_security_and_assets(self):
        response = self.client.get('/seo')
        self.assertEqual(response.status_code, 200)
        self.assertIn("script-src 'self'", response.headers['content-security-policy'])
        self.assertIn('Keyword research', response.text)
        self.assertEqual(self.client.get('/seo-assets/seo.js').status_code, 200)
        self.assertEqual(self.client.get('/seo-assets/secrets.env').status_code, 404)

    def test_rate_limit_and_external_data_are_not_persisted(self):
        external = {'status': 'available', 'items': [{'title': 'Do not store this external title'}]}
        with patch('seo.api.public_discovery', return_value=external):
            result = self.post('/keywords/research', {**BRIEF, 'discover_public_videos': True})
        stored = self.client.get('/api/seo/history/' + result['history_id']).json()
        self.assertNotIn('public_discovery', stored['result'])
        for _ in range(29):
            self.post('/keywords/research', BRIEF)
        self.assertEqual(self.client.post('/api/seo/keywords/research', json=BRIEF).status_code, 429)


if __name__ == '__main__':
    unittest.main()
