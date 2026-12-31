"""musicbank.py with fake bank indexes, fake user packs and fake synth beds in a temporary folder.

No audio is decoded (the conversion step is a fake), no model, no network, no Claude. Each test builds its own
tree:  <tmp>/assets/music_bank/index.json (+ bed files), <tmp>/assets/music/<mood>/..., <tmp>/outputs/history/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import musicbank  # noqa: E402
from musicbank import MusicBank  # noqa: E402


def bed(bed_id, mood='dread', *, setting=None, palette=(), pulse='none', energy=2, duration=150.0, clap=0.4,
        status=None, licence=None, file=None, sha=None, extra_tags=None):
    tags = {'setting': setting, 'palette': list(palette), 'pulse': pulse, 'energy': energy}
    if extra_tags:
        tags['tags'] = extra_tags
    entry = {'id': bed_id, 'file': file or f'{mood}/{bed_id}.flac', 'mood': mood, 'tags': tags,
             'duration': duration, 'loop_point': [12.5, 140.0], 'clap': clap, 'sha256': sha or f'sha-{bed_id}'}
    if status:
        entry['status'] = status
    if licence:
        entry['licence'] = licence
    return entry


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.synth_dir = self.root / 'synth'
        self.synth_dir.mkdir()
        for mood in ('dread', 'suspense', 'eerie'):
            for variant in (1, 2, 3):
                (self.synth_dir / f'{mood}-{variant}.wav').write_bytes(b'synth')
        (self.synth_dir / 'chill.wav').write_bytes(b'synth')
        self.converted: list[Path] = []
        self.broken: set[str] = set()
        env = {key: value for key, value in os.environ.items()
               if key not in ('MUSIC_SOURCE_ORDER', 'MUSIC_BANK_EXPLAINER')}
        patcher = unittest.mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp.cleanup)
        self.now = 1_800_000_000.0

    def synth(self, mood):
        files = sorted(self.synth_dir.glob(f'{mood}-*.wav')) or sorted(self.synth_dir.glob(f'{mood}.wav'))
        return files

    def convert(self, path, cache):
        if path.name in self.broken:
            return None
        self.converted.append(path)
        return path

    def make(self, **kwargs) -> MusicBank:
        return MusicBank(self.root, convert=self.convert, synth=self.synth, clock=lambda: self.now, **kwargs)

    def write_index(self, beds, *, raw=None, files=True):
        folder = self.root / 'assets' / 'music_bank'
        folder.mkdir(parents=True, exist_ok=True)
        if raw is not None:
            (folder / 'index.json').write_text(raw, encoding='utf-8')
            return
        (folder / 'index.json').write_text(json.dumps({'version': 1, 'beds': beds}), encoding='utf-8')
        if files:
            for entry in beds:
                if not isinstance(entry, dict) or not entry.get('file') or not entry.get('id'):
                    continue
                path = folder / entry['file']
                if '..' in entry['file'] or Path(entry['file']).is_absolute():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(entry['id'].encode())

    def user_file(self, mood, name, content=None):
        folder = self.root / 'assets' / 'music' / mood
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_bytes(content if content is not None else f'audio {mood} {name}'.encode())
        return path

    def used(self):
        return json.loads((self.root / 'outputs' / 'history' / 'music_used.json').read_text(encoding='utf-8'))


def plan(*cues, mood='dread'):
    return {'mood': mood, 'music': list(cues)}


class TestPlanBrief(unittest.TestCase):
    def test_music_cues(self):
        cues = musicbank.cues_from_plan(plan(
            {'cue': 'C1', 'chapters': [1], 'mood': 'Eerie', 'setting': 'sea', 'palette': ['drone', 'strings'],
             'pulse': 'none', 'energy': '2', 'tags': ['wind-tones', 'palette:metallic']},
            {'cue': 'C2', 'chapters': 2, 'mood': 'dread'}))
        self.assertEqual([cue['cue'] for cue in cues], ['C1', 'C2'])
        self.assertEqual(cues[0]['mood'], 'eerie')
        self.assertEqual(cues[0]['want']['setting'], {'sea'})
        self.assertEqual(cues[0]['want']['palette'], {'drone', 'strings', 'metallic'})
        self.assertEqual(cues[0]['want']['energy'], 2)
        self.assertEqual(cues[0]['want']['tag'], {'wind-tones'})
        self.assertEqual(cues[1]['chapters'], [2])

    def test_per_chapter_briefs_group_consecutive_equal_ones(self):
        cues = musicbank.cues_from_plan({'chapters': [
            {'number': 1, 'music': {'mood': 'eerie', 'tags': ['sea']}},
            {'number': 2, 'music': {'mood': 'eerie', 'tags': ['sea']}},
            {'number': 3, 'music': {'mood': 'dread', 'tags': ['house']}},
            {'number': 4},  # no brief: continues the last cue
            {'number': 5, 'music': {'mood': 'cold'}}]})
        self.assertEqual([(cue['mood'], cue['chapters']) for cue in cues],
                         [('eerie', [1, 2]), ('dread', [3, 4]), ('cold', [5])])

    def test_bare_mood_list_and_garbage(self):
        self.assertEqual(musicbank.cues_from_plan({'mood': 'suspense'})[0]['mood'], 'suspense')
        self.assertEqual(musicbank.cues_from_plan(None)[0]['mood'], 'dread')
        self.assertEqual(musicbank.cues_from_plan('nonsense')[0]['cue'], 'all')
        cues = musicbank.cues_from_plan(['eerie', 7, {'mood': 'ending'}])
        self.assertEqual([cue['mood'] for cue in cues], ['eerie', 'ending'])

    def test_score_orders_tag_perfect_above_tag_poor(self):
        want = musicbank._tags({'setting': 'sea', 'palette': ['drone'], 'pulse': 'none', 'energy': 2})
        perfect = musicbank._tags({'setting': 'sea', 'palette': ['drone'], 'pulse': 'none', 'energy': 2})
        near = musicbank._tags({'setting': 'sea', 'palette': ['piano-sparse'], 'pulse': 'slow', 'energy': 3})
        poor = musicbank._tags({'setting': 'desert', 'palette': ['ticking'], 'pulse': 'slow', 'energy': 4})
        self.assertGreater(musicbank.score(want, perfect), musicbank.score(want, near))
        self.assertGreater(musicbank.score(want, near), musicbank.score(want, poor))
        self.assertEqual(musicbank.score(want, poor), 0.0)


class TestIndex(Base):
    def test_missing_index_is_an_empty_bank(self):
        bank = self.make()
        self.assertEqual(bank.index(), ([], ''))
        result = bank.pick(plan({'mood': 'dread'}), 'run1')
        self.assertEqual(result['cues'][0]['source'], 'synth')
        self.assertTrue(any('fell back to synthesized' in line for line in result['report']))
        self.assertTrue(any('music bank low' in line for line in result['report']))

    def test_corrupt_index_never_raises(self):
        for raw in ('{not json', '"a string"', '{"beds": 5}', '', '\x00\x01'):
            with self.subTest(raw=raw):
                self.write_index([], raw=raw)
                bank = self.make()
                beds, problem = bank.index()
                self.assertEqual(beds, [])
                self.assertTrue(problem)
                result = bank.pick(plan({'mood': 'dread'}), f'run-{len(raw)}')
                self.assertEqual(result['cues'][0]['source'], 'synth')
                self.assertIn(problem, result['report'])

    def test_bad_entries_are_skipped(self):
        good = bed('good', setting='sea')
        self.write_index([
            good, 'text', {'id': 'nomood', 'file': 'x.flac'}, {'mood': 'dread', 'file': 'noid.flac'},
            bed('escape', file='../../outside.flac'), bed('nc', licence='CC BY-NC 4.0'),
            dict(good),  # duplicate id
            {**bed('weird'), 'duration': 'long', 'loop_point': 'x', 'clap': None}])
        beds, problem = self.make().index()
        self.assertEqual(problem, '')
        self.assertEqual([entry['id'] for entry in beds], ['good', 'weird'])
        self.assertEqual(beds[0]['loop_point'], 12.5)
        self.assertEqual(beds[1]['duration'], 0.0)

    def test_top_level_list_and_bom_are_accepted(self):
        folder = self.root / 'assets' / 'music_bank'
        folder.mkdir(parents=True)
        (folder / 'dread').mkdir()
        (folder / 'dread' / 'a.flac').write_bytes(b'a')
        (folder / 'index.json').write_text('﻿' + json.dumps([bed('a')]), encoding='utf-8')
        self.assertEqual([entry['id'] for entry in self.make().index()[0]], ['a'])


class TestBankPicking(Base):
    def test_tag_perfect_bed_beats_tag_poor_bed(self):
        self.write_index([
            bed('poor', setting='desert', palette=['ticking'], energy=4, clap=0.9),
            bed('perfect', setting='sea', palette=['drone', 'strings'], energy=2, clap=0.2),
            bed('half', setting='sea', palette=['metallic'], energy=3, clap=0.5)])
        result = self.make().pick(plan({'cue': 'C1', 'mood': 'dread', 'setting': 'sea',
                                        'palette': ['drone', 'strings'], 'pulse': 'none', 'energy': 2}), 'r')
        cue = result['cues'][0]
        self.assertEqual((cue['source'], cue['key']), ('bank', 'bank:perfect'))
        self.assertEqual(cue['loop_point'], 12.5)
        self.assertEqual(cue['mix_path'], cue['path'])
        self.assertEqual(cue['licence'], musicbank.BANK_LICENCE)
        self.assertEqual(result['description'], musicbank.GENERATED_LINE)

    def test_ties_go_to_higher_clap_then_fresh_palette(self):
        self.write_index([bed('low', clap=0.2, palette=['drone']), bed('high', clap=0.6, palette=['drone'])])
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'r')['cues'][0]['key'], 'bank:high')
        # Palette freshness: equal score and CLAP, the palette the last videos used loses.
        temp2 = MusicBank(self.root / 'b', convert=self.convert, synth=self.synth, clock=lambda: self.now)
        bank_dir = temp2.bank
        bank_dir.mkdir(parents=True)
        beds = [bed('aa-old', palette=['drone']), bed('zz-new', palette=['strings']), bed('prev', palette=['drone'])]
        for entry in beds:
            (bank_dir / entry['file']).parent.mkdir(parents=True, exist_ok=True)
            (bank_dir / entry['file']).write_bytes(entry['id'].encode())
        (bank_dir / 'index.json').write_text(json.dumps({'beds': beds}), encoding='utf-8')
        first = temp2.pick(plan({'mood': 'dread', 'palette': ['nothing']}), 'v1', sources=['bank'])
        self.assertEqual(first['cues'][0]['key'], 'bank:aa-old')  # id order when all else is equal
        temp2.commit('v1')
        second = temp2.pick(plan({'mood': 'dread', 'palette': ['nothing']}), 'v2', sources=['bank'])
        self.assertEqual(second['cues'][0]['key'], 'bank:zz-new')  # 'prev' (drone) was just used in v1

    def test_short_beds_only_for_shorts(self):
        self.write_index([bed('s50', duration=50.0)])
        bank = self.make()
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'long1')['cues'][0]['source'], 'synth')
        bank.release('long1')
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'short1', kind='short')['cues'][0]['key'], 'bank:s50')

    def test_a_baked_loop_of_a_minute_serves_a_long_video(self):
        # The builder stores each bed as its own seamless loop (loop_point None), 60-140 s long.
        entry = {**bed('baked', duration=64.0), 'loop_point': None}
        self.write_index([entry])
        cue = self.make().pick(plan({'mood': 'dread'}), 'long1')['cues'][0]
        self.assertEqual((cue['key'], cue['loop_point']), ('bank:baked', None))

    def test_index_status_and_missing_files_are_skipped(self):
        self.write_index([bed('u', status='used'), bed('c', status='claimed:abc'), bed('x', status='rejected'),
                          bed('ok', setting='sea')])
        (self.root / 'assets' / 'music_bank' / 'dread' / 'ok.flac').unlink()
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'r')['cues'][0]['source'], 'synth')

    def test_each_cue_gets_a_different_bed(self):
        self.write_index([bed(f'b{number}', setting='sea') for number in range(4)])
        result = self.make().pick(plan(*({'cue': f'C{n}', 'mood': 'dread', 'setting': 'sea'} for n in range(4))),
                                  'r')
        keys = [cue['key'] for cue in result['cues']]
        self.assertEqual(len(set(keys)), 4)
        self.assertTrue(all(key.startswith('bank:') for key in keys))

    def test_related_mood_is_borrowed_before_synth(self):
        self.write_index([bed('e1', mood='eerie')])
        cue = self.make().pick(plan({'mood': 'cold'}), 'r')['cues'][0]
        self.assertEqual((cue['key'], cue['mood'], cue['borrowed']), ('bank:e1', 'cold', True))

    def test_exact_mood_in_any_source_beats_related_mood(self):
        self.write_index([bed('cold1', mood='cold')])
        self.user_file('eerie', 'mine.wav')
        cue = self.make().pick(plan({'mood': 'cold'}), 'r')['cues'][0]
        self.assertEqual(cue['key'], 'bank:cold1')


class TestNoReuse(Base):
    def test_committed_beds_are_never_picked_again(self):
        self.write_index([bed('a', setting='sea'), bed('b')])
        bank = self.make()
        brief = plan({'mood': 'dread', 'setting': 'sea'})
        first = bank.pick(brief, 'v1', title='Video one')
        self.assertEqual(first['cues'][0]['key'], 'bank:a')
        self.assertEqual(bank.commit('v1', title='Video one', video_id='yt123'), 1)
        record = self.used()['tracks']['bank:a']
        self.assertEqual((record['status'], record['video_id'], record['run_id']), ('used', 'yt123', 'v1'))
        self.assertEqual(bank.pick(brief, 'v2')['cues'][0]['key'], 'bank:b')
        bank.commit('v2')
        third = bank.pick(brief, 'v3')
        self.assertEqual(third['cues'][0]['source'], 'synth')
        self.assertTrue(any('fell back to synthesized beds' in line for line in third['report']))
        # A fresh instance (another process, the next day) reads the same record.
        self.assertEqual(self.make().pick(brief, 'v4')['cues'][0]['source'], 'synth')

    def test_reserved_is_taken_until_released(self):
        self.write_index([bed('a')])
        bank = self.make()
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['key'], 'bank:a')
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v2')['cues'][0]['source'], 'synth')
        self.assertEqual(bank.release('v1'), 1)
        self.assertEqual(bank.release('v1'), 0)
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v3')['cues'][0]['key'], 'bank:a')

    def test_release_never_frees_a_used_track(self):
        self.write_index([bed('a')])
        bank = self.make()
        bank.pick(plan({'mood': 'dread'}), 'v1')
        bank.commit('v1')
        self.assertEqual(bank.release('v1'), 0)
        self.assertEqual(self.used()['tracks']['bank:a']['status'], 'used')

    def test_stale_reservation_frees_itself(self):
        self.write_index([bed('a')])
        bank = self.make()
        bank.pick(plan({'mood': 'dread'}), 'crashed')
        self.now += (musicbank.RESERVE_DAYS - 0.5) * 86400
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v2')['cues'][0]['source'], 'synth')
        self.now += 86400
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v3')['cues'][0]['key'], 'bank:a')

    def test_resumed_run_gets_its_own_tracks_back_without_duplicates(self):
        self.write_index([bed('a', setting='sea'), bed('b', setting='sea'), bed('c')])
        bank = self.make()
        brief = plan({'cue': 'C1', 'mood': 'dread', 'setting': 'sea'}, {'cue': 'C2', 'mood': 'dread'})
        first = bank.pick(brief, 'v1')
        again = bank.pick(brief, 'v1')
        self.assertEqual([cue['key'] for cue in first['cues']], [cue['key'] for cue in again['cues']])
        reserved = [key for key, record in self.used()['tracks'].items() if record['status'] == 'reserved']
        self.assertEqual(sorted(reserved), sorted(cue['key'] for cue in first['cues']))

    def test_same_file_under_another_id_is_still_used(self):
        self.write_index([bed('a', sha='same'), bed('a-copy', sha='same')])
        bank = self.make()
        bank.pick(plan({'mood': 'dread'}), 'v1')
        bank.commit('v1')
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v2')['cues'][0]['source'], 'synth')

    def test_claimed_track_is_never_used(self):
        self.write_index([bed('a'), bed('b')])
        bank = self.make()
        self.assertEqual(bank.mark_claimed('bank:a', 'claim by X'), 1)
        self.assertEqual(self.used()['tracks']['bank:a']['status'], 'claimed')
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['key'], 'bank:b')

    def test_mark_claimed_by_file_path(self):
        path = self.user_file('dread', 'mine.wav')
        bank = self.make()
        bank.pick(plan({'mood': 'dread'}), 'v1')
        bank.commit('v1')
        bank.mark_claimed(str(path))
        self.assertEqual(self.used()['tracks']['user:dread/mine.wav']['status'], 'claimed')

    def test_used_user_track_renamed_or_moved_stays_used(self):
        self.user_file('dread', 'night.mp3', b'same bytes')
        bank = self.make()
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['key'], 'user:dread/night.mp3')
        bank.commit('v1')
        (self.root / 'assets' / 'music' / 'dread' / 'night.mp3').rename(
            self.root / 'assets' / 'music' / 'dread' / 'renamed.mp3')
        self.user_file('eerie', 'copy.mp3', b'same bytes')
        result = bank.pick(plan({'mood': 'dread'}), 'v2')
        self.assertEqual(result['cues'][0]['source'], 'synth')

    def test_writes_are_atomic_and_keep_a_backup(self):
        self.write_index([bed('a'), bed('b')])
        bank = self.make()
        bank.pick(plan({'mood': 'dread'}), 'v1')
        bank.commit('v1')
        folder = self.root / 'outputs' / 'history'
        names = sorted(path.name for path in folder.iterdir())
        self.assertEqual(names, ['music_used.json', 'music_used.json.bak'])
        backup = json.loads((folder / 'music_used.json.bak').read_text(encoding='utf-8'))
        self.assertEqual(backup['tracks']['bank:a']['status'], 'reserved')


class TestCorruptUsedList(Base):
    def test_backup_is_used_when_the_list_is_corrupt(self):
        self.write_index([bed('a'), bed('b')])
        bank = self.make()
        bank.pick(plan({'mood': 'dread'}), 'v1')
        bank.commit('v1')
        bank.pick(plan({'mood': 'dread'}), 'v2')  # the backup now holds 'a' as used
        (self.root / 'outputs' / 'history' / 'music_used.json').write_text('{broken', encoding='utf-8')
        result = bank.pick(plan({'mood': 'dread'}), 'v3')
        self.assertEqual(result['cues'][0]['key'], 'bank:b')
        self.assertTrue(any('backup' in line for line in result['report']))

    def test_unreadable_list_without_backup_means_synth_only(self):
        self.write_index([bed('a')])
        self.user_file('dread', 'mine.wav')
        folder = self.root / 'outputs' / 'history'
        folder.mkdir(parents=True)
        (folder / 'music_used.json').write_text('[1, 2', encoding='utf-8')
        bank = self.make()
        result = bank.pick(plan({'mood': 'dread'}), 'v1')
        self.assertEqual(result['cues'][0]['source'], 'synth')
        self.assertTrue(any('unreadable' in line for line in result['report']))
        self.assertEqual((folder / 'music_used.json').read_text(encoding='utf-8'), '[1, 2')  # left for the owner
        with self.assertRaises(RuntimeError):
            bank.commit('v1')

    def test_wrong_shape_counts_as_corrupt(self):
        self.write_index([bed('a')])
        folder = self.root / 'outputs' / 'history'
        folder.mkdir(parents=True)
        (folder / 'music_used.json').write_text('{"tracks": []}', encoding='utf-8')
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['source'], 'synth')

    def test_record_that_is_not_a_dict_blocks_its_key(self):
        self.write_index([bed('a'), bed('b')])
        folder = self.root / 'outputs' / 'history'
        folder.mkdir(parents=True)
        (folder / 'music_used.json').write_text('{"version": 1, "tracks": {"bank:a": "used"}}', encoding='utf-8')
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['key'], 'bank:b')


class TestSources(Base):
    def test_user_pack_comes_first_by_default(self):
        self.write_index([bed('a', setting='sea')])
        self.user_file('dread', 'owner.wav')
        cue = self.make().pick(plan({'mood': 'dread', 'setting': 'sea'}), 'v1')['cues'][0]
        self.assertEqual((cue['source'], cue['key']), ('user', 'user:dread/owner.wav'))

    def test_source_order_can_put_the_bank_first(self):
        self.write_index([bed('a'), bed('b')])
        self.user_file('dread', 'owner.wav')
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v1', sources=['bank', 'user'])
                         ['cues'][0]['source'], 'bank')
        with unittest.mock.patch.dict(os.environ, {'MUSIC_SOURCE_ORDER': 'bank, user'}):
            self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v2')['cues'][0]['source'], 'bank')
        with unittest.mock.patch.dict(os.environ, {'MUSIC_SOURCE_ORDER': 'junk'}):
            self.assertEqual(musicbank._env_order(), ['user', 'bank'])

    def test_out_of_stock_falls_to_user_then_bank_then_synth(self):
        self.write_index([bed('a')])
        self.user_file('dread', 'owner.wav')
        bank = self.make()
        sources = []
        for number in range(3):
            result = bank.pick(plan({'mood': 'dread'}), f'v{number}')
            bank.commit(f'v{number}')
            sources.append(result['cues'][0]['source'])
        self.assertEqual(sources, ['user', 'bank', 'synth'])
        self.assertTrue(any('fell back to synthesized beds' in line for line in result['report']))

    def test_user_tags_from_file_names_rank_tracks(self):
        self.user_file('dread', 'a_city_piano.wav')
        self.user_file('dread', 'b_sea_drone.wav')
        cue = self.make().pick(plan({'mood': 'dread', 'tags': ['sea', 'drone']}), 'v1')['cues'][0]
        self.assertEqual(cue['key'], 'user:dread/b_sea_drone.wav')

    def test_user_folder_ignores_non_audio_and_hidden_files(self):
        self.user_file('dread', 'notes.txt')
        self.user_file('dread', '.hidden.wav')
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['source'], 'synth')

    def test_licences_csv_blocks_nc_and_adds_credit(self):
        self.user_file('dread', 'nc_track.mp3')
        self.user_file('dread', 'ccby_track.mp3')
        self.user_file('dread', 'yal_track.mp3')
        (self.root / 'assets' / 'licences.csv').write_text(
            'url,licence,author,date\n'
            'https://example.org/nc_track,CC BY-NC 4.0,Someone,2026-01-01\n'
            'https://example.org/ccby_track,CC BY 4.0,Jane Roe,2026-01-02\n'
            'https://studio.youtube.com/yal_track,YouTube Audio Library - Attribution not required,,2026-01-03\n',
            encoding='utf-8')
        bank = self.make()
        result = bank.pick(plan({'cue': 'C1', 'mood': 'dread'}, {'cue': 'C2', 'mood': 'dread'},
                                {'cue': 'C3', 'mood': 'dread'}), 'v1')
        keys = [cue['key'] for cue in result['cues']]
        self.assertNotIn('user:dread/nc_track.mp3', keys)
        self.assertIn('user:dread/ccby_track.mp3', keys)
        self.assertIn('user:dread/yal_track.mp3', keys)
        self.assertTrue(any('nc_track.mp3' in line and 'monetized' in line for line in result['report']))
        self.assertIn('Music: "ccby_track" by Jane Roe (CC BY 4.0) https://example.org/ccby_track',
                      result['description'])
        self.assertNotIn('yal_track', result['description'])
        self.assertIn(musicbank.GENERATED_LINE, result['description'])  # the third cue fell to synth

    def test_licences_csv_with_file_column_and_bad_csv(self):
        self.user_file('dread', 'x.wav')
        (self.root / 'assets' / 'licences.csv').write_text(
            'file,url,licence,author,date\nx.wav,,CC BY-NC-SA,,\n', encoding='utf-8')
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['source'], 'synth')
        (self.root / 'assets' / 'licences.csv').write_bytes(b'\xff\xfe\x00garbage')
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v2')['cues'][0]['source'], 'user')

    def test_user_only_description_is_empty(self):
        self.user_file('dread', 'owner.wav')
        self.assertEqual(self.make().pick(plan({'mood': 'dread'}), 'v1')['description'], '')

    def test_explainer_moods_take_bank_beds_unless_switched_off(self):
        self.write_index([bed('c1', mood='chill')])
        self.user_file('chill', 'owner.wav')
        bank = self.make()
        with unittest.mock.patch.dict(os.environ, {'MUSIC_BANK_EXPLAINER': '0'}):
            result = bank.pick({'mood': 'chill'}, 'e1')
        self.assertEqual(result['cues'][0]['path'], self.synth_dir / 'chill.wav')
        self.assertFalse(any('music bank low' in line for line in result['report']))
        self.assertEqual(bank.pick({'mood': 'chill'}, 'e2', sources=['bank'])['cues'][0]['key'], 'bank:c1')

    def test_every_family_mood_takes_bank_beds(self):
        # Owner rule 10: the bank covers every family; fear's case_file and folk_ritual and the other families'
        # moods are picked from it like dread.
        moods = ('case_file', 'folk_ritual', 'epic_history', 'wonder', 'tech_pulse', 'chill_lofi', 'emotional_piano')
        self.write_index([bed(f'{mood}-1', mood=mood) for mood in moods])
        result = self.make().pick(plan(*({'cue': f'C{n}', 'mood': mood} for n, mood in enumerate(moods))), 'v1')
        self.assertEqual([cue['key'] for cue in result['cues']], [f'bank:{mood}-1' for mood in moods])

    def test_a_family_mood_borrows_inside_its_kind_of_music(self):
        self.write_index([bed('dramatic-1', mood='dramatic'), bed('dread-1', mood='dread')])
        cue = self.make().pick(plan({'mood': 'epic_history'}), 'v1')['cues'][0]
        self.assertEqual((cue['key'], cue['borrowed']), ('bank:dramatic-1', True))
        cue = self.make().pick(plan({'mood': 'wonder'}), 'v2')['cues'][0]
        self.assertEqual(cue['source'], 'synth')  # never a horror bed under a science video

    def test_non_fear_moods_report_their_own_low_stock(self):
        self.write_index([bed('w1', mood='wonder'), bed('w2', mood='wonder')])
        result = self.make().pick(plan({'mood': 'wonder'}), 'v1')
        self.assertEqual([line for line in result['report'] if 'music bank low' in line],
                         [f'music bank low (wonder 1 unused, want {musicbank.LOW_STOCK_OTHER}+ each other mood): '
                          'run the bank builder'])

    def test_synth_fallback_uses_the_family_moods_own_bed(self):
        (self.synth_dir / 'case_file.wav').write_bytes(b'synth')
        result = self.make().pick(plan({'cue': 'C1', 'mood': 'case_file'}, {'cue': 'C2', 'mood': 'folk_ritual'}), 'v1')
        self.assertEqual(result['cues'][0]['path'], self.synth_dir / 'case_file.wav')
        self.assertTrue(result['cues'][1]['path'].name.startswith('eerie-'))  # no folk_ritual bed: its stand-in
        self.assertEqual(result['cues'][1]['borrowed'], True)

    def test_synth_maps_plan_moods_and_spreads_variants(self):
        bank = self.make()
        result = bank.pick(plan(*({'cue': f'C{n}', 'mood': 'dread'} for n in range(3)),
                                {'cue': 'C9', 'mood': 'cold'}, {'cue': 'C10', 'mood': 'ending'}), 'v1')
        paths = [cue['path'] for cue in result['cues']]
        self.assertEqual(len(set(paths[:3])), 3)
        self.assertTrue(paths[3].name.startswith('eerie-'))
        self.assertTrue(paths[4].name.startswith('dread-'))
        self.assertTrue(all(cue['mix_path'] == cue['path'] for cue in result['cues']))
        self.assertEqual(result['cues'][0]['licence'], musicbank.SYNTH_LICENCE)
        self.assertFalse(self.used()['tracks'])  # synth beds are never reserved

    def test_synth_failure_still_returns_a_cue(self):
        bank = MusicBank(self.root, convert=self.convert, synth=lambda mood: (_ for _ in ()).throw(OSError()))
        result = bank.pick(plan({'mood': 'suspense'}), 'v1')
        self.assertIsNone(result['cues'][0]['path'])
        self.assertEqual(result['description'], '')


class TestPrepare(Base):
    def test_unconvertible_file_is_marked_bad_and_replaced(self):
        self.write_index([bed('a', setting='sea'), bed('b')])
        self.broken.add('a.flac')
        bank = self.make()
        result = bank.pick(plan({'mood': 'dread', 'setting': 'sea'}), 'v1')
        self.assertEqual(result['cues'][0]['key'], 'bank:b')
        tracks = self.used()['tracks']
        self.assertEqual(tracks['bank:a']['status'], 'bad')
        self.assertEqual(tracks['bank:b']['status'], 'reserved')
        self.assertTrue(any('could not be converted' in line for line in result['report']))

    def test_retry_keeps_the_other_cues_reservations(self):
        self.write_index([bed('a', setting='sea'), bed('b', setting='house'), bed('c')])
        self.broken.add('a.flac')
        bank = self.make()
        result = bank.pick(plan({'cue': 'C1', 'mood': 'dread', 'setting': 'sea'},
                                {'cue': 'C2', 'mood': 'dread', 'setting': 'house'}), 'v1')
        self.assertEqual([cue['key'] for cue in result['cues']], ['bank:c', 'bank:b'])
        reserved = {key for key, record in self.used()['tracks'].items() if record['status'] == 'reserved'}
        self.assertEqual(reserved, {'bank:b', 'bank:c'})

    def test_everything_broken_ends_on_synth(self):
        self.write_index([bed(f'b{n}') for n in range(6)])
        self.broken.update(f'b{n}.flac' for n in range(6))
        result = self.make().pick(plan({'mood': 'dread'}), 'v1')
        self.assertEqual(result['cues'][0]['source'], 'synth')
        self.assertIsNotNone(result['cues'][0]['mix_path'])

    def test_prepare_false_skips_conversion(self):
        self.write_index([bed('a')])
        result = self.make().pick(plan({'mood': 'dread'}), 'v1', prepare=False)
        self.assertEqual(self.converted, [])
        self.assertEqual(result['cues'][0]['mix_path'], result['cues'][0]['path'])

    def test_run_id_is_required(self):
        with self.assertRaises(ValueError):
            self.make().pick(plan({'mood': 'dread'}), '  ')


class TestLocking(Base):
    def test_concurrent_threads_never_share_a_bed(self):
        self.write_index([bed(f'b{n:02d}', setting='sea') for n in range(12)])
        results, errors = {}, []

        def worker(number):
            try:
                result = self.make().pick(plan({'cue': 'C1', 'mood': 'dread', 'setting': 'sea'},
                                               {'cue': 'C2', 'mood': 'dread'}), f'run{number}')
                results[number] = [cue['key'] for cue in result['cues']]
            except Exception as error:  # noqa: BLE001
                errors.append(error)

        threads = [threading.Thread(target=worker, args=(number,)) for number in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        keys = [key for picked in results.values() for key in picked]
        self.assertEqual(len(keys), 12)
        self.assertEqual(len(set(keys)), 12)
        self.assertEqual(len(self.used()['tracks']), 12)

    def test_concurrent_processes_never_share_a_bed(self):
        self.write_index([bed(f'b{n:02d}') for n in range(4)])
        script = (
            'import json, sys\n'
            f'sys.path.insert(0, {str(ROOT)!r})\n'
            'from pathlib import Path\n'
            'import musicbank\n'
            'root = Path(sys.argv[1])\n'
            'bank = musicbank.MusicBank(root, convert=lambda p, c: p, synth=lambda m: [root / "synth" / "x.wav"])\n'
            'result = bank.pick({"music": [{"mood": "dread"}]}, sys.argv[2])\n'
            'print(json.dumps([cue["key"] for cue in result["cues"]]))\n')
        processes = [subprocess.Popen([sys.executable, '-c', script, str(self.root), f'proc{number}'],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for number in range(4)]
        keys = []
        for process in processes:
            out, err = process.communicate(timeout=120)
            self.assertEqual(process.returncode, 0, err)
            keys.extend(json.loads(out.strip().splitlines()[-1]))
        self.assertEqual(sorted(keys), [f'bank:b{n:02d}' for n in range(4)])

    def test_stale_lock_file_is_taken_over(self):
        self.write_index([bed('a')])
        bank = self.make()
        bank.lock_path.parent.mkdir(parents=True, exist_ok=True)
        bank.lock_path.write_text('999999 0', encoding='ascii')
        old = time.time() - musicbank.LOCK_STALE - 5
        os.utime(bank.lock_path, (old, old))
        self.assertEqual(bank.pick(plan({'mood': 'dread'}), 'v1')['cues'][0]['key'], 'bank:a')
        self.assertFalse(bank.lock_path.exists())

    def test_busy_lock_falls_back_to_synth_without_writing(self):
        self.write_index([bed('a')])
        bank = self.make()
        bank.lock_path.parent.mkdir(parents=True, exist_ok=True)
        bank.lock_path.write_text('1 1', encoding='ascii')  # fresh: another process holds it
        with unittest.mock.patch.object(musicbank, 'LOCK_WAIT', 0.1):
            result = bank.pick(plan({'mood': 'dread'}), 'v1')
        self.assertEqual(result['cues'][0]['source'], 'synth')
        self.assertTrue(any('locked' in line for line in result['report']))
        self.assertFalse((self.root / 'outputs' / 'history' / 'music_used.json').exists())


class TestStock(Base):
    def test_stock_and_low_report(self):
        self.write_index([bed('d1'), bed('d2'), bed('e1', mood='eerie'), bed('short', duration=30.0),
                          bed('gone', status='used')])
        bank = self.make()
        self.assertEqual(bank.stock()['dread'], 2)
        bank.pick(plan({'mood': 'dread'}), 'v1')
        counts = bank.stock()
        self.assertEqual((counts['dread'], counts['eerie'], counts['cold']), (1, 1, 0))
        lines = bank.report()
        self.assertEqual(len(lines), 1)
        self.assertIn('music bank low', lines[0])
        self.assertIn('dread 1', lines[0])

    def test_no_low_report_when_stocked(self):
        beds = [bed(f'{mood}{n}', mood=mood) for mood in musicbank.FEAR_MOODS for n in range(musicbank.LOW_STOCK)]
        self.write_index(beds)
        self.assertEqual(self.make().report(), [])


class TestSpeed(Base):
    def test_full_bank_and_long_history_pick_fast(self):
        moods = musicbank.FEAR_MOODS
        settings = ('sea', 'forest', 'rural', 'house', 'institution', 'industrial', 'snow', 'desert')
        self.write_index([bed(f'{mood}-{n:03d}', mood=mood, setting=settings[n % 8], palette=['drone'],
                              energy=1 + n % 4) for mood in moods for n in range(60)])
        folder = self.root / 'outputs' / 'history'
        folder.mkdir(parents=True)
        tracks = {f'bank:old{n}': {'status': 'used', 'run_id': f'old{n // 4}', 'used_at': n, 'palette': ['drone'],
                                   'sha256': f'h{n}'} for n in range(2000)}
        (folder / 'music_used.json').write_text(json.dumps({'version': 1, 'tracks': tracks}), encoding='utf-8')
        bank = self.make()
        brief = plan(*({'cue': f'C{n}', 'mood': mood, 'setting': 'sea', 'energy': 2}
                       for n, mood in enumerate(('eerie', 'dread', 'suspense', 'ending'))))
        started = time.perf_counter()
        result = bank.pick(brief, 'fast', prepare=False)
        elapsed = time.perf_counter() - started
        self.assertEqual([cue['source'] for cue in result['cues']], ['bank'] * 4)
        self.assertLess(elapsed, 1.0)  # about 0.05-0.2 s here; the bound only catches a quadratic slip


class TestOneVideoNeverRepeats(Base):
    def test_two_cues_never_share_a_bed_or_its_sha256(self):
        self.write_index([bed('a', sha='same'), bed('b', sha='same'), bed('c', sha='other')])
        result = self.make().pick(plan({'cue': 'C1', 'mood': 'dread'}, {'cue': 'C2', 'mood': 'eerie'},
                                       {'cue': 'C3', 'mood': 'dread'}), 'v1')
        bank_cues = [cue for cue in result['cues'] if cue['source'] == 'bank']
        self.assertEqual(len({cue['sha256'] for cue in bank_cues}), len(bank_cues))
        self.assertEqual(len({cue['key'] for cue in bank_cues}), len(bank_cues))
        self.assertEqual(len(bank_cues), 2)


class TestGiveWay(unittest.TestCase):
    def test_a_video_of_the_app_asks_a_running_build_to_leave_the_card(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            bank = root / 'assets' / 'music_bank'
            bank.mkdir(parents=True)
            with unittest.mock.patch.object(musicbank, 'ROOT', root), unittest.mock.patch.object(musicbank, 'BANK', bank):
                self.assertFalse(musicbank.give_way(root / 'outputs'))  # Nothing is being built.
                (root / 'assets' / '.gpu-music.lock').write_text('{}')
                self.assertFalse(musicbank.give_way(root / 'somewhere else'))  # A test's folder never stops a real build.
                self.assertFalse((bank / 'STOP').exists())
                self.assertTrue(musicbank.give_way(root / 'outputs'))
                self.assertTrue((bank / 'STOP').is_file())


class TestForApp(unittest.TestCase):
    def test_only_the_apps_own_outputs_folder_gets_the_bank(self):
        with unittest.mock.patch.dict(os.environ, {'MUSIC_BANK': '1'}):
            self.assertIsInstance(musicbank.for_app(ROOT / 'outputs'), MusicBank)
            self.assertIsInstance(musicbank.for_app(), MusicBank)
            with tempfile.TemporaryDirectory() as temp:
                self.assertIsNone(musicbank.for_app(temp))
        with unittest.mock.patch.dict(os.environ, {'MUSIC_BANK': '0'}):
            self.assertIsNone(musicbank.for_app(ROOT / 'outputs'))


class TestBriefs(unittest.TestCase):
    """tools/music_briefs.json (what the overnight bank build makes) against the app's music map."""

    def setUp(self):
        self.doc = json.loads((ROOT / 'tools' / 'music_briefs.json').read_text(encoding='utf-8'))
        self.briefs = self.doc['briefs']

    def test_every_family_mood_has_briefs_and_fear_has_most(self):
        import longform
        moods = {brief['mood'] for brief in self.briefs}
        self.assertLessEqual(set(longform.ALL_MUSIC_MOODS), moods)
        self.assertLessEqual(set(musicbank.BANK_FEAR_MOODS), moods)
        fear = [brief for brief in self.briefs if brief['mood'] in musicbank.FEAR_MOODS]
        self.assertGreaterEqual(len(fear) / len(self.briefs), 0.6)
        self.assertTrue(all(brief['priority'] == 0 for brief in fear))
        self.assertTrue(all(brief['priority'] == 1 for brief in self.briefs if brief not in fear))
        self.assertEqual(len({brief['id'] for brief in self.briefs}), len(self.briefs))

    def test_captions_describe_only_what_should_be_heard(self):
        # 'no drums' makes drums: the captions carry no negation, no artist or song words, no voice in fear beds.
        banned = re.compile(r"\b(no|not|without|non|never|none|style of|song|artist|cover)\b", re.I)
        for brief in self.briefs:
            self.assertIsNone(banned.search(brief['caption']), brief['id'])
            self.assertLess(len(brief['caption']), 512)
            if brief['mood'] in musicbank.FEAR_MOODS:
                self.assertIsNone(re.search(r'\b(choir|choral|vocals?|voices?|singing)\b', brief['caption'], re.I),
                                  brief['id'])

    def test_fear_captions_keep_what_the_pilot_proved(self):
        # Every fear mood opens on the ominous wording that reads dark to CLAP; sparse piano read as romantic,
        # sub-bass vanished on a phone, 'beatless' and the like name what should not be heard.
        for brief in self.briefs:
            if brief['mood'] in musicbank.FEAR_MOODS:
                self.assertTrue(brief['caption'].startswith('dark '), brief['id'])
                self.assertIn('ominous', brief['caption'].split(', ')[1], brief['id'])
                self.assertIsNone(re.search(r'\b(piano|sub-bass|beatless|drums?)\b', brief['caption']), brief['id'])


class TestDefaultSynth(unittest.TestCase):
    def test_uses_sounds_bed_files_read_only(self):
        import sounds
        with unittest.mock.patch.object(sounds, 'ensure_pack') as ensure:
            files = musicbank._default_synth('dread')
        expected = sounds.bed_files(sounds.GENERATED / 'music', 'dread')
        self.assertTrue(set(files) <= set(expected))
        self.assertEqual(ensure.called, not all(path.is_file() for path in expected))
        self.assertEqual(musicbank._default_synth('not-a-mood'), [])

    def test_family_moods_get_sounds_own_beds(self):
        import sounds
        fake = [Path('case_file.wav')]
        with unittest.mock.patch.object(sounds, 'synth_beds', return_value=fake) as made:
            self.assertEqual(musicbank._default_synth('case_file'), fake)
        made.assert_called_once_with('case_file', sounds.GENERATED / 'music')


class TestPublicShortcuts(Base):
    def test_module_functions_use_one_default_bank(self):
        fake = self.make()
        self.write_index([bed('a')])
        with unittest.mock.patch.object(musicbank, '_default', fake):
            result = musicbank.pick(plan({'mood': 'dread'}), 'v1')
            self.assertEqual(result['cues'][0]['key'], 'bank:a')
            self.assertEqual(musicbank.commit('v1', title='t'), 1)
            self.assertEqual(musicbank.release('v1'), 0)
            self.assertEqual(musicbank.stock()['dread'], 0)
            self.assertTrue(musicbank.report())
            self.assertEqual(musicbank.mark_claimed('bank:a'), 1)


if __name__ == '__main__':
    unittest.main()
