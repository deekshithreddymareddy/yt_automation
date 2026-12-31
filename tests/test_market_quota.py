"""market.quota: Pacific day, caps, ceiling, exhaustion, persistence and key safety. Offline, fake clock."""
from datetime import date, datetime, timedelta, timezone
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error

from discover import DiscoveryError, YouTube
from market import quota
from market.quota import (BudgetError, GLOBAL_CEILING, KEEP_DAYS, Ledger, MARKET_SEARCHES_PER_DAY,
                          MARKET_UNITS_PER_DAY, MeteredYouTube, SEARCH_COST, eastern, ist, pacific, pacific_date,
                          seo_worst_case, us_dst)

KEY = 'TESTKEY-123'
MARKET_DIR = Path(quota.__file__).resolve().parent


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class Clock:
    def __init__(self, moment):
        self.moment = moment

    def __call__(self):
        return self.moment

    def advance(self, **kwargs):
        self.moment += timedelta(**kwargs)


class FakeInner:
    """A stand-in for discover.YouTube that only counts calls."""

    def __init__(self, error=None):
        self.calls, self.error = [], error

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        if self.error:
            raise self.error
        return {'items': []}


def http_error(reason, code=403):
    body = json.dumps({'error': {'errors': [{'reason': reason}], 'message': f'details for {KEY}'}}).encode()
    def opener(request, timeout=None):
        opener.calls.append(request)
        raise urllib.error.HTTPError(request.full_url, code, 'error', {}, io.BytesIO(body))
    opener.calls = []
    return opener


class TimeTests(unittest.TestCase):
    def test_us_dst_edges_2026(self):
        self.assertFalse(us_dst(utc(2026, 3, 8, 9, 59)))
        self.assertTrue(us_dst(utc(2026, 3, 8, 10, 0)))
        self.assertTrue(us_dst(utc(2026, 11, 1, 8, 59)))
        self.assertFalse(us_dst(utc(2026, 11, 1, 9, 0)))
        self.assertFalse(us_dst(utc(2026, 1, 15)))
        self.assertTrue(us_dst(utc(2026, 7, 4)))

    def test_us_dst_other_years(self):
        # 2025: Mar 9 / Nov 2. 2027: Mar 14 / Nov 7. 2028: Mar 12 / Nov 5.
        for year, spring, fall in ((2025, 9, 2), (2027, 14, 7), (2028, 12, 5)):
            self.assertFalse(us_dst(utc(year, 3, spring, 9, 59)), year)
            self.assertTrue(us_dst(utc(year, 3, spring, 10, 0)), year)
            self.assertTrue(us_dst(utc(year, 11, fall, 8, 59)), year)
            self.assertFalse(us_dst(utc(year, 11, fall, 9, 0)), year)

    def test_pacific_date_rolls_at_midnight_across_spring_change(self):
        # Before the change (PST, UTC-8): midnight Mar 8 is 08:00 UTC.
        self.assertEqual(pacific_date(utc(2026, 3, 8, 7, 59)), '2026-03-07')   # 23:59 PST
        self.assertEqual(pacific_date(utc(2026, 3, 8, 8, 1)), '2026-03-08')    # 00:01 PST
        # After the change (PDT, UTC-7): midnight Mar 9 is 07:00 UTC.
        self.assertEqual(pacific_date(utc(2026, 3, 9, 6, 59)), '2026-03-08')   # 23:59 PDT
        self.assertEqual(pacific_date(utc(2026, 3, 9, 7, 1)), '2026-03-09')    # 00:01 PDT
        self.assertEqual(pacific(utc(2026, 3, 8, 9, 59)), datetime(2026, 3, 8, 1, 59))
        self.assertEqual(pacific(utc(2026, 3, 8, 10, 0)), datetime(2026, 3, 8, 3, 0))

    def test_pacific_date_rolls_at_midnight_across_fall_change(self):
        self.assertEqual(pacific_date(utc(2026, 11, 1, 6, 59)), '2026-10-31')  # 23:59 PDT
        self.assertEqual(pacific_date(utc(2026, 11, 1, 7, 1)), '2026-11-01')   # 00:01 PDT
        self.assertEqual(pacific_date(utc(2026, 11, 2, 7, 59)), '2026-11-01')  # 23:59 PST
        self.assertEqual(pacific_date(utc(2026, 11, 2, 8, 1)), '2026-11-02')   # 00:01 PST
        self.assertEqual(pacific(utc(2026, 11, 1, 8, 59)), datetime(2026, 11, 1, 1, 59))  # first 01:59 (PDT)
        self.assertEqual(pacific(utc(2026, 11, 1, 9, 0)), datetime(2026, 11, 1, 1, 0))    # back to 01:00 PST

    def test_ist_view_of_the_reset(self):
        # Winter: midnight PST = 08:00 UTC = 13:30 IST.
        before, after = utc(2026, 12, 20, 7, 59), utc(2026, 12, 20, 8, 1)
        self.assertEqual(ist(before), datetime(2026, 12, 20, 13, 29))
        self.assertEqual(ist(after), datetime(2026, 12, 20, 13, 31))
        self.assertEqual(pacific_date(before), '2026-12-19')
        self.assertEqual(pacific_date(after), '2026-12-20')
        # Summer: midnight PDT = 07:00 UTC = 12:30 IST.
        self.assertEqual(pacific_date(utc(2026, 7, 10, 6, 59)), '2026-07-09')
        self.assertEqual(ist(utc(2026, 7, 10, 6, 59)), datetime(2026, 7, 10, 12, 29))
        self.assertEqual(pacific_date(utc(2026, 7, 10, 7, 1)), '2026-07-10')

    def test_utc_midnight_does_not_roll_the_day(self):
        self.assertEqual(pacific_date(utc(2026, 12, 19, 23, 59)), '2026-12-19')
        self.assertEqual(pacific_date(utc(2026, 12, 20, 0, 0)), '2026-12-19')
        self.assertEqual(pacific_date(utc(2026, 12, 20, 0, 1)), '2026-12-19')

    def test_naive_is_utc_and_aware_is_converted(self):
        self.assertEqual(pacific_date(datetime(2026, 12, 20, 8, 1)), '2026-12-20')
        india = timezone(timedelta(hours=5, minutes=30))
        self.assertEqual(pacific_date(datetime(2026, 12, 20, 13, 29, tzinfo=india)), '2026-12-19')
        self.assertEqual(pacific_date(datetime(2026, 12, 20, 13, 31, tzinfo=india)), '2026-12-20')

    def test_eastern_edges(self):
        self.assertEqual(eastern(utc(2026, 3, 8, 6, 59)), datetime(2026, 3, 8, 1, 59))   # EST
        self.assertEqual(eastern(utc(2026, 3, 8, 7, 0)), datetime(2026, 3, 8, 3, 0))     # EDT
        self.assertEqual(eastern(utc(2026, 11, 1, 5, 59)), datetime(2026, 11, 1, 1, 59)) # EDT
        self.assertEqual(eastern(utc(2026, 11, 1, 6, 0)), datetime(2026, 11, 1, 1, 0))   # EST
        self.assertIsNone(eastern(utc(2026, 7, 1)).tzinfo)
        # Wed 15:00 ET in summer is 19:00 UTC; in winter 20:00 UTC.
        self.assertEqual(eastern(utc(2026, 7, 1, 19, 0)), datetime(2026, 7, 1, 15, 0))
        self.assertEqual(eastern(utc(2026, 12, 23, 20, 0)), datetime(2026, 12, 23, 15, 0))

    def test_every_hour_of_2026_moves_by_one_except_the_two_changes(self):
        for convert in (pacific, eastern):
            jumps, repeats = 0, 0
            moment = utc(2026, 1, 1)
            previous = convert(moment)
            while moment < utc(2027, 1, 1):
                moment += timedelta(hours=1)
                current = convert(moment)
                step = (current - previous).total_seconds() / 3600
                self.assertIn(step, (0, 1, 2), (convert.__name__, moment))
                jumps += step == 2
                repeats += step == 0
                previous = current
            self.assertEqual((jumps, repeats), (1, 1), convert.__name__)

    def test_seo_worst_case(self):
        self.assertEqual(seo_worst_case({}), 50 * SEARCH_COST)
        self.assertEqual(seo_worst_case({'SEO_YOUTUBE_DAILY_SEARCH_LIMIT': '10'}), 10 * SEARCH_COST)
        self.assertEqual(seo_worst_case({'SEO_YOUTUBE_DAILY_SEARCH_LIMIT': '1000'}), 100 * SEARCH_COST)
        self.assertEqual(seo_worst_case({'SEO_YOUTUBE_DAILY_SEARCH_LIMIT': '0'}), 1 * SEARCH_COST)
        self.assertEqual(seo_worst_case({'SEO_YOUTUBE_DAILY_SEARCH_LIMIT': 'lots'}), 50 * SEARCH_COST)


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / 'market'
        self.path = self.folder / 'ledger.json'
        self.clock = Clock(utc(2026, 12, 20, 9, 0))  # 01:00 PST, Dec 20

    def ledger(self, **kwargs):
        return Ledger(self.path, clock=self.clock, **kwargs)


class CapTests(LedgerCase):
    def test_constants_match_the_design(self):
        self.assertEqual((SEARCH_COST, MARKET_UNITS_PER_DAY, MARKET_SEARCHES_PER_DAY, GLOBAL_CEILING, KEEP_DAYS),
                         (100, 1200, 10, 9000, 14))

    def test_market_cap_refuses_search_eleven(self):
        ledger = self.ledger()
        inner = FakeInner()
        youtube = MeteredYouTube(inner, ledger)
        for _ in range(10):
            youtube.get('search', q='x')
        self.assertEqual((youtube.units, youtube.searches), (1000, 10))
        self.assertFalse(ledger.allow(SEARCH_COST, True))
        with self.assertRaises(BudgetError) as caught:
            youtube.get('search', q='x')
        self.assertIn('searches', str(caught.exception))
        self.assertEqual(len(inner.calls), 10)
        self.assertEqual(ledger.today()['searches'], 10)
        # Cheap calls still fit under the unit cap.
        youtube.get('videos', id='a')
        self.assertEqual(ledger.today()['units'], 1001)

    def test_market_cap_refuses_unit_1201(self):
        ledger = self.ledger()
        ledger.spend('videos', 1199)
        self.assertTrue(ledger.allow(1, False))
        self.assertFalse(ledger.allow(2, False))
        self.assertFalse(ledger.allow(SEARCH_COST, True))
        ledger.spend('channels', 1)
        self.assertEqual(ledger.today()['units'], MARKET_UNITS_PER_DAY)
        self.assertFalse(ledger.allow(1, False))
        inner = FakeInner()
        with self.assertRaises(BudgetError):
            MeteredYouTube(inner, ledger).get('videos', id='a')
        self.assertEqual(inner.calls, [])
        self.assertEqual(ledger.today()['units'], MARKET_UNITS_PER_DAY)

    def test_search_that_would_pass_the_unit_cap_is_refused(self):
        ledger = self.ledger()
        ledger.spend('videos', 1101)
        self.assertFalse(ledger.allow(SEARCH_COST, True))
        self.assertTrue(ledger.allow(99, False))

    def test_global_ceiling_counts_other_modules(self):
        asked = []
        def others(day):
            asked.append(day)
            return 8900
        ledger = self.ledger(others=others)
        self.assertTrue(ledger.allow(100, True))     # 8,900 + 100 = 9,000: allowed
        self.assertFalse(ledger.allow(101, False))   # 9,001: refused
        self.assertIn('All app modules', ledger.refusal(101, False))
        self.assertEqual(asked[0], '2026-12-20')
        ledger.spend('videos', 50)
        self.assertFalse(ledger.allow(51, False))
        self.assertTrue(ledger.allow(50, False))
        today = ledger.today()
        self.assertEqual((today['others'], today['all_modules']), (8900, 8950))

    def test_others_runs_outside_the_ledger_lock(self):
        held = []
        def others(day):
            free = []
            thread = threading.Thread(target=lambda: free.append(ledger.lock.acquire(timeout=1)
                                                                 and ledger.lock.release() is None))
            thread.start()
            thread.join()
            held.append(free == [True])
            return 0
        ledger = self.ledger(others=others)
        ledger.allow(1, False)
        ledger.today()
        self.assertEqual(held, [True, True])

    def test_others_that_fails_assumes_half_the_ceiling(self):
        def broken(day):
            raise RuntimeError('boom')
        ledger = self.ledger(others=broken)
        with self.assertLogs('market.quota', 'WARNING'):
            self.assertEqual(ledger.today()['others'], GLOBAL_CEILING // 2)
        with self.assertLogs('market.quota', 'WARNING'):
            self.assertTrue(ledger.allow(100, True))
        self.assertEqual(self.ledger(others=lambda day: 'junk').today()['others'], 0)

    def test_new_pacific_day_resets_the_caps(self):
        ledger = self.ledger()
        ledger.spend('videos', MARKET_UNITS_PER_DAY)
        self.assertFalse(ledger.allow(1, False))
        self.clock.moment = utc(2026, 12, 21, 7, 59)   # still Dec 20 in Pacific time
        self.assertFalse(ledger.allow(1, False))
        self.clock.moment = utc(2026, 12, 21, 8, 1)    # Dec 21 PST
        self.assertTrue(ledger.allow(1, False))
        self.assertEqual(ledger.today()['units'], 0)

    def test_by_method_and_today_shape(self):
        ledger = self.ledger()
        youtube = MeteredYouTube(FakeInner(), ledger)
        youtube.get('search', q='a')
        youtube.get('videos', id='b')
        youtube.get('channels', id='c')
        youtube.get('videos', id='d')
        today = ledger.today()
        self.assertEqual(set(today) >= {'date', 'units', 'searches', 'by_method', 'exhausted', 'others',
                                        'dollars_day', 'dollars_week'}, True)
        self.assertEqual(today['by_method'], {'search': 100, 'videos': 2, 'channels': 1})
        self.assertEqual((today['units'], today['searches'], today['exhausted']), (103, 1, False))
        self.assertEqual(today['date'], '2026-12-20')

    def test_metered_youtube_hides_the_inner_client(self):
        youtube = MeteredYouTube(YouTube(KEY, opener=lambda *a, **k: None), self.ledger())
        self.assertFalse(hasattr(youtube, 'key'))
        self.assertNotIn(KEY, repr(youtube))
        self.assertNotIn(KEY, str(vars(youtube).get('ledger')))


class ExhaustedTests(LedgerCase):
    def test_quota_exceeded_marks_the_day_and_later_calls_stay_offline(self):
        opener = http_error('quotaExceeded')
        ledger = self.ledger()
        youtube = MeteredYouTube(YouTube(KEY, opener=opener), ledger)
        with self.assertRaises(DiscoveryError) as caught:
            youtube.get('search', q='mary celeste')
        self.assertNotIsInstance(caught.exception, BudgetError)
        self.assertIn('quota is used up', str(caught.exception))
        self.assertTrue(ledger.exhausted())
        self.assertTrue(ledger.today()['exhausted'])
        self.assertEqual(ledger.today()['units'], 100)   # charged before the call: Google bills attempts
        self.assertEqual(len(opener.calls), 1)
        with self.assertRaises(BudgetError) as again:
            youtube.get('videos', id='x')
        self.assertEqual(again.exception.status, 429)
        self.assertIsInstance(again.exception, DiscoveryError)
        self.assertEqual(len(opener.calls), 1)
        self.assertFalse(ledger.allow(1, False))
        # It survives a restart, and the next Pacific day is fresh.
        self.assertTrue(self.ledger().exhausted())
        self.clock.advance(days=1)
        self.assertFalse(self.ledger().exhausted())

    def test_other_errors_do_not_mark_exhausted_but_are_charged(self):
        ledger = self.ledger()
        for error in (DiscoveryError('Cannot reach YouTube. Check the internet connection, then try again.'),
                      DiscoveryError('YouTube API error 500. Try again shortly.')):
            with self.assertRaises(DiscoveryError):
                MeteredYouTube(FakeInner(error), ledger).get('videos', id='x')
        self.assertFalse(ledger.exhausted())
        self.assertEqual(ledger.today()['units'], 2)
        with self.assertRaises(DiscoveryError):
            MeteredYouTube(YouTube(KEY, opener=http_error('keyInvalid', 400)), ledger).get('videos', id='x')
        self.assertFalse(ledger.exhausted())

    def test_mark_exhausted_is_idempotent(self):
        ledger = self.ledger()
        ledger.mark_exhausted()
        ledger.mark_exhausted()
        self.assertTrue(ledger.exhausted())
        self.assertIn('used up', ledger.refusal(1, False))


class PersistenceTests(LedgerCase):
    def test_survives_a_restart(self):
        ledger = self.ledger()
        ledger.spend('search', 100)
        ledger.spend('videos', 1)
        ledger.add_dollars('a' * 32, 0.55)
        again = self.ledger()
        today = again.today()
        self.assertEqual((today['units'], today['searches'], today['by_method']),
                         (101, 1, {'search': 100, 'videos': 1}))
        self.assertAlmostEqual(again.dollars(), 0.55)
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8'))['version'], 1)

    def test_atomic_write_survives_a_simulated_crash(self):
        ledger = self.ledger()
        ledger.spend('videos', 5)
        good = self.path.read_text(encoding='utf-8')
        # A crash in a past write left a half-written temp file behind.
        (self.folder / 'ledger.json.crash1.tmp').write_text('{"days": {"2026-12-20": {"un', encoding='utf-8')
        # This write crashes before the file is swapped in.
        with patch('market.quota.os.replace', side_effect=OSError('power cut')):
            with self.assertLogs('market.quota', 'WARNING'):
                ledger.spend('videos', 7)
        self.assertEqual(self.path.read_text(encoding='utf-8'), good)   # the old file is untouched
        leftovers = sorted(p.name for p in self.folder.iterdir() if p.name != 'ledger.json.lock')
        self.assertEqual(leftovers, ['ledger.json', 'ledger.json.crash1.tmp'])  # our own temp was removed
        self.assertEqual(self.ledger().today()['units'], 5)              # a restart reads the last good file
        self.assertEqual(ledger.today()['units'], 12)                    # this instance kept counting in memory
        ledger.spend('videos', 1)                                       # the next good write stores it all
        self.assertEqual(self.ledger().today()['units'], 13)

    def test_crash_while_writing_the_temp_file(self):
        ledger = self.ledger()
        ledger.spend('videos', 3)
        good = self.path.read_text(encoding='utf-8')
        with patch('market.quota.os.fsync', side_effect=OSError('disk gone')):
            with self.assertLogs('market.quota', 'WARNING'):
                ledger.spend('videos', 4)
        self.assertEqual(self.path.read_text(encoding='utf-8'), good)
        self.assertEqual([p.name for p in self.folder.iterdir() if p.name != 'ledger.json.lock'], ['ledger.json'])

    def test_only_fourteen_days_are_kept(self):
        ledger = self.ledger()
        for day in range(20):
            ledger.spend('videos', day + 1)
            ledger.add_dollars(f'run{day}', 0.1)
            self.clock.advance(days=1)
        self.clock.advance(days=-1)
        ledger.spend('videos', 1)
        stored = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(len(stored['days']), KEEP_DAYS)
        newest = pacific_date(self.clock())
        oldest = (date.fromisoformat(newest) - timedelta(days=KEEP_DAYS - 1)).isoformat()
        self.assertEqual(min(stored['days']), oldest)
        self.assertEqual(max(stored['days']), newest)
        self.assertEqual(len(stored['dollars']), KEEP_DAYS)

    def test_corrupt_file_is_renamed_and_the_day_assumes_half_the_ceiling(self):
        self.folder.mkdir(parents=True)
        self.path.write_text('{not json', encoding='utf-8')
        with self.assertLogs('market.quota', 'WARNING'):
            ledger = self.ledger()
        self.assertTrue((self.folder / 'ledger.json.bad').exists())
        today = ledger.today()
        self.assertEqual((today['units'], today['others']), (0, GLOBAL_CEILING // 2))
        self.assertTrue(ledger.allow(SEARCH_COST, True))
        ledger.spend('videos', 1)
        # The assumption is stored with the day, so a restart keeps it.
        self.assertEqual(self.ledger().today()['others'], GLOBAL_CEILING // 2)
        # The assumption is a floor on the other modules' units, not an amount added on top of them.
        self.assertEqual(self.ledger(others=lambda day: 6000).today()['others'], 6000)
        self.assertTrue(self.ledger(others=lambda day: 4400).allow(101, False))
        self.assertFalse(self.ledger(others=lambda day: 8950).allow(101, False))

    def test_a_corrupt_ledger_does_not_blind_the_market_for_the_day(self):
        # Review 1: assumed 4,500 + SEO worst case 5,000 > 9,000 refused every call for the rest of the day.
        self.folder.mkdir(parents=True)
        self.path.write_text('{oops', encoding='utf-8')
        with self.assertLogs('market.quota', 'WARNING'):
            ledger = self.ledger(others=lambda day: seo_worst_case({}))
        self.assertEqual(ledger.refusal(1, False), '')
        self.assertEqual(ledger.refusal(SEARCH_COST, True), '')
        self.assertEqual(ledger.today()['all_modules'], seo_worst_case({}))

    def test_wrong_shapes_are_cleaned(self):
        self.folder.mkdir(parents=True)
        self.path.write_text(json.dumps({'days': {'2026-12-20': {'units': '7', 'searches': -3, 'by_method': 'x',
                                                                 'exhausted': 'yes'},
                                                  'not a date': {'units': 5}},
                                         'dollars': {'r1': {'usd': 'NaN', 'date': '2026-12-20'},
                                                     'r2': {'usd': 0.2, 'date': '2026-12-20'},
                                                     'r3': 'junk'}}), encoding='utf-8')
        ledger = self.ledger()
        today = ledger.today()
        self.assertEqual((today['units'], today['searches'], today['by_method'], today['exhausted']),
                         (7, 0, {}, False))
        self.assertAlmostEqual(ledger.dollars(), 0.2)

    def test_two_instances_on_one_file_never_lose_writes(self):
        first, second = self.ledger(), self.ledger()
        for _ in range(25):
            first.spend('videos', 1)
            second.spend('channels', 1)
        self.assertEqual(self.ledger().today()['units'], 50)
        self.assertEqual(first.today()['by_method'], {'videos': 25, 'channels': 25})

    def test_threads_share_the_lock(self):
        ledger = self.ledger()
        def work():
            for _ in range(40):
                ledger.spend('videos', 1)
        threads = [threading.Thread(target=work) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(self.ledger().today()['units'], 240)

    def test_missing_folder_is_created(self):
        self.assertFalse(self.folder.exists())
        self.ledger().spend('videos', 1)
        self.assertTrue(self.path.exists())


class RaceTests(LedgerCase):
    def test_two_threads_at_the_cap_never_both_pass(self):
        # Review 2: refusal() and spend() were two lock sections, so two calls at 1,199 both went out.
        import threading
        import time as time_module

        ledger = self.ledger()
        ledger.spend('videos', MARKET_UNITS_PER_DAY - 1)
        charge = Ledger.spend

        def slow_spend(this, endpoint, units):
            time_module.sleep(0.1)    # a slow charge after a separate check: the old two-step race
            charge(this, endpoint, units)
        patcher = patch.object(Ledger, 'spend', slow_spend)
        patcher.start()
        self.addCleanup(patcher.stop)
        inner = FakeInner()
        metered = MeteredYouTube(inner, ledger)
        barrier, results = threading.Barrier(2), []

        def call():
            barrier.wait()
            try:
                metered.get('videos', id='x')
                results.append('ok')
            except BudgetError:
                results.append('refused')
        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual(sorted(results), ['ok', 'refused'])
        self.assertEqual(self.ledger().today()['units'], MARKET_UNITS_PER_DAY)

    def test_two_processes_share_the_file_lock(self):
        # Another process has its own in-memory lock: only the ledger's file lock keeps the two apart.
        import threading
        first = self.ledger()
        first.spend('videos', MARKET_UNITS_PER_DAY - 1)
        second = self.ledger()
        second.lock = threading.RLock()            # as if it lived in the command line's process
        self.assertEqual(second.today()['units'], MARKET_UNITS_PER_DAY - 1)
        self.assertEqual(first.reserve('videos', 1), '')
        self.assertIn('units', second.reserve('videos', 1))   # it re-reads the file before charging
        self.assertEqual(self.ledger().today()['units'], MARKET_UNITS_PER_DAY)

    def test_a_held_file_lock_refuses_instead_of_racing(self):
        from market import quota as quota_module
        ledger = self.ledger()
        with patch.object(quota_module, 'FILE_LOCK_SECONDS', 0.05):
            with quota_module._file_lock(self.path) as held:
                self.assertTrue(held)
                # A different handle cannot take it while it is held (as another process would see it).
                with quota_module._file_lock(self.path, timeout=0.05) as other:
                    self.assertFalse(other)
        self.assertEqual(ledger.reserve('videos', 1), '')


class DollarTests(LedgerCase):
    def test_add_dollars_is_idempotent_per_run(self):
        ledger = self.ledger()
        ledger.add_dollars('run-a', 0.55)
        ledger.add_dollars('run-a', 0.55)
        self.assertAlmostEqual(ledger.dollars(), 0.55)
        ledger.add_dollars('run-b', 0.04)
        self.assertAlmostEqual(ledger.dollars(), 0.59)
        ledger.add_dollars('run-a', 0.60)   # a better estimate replaces the old one
        self.assertAlmostEqual(ledger.dollars(), 0.64)
        self.assertAlmostEqual(self.ledger().dollars(), 0.64)

    def test_repeat_keeps_the_first_day(self):
        ledger = self.ledger()
        ledger.add_dollars('run-a', 0.5)
        self.clock.advance(days=2)
        ledger.add_dollars('run-a', 0.7)
        self.assertEqual(ledger.dollars(1), 0)
        self.assertAlmostEqual(ledger.dollars(3), 0.7)

    def test_day_and_week_windows(self):
        ledger = self.ledger()
        ledger.add_dollars('d1', 0.5)
        self.clock.advance(days=3)
        ledger.add_dollars('d4', 0.25)
        today = ledger.today()
        self.assertAlmostEqual(today['dollars_day'], 0.25)
        self.assertAlmostEqual(today['dollars_week'], 0.75)
        self.clock.advance(days=4)   # d1 is now 7 days back: outside the 7-day window
        self.assertAlmostEqual(ledger.dollars(7), 0.25)
        self.assertEqual(ledger.dollars(1), 0)

    def test_bad_amounts_are_refused(self):
        ledger = self.ledger()
        for run_id, usd in (('', 1.0), ('r', float('nan')), ('r', float('inf')), ('r', -0.1), ('r', 'abc')):
            with self.assertRaises(ValueError):
                ledger.add_dollars(run_id, usd)
        self.assertEqual(ledger.dollars(7), 0)


class KeySafetyTests(LedgerCase):
    def test_fake_key_never_reaches_files_errors_or_logs(self):
        records = []
        handler = logging.Handler(logging.DEBUG)
        handler.emit = records.append
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        self.addCleanup(root.removeHandler, handler)
        self.addCleanup(root.setLevel, old_level)

        seen = []
        def ok_opener(request, timeout=None):
            seen.append(request)
            return io.BytesIO(b'{"items": []}')
        ledger = self.ledger()
        texts = []
        MeteredYouTube(YouTube(KEY, opener=ok_opener), ledger).get('videos', id='abc')
        self.assertNotIn(KEY, seen[0].full_url)
        self.assertEqual(seen[0].get_header('X-goog-api-key'), KEY)   # only ever in the header
        for reason in ('quotaExceeded', 'keyInvalid', 'forbidden'):
            try:
                MeteredYouTube(YouTube(KEY, opener=http_error(reason)), self.ledger()).get('search', q='x')
            except DiscoveryError as exc:
                texts += [str(exc), repr(exc), repr(exc.args)]
        try:
            MeteredYouTube(YouTube(KEY, opener=ok_opener), ledger).get('videos', id='abc')
        except BudgetError as exc:
            texts += [str(exc), repr(exc)]
        with patch('market.quota.os.replace', side_effect=OSError(KEY)):
            ledger.spend('videos', 1)   # a failing save logs only the error type
        self.folder.joinpath('ledger.json').write_text('{bad', encoding='utf-8')
        self.ledger().today()
        self.assertTrue(texts)
        for text in texts:
            self.assertNotIn(KEY, text)
        for record in records:
            self.assertNotIn(KEY, record.getMessage())
        for path in self.folder.rglob('*'):
            if path.is_file():
                self.assertNotIn(KEY, path.read_text(encoding='utf-8', errors='replace'), path.name)

    def test_market_package_files_hold_no_key(self):
        for path in MARKET_DIR.rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.json', '.jsonl', '.txt', '.md'):
                text = path.read_text(encoding='utf-8', errors='replace')
                self.assertNotIn(KEY, text, path.name)


if __name__ == '__main__':
    unittest.main()
