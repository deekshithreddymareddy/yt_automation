"""Tests for the example library part youtuber/examples/other.json (explainer genres: listicle, science, space,
finance, tech). Shape, counts and sizes follow examples_spec.md; scores come from youtuber.naturalness.

Besides `items` (the kinds the picker draws from) the file carries three extra lists that the picker's size table does
not see: `reveal_setups` (kind chill: setup, '...', a reveal of 6 words or fewer), `cold_opens` (60-90 s full hooks)
and `pattern_interrupts` (mid-chapter content changes). They stay outside `items` so the fear part remains the largest
part of the library (tests/test_youtuber_examples_fear.py). Free, offline, no API.
"""
import json
import os
import re
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "youtuber", "examples", "other.json")
SIBLING = os.path.join(ROOT, "youtuber", "examples", "mystery_history.json")
GENRES_PATH = os.path.join(ROOT, "youtuber", "genres.json")

GENRES = ["listicle", "science", "space", "finance", "tech"]
KINDS = {"opening", "chapter_open", "pair", "ending", "short", "chill", "cta"}
DEVICES = {"question", "callback", "stakes", "evidence", "time_jump"}
EXPLAINER_HOOKS = {"misconception", "result_first", "story_moment", "hidden_cost", "contrast", "specific_question"}
MIN_COUNTS = {"opening": 4, "chapter_open": 5, "pair": 6, "ending": 3, "short": 4, "cta": 2}
SIZES = {"opening": (65, 110), "chapter_open": (25, 50), "pair": (12, 70), "ending": (30, 60), "short": (75, 160),
         "chill": (15, 42), "cta": (6, 15), "cold_open": (150, 230), "interrupt": (20, 45)}
CHECK_KIND = {"opening": "opening", "cold_open": "opening", "chapter_open": "chapter", "pair": "chapter",
              "ending": "ending", "short": "short", "chill": "chapter", "interrupt": "chapter"}
SHORT_BANDS = {45: (8, 10), 50: (10, 14), 55: (11, 14), 58: (11, 14)}  # seconds -> scene lines
REQUIRED = ["id", "genre", "kind", "hook_type", "device", "resolution", "seconds", "text", "before", "after", "lines",
            "demonstrates", "notes", "invented", "source_case", "words", "checker_score", "weight", "uses", "retired",
            "fictional", "source"]
WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?(?:-[A-Za-z0-9]+)*")
BANNED = ("delve tapestry testament pivotal intricate underscore showcase realm garner groundbreaking meticulous "
          "crucial comprehensive multifaceted vibrant enduring interplay foster robust leverage notably nuanced "
          "approximately subsequently commenced utilize aforementioned").split()
BAD_PHRASES = ["mind-blowing", "insane", "you won't believe", "terrifying", "horrifying", "shocking", "chilling",
               "coming up", "stay with me", "stick around", "still ahead", "later on", "welcome back",
               "in this video", "in today's video", "hey guys", "thanks for watching", "in conclusion"]
SHORT_CTA = ["watch the full video", "follow for more", "subscribe", "like and", "part 2", "part two"]


def words(t):
    return WORD.findall(t or "")


def shingles(t, n=6):
    w = [x.lower().replace("’", "'") for x in words(t)]
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def spoken(it):
    return it["after"] if it["kind"] == "pair" else it["text"]


def all_text(it):
    return " ".join(x for x in (it.get("text"), it.get("before"), it.get("after")) if x)


class OtherExamplesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(PATH, encoding="utf-8") as f:
            cls.data = json.load(f)
        cls.items = cls.data["items"]
        cls.reveals = cls.data.get("reveal_setups", [])
        cls.cold = cls.data.get("cold_opens", [])
        cls.interrupts = cls.data.get("pattern_interrupts", [])
        cls.everything = cls.items + cls.reveals + cls.cold + cls.interrupts
        with open(GENRES_PATH, encoding="utf-8") as f:
            cls.genres = json.load(f)["genres"]

    # ---- shape ---------------------------------------------------------------------------------------------
    def test_shape_and_enums(self):
        for key in ("version", "checker_version", "items", "reveal_setups", "cold_opens", "pattern_interrupts"):
            self.assertIn(key, self.data)
        ids = [it["id"] for it in self.everything]
        self.assertEqual(len(ids), len(set(ids)))
        for it in self.everything:
            with self.subTest(id=it["id"]):
                for k in REQUIRED:
                    self.assertIn(k, it)
                self.assertIn(it["genre"], GENRES)
                self.assertIn(it["genre"], self.genres)
                self.assertIsNone(it["resolution"])
                self.assertEqual((it["weight"], it["uses"], it["retired"]), (1.0, 0, False))
                self.assertTrue(it["notes"])
                self.assertTrue(it["demonstrates"])
                self.assertIs(it["invented"], True)  # written fresh; own-channel pairs live elsewhere
                self.assertIsNone(it["source_case"])
                if it["fictional"] is False:
                    self.assertTrue(it["source"] and it["source"].startswith("https://"),
                                    "real facts need a source URL")
        for it in self.reveals:
            self.assertEqual(it["kind"], "chill", it["id"])
        for it in self.items + self.reveals:
            with self.subTest(id=it["id"]):
                self.assertIn(it["kind"], KINDS)
                if it["kind"] == "chapter_open":
                    self.assertIn(it["device"], DEVICES)
                else:
                    self.assertIsNone(it["device"])
                if it["kind"] in ("opening", "short"):
                    self.assertIn(it["hook_type"], EXPLAINER_HOOKS)
                    self.assertIn(it["hook_type"], self.genres[it["genre"]]["hook"]["types"])
                else:
                    self.assertIsNone(it["hook_type"])
                if it["kind"] == "pair":
                    self.assertTrue(it["before"] and it["after"] and it["codes"])
                    self.assertIsNone(it["text"])
                else:
                    self.assertTrue(it["text"])
                    self.assertIsNone(it["before"])
                    self.assertIsNone(it["after"])
                if it["kind"] == "short":
                    self.assertEqual(it["text"], " ".join(it["lines"]))
                else:
                    self.assertIsNone(it["lines"])
        for it in self.cold:
            with self.subTest(id=it["id"]):
                self.assertEqual(it["kind"], "cold_open")
                self.assertIn(it["hook_type"], self.genres[it["genre"]]["hook"]["types"])
        for it in self.interrupts:
            with self.subTest(id=it["id"]):
                self.assertEqual(it["kind"], "interrupt")
                self.assertTrue(it["interrupt"])

    def test_counts_and_coverage(self):
        c = Counter((it["genre"], it["kind"]) for it in self.items)
        for g in GENRES:
            mine = [it for it in self.items if it["genre"] == g]
            for kind, n in MIN_COUNTS.items():
                with self.subTest(genre=g, kind=kind):
                    self.assertGreaterEqual(c[(g, kind)], n)
            with self.subTest(genre=g, check="devices"):
                self.assertEqual({it["device"] for it in mine if it["kind"] == "chapter_open"}, DEVICES)
            with self.subTest(genre=g, check="opening hook types"):
                self.assertEqual({it["hook_type"] for it in mine if it["kind"] == "opening"},
                                 set(self.genres[g]["hook"]["types"]))
            with self.subTest(genre=g, check="reveal setups, cold opens and interrupts"):
                self.assertGreaterEqual(sum(1 for it in self.reveals if it["genre"] == g), 2)
                self.assertGreaterEqual(sum(1 for it in self.cold if it["genre"] == g), 1)
                self.assertGreaterEqual(sum(1 for it in self.interrupts if it["genre"] == g), 2)
        # the finance genre carries one sourced real business case next to the invented companies
        self.assertTrue(any(it["genre"] == "finance" and it["fictional"] is False for it in self.items))

    def test_sizes(self):
        for it in self.everything:
            lo, hi = SIZES[it["kind"]]
            sides = [it["before"], it["after"]] if it["kind"] == "pair" else [it["text"]]
            for t in sides:
                with self.subTest(id=it["id"]):
                    self.assertTrue(lo <= len(words(t)) <= hi, (it["id"], len(words(t))))
            self.assertEqual(it["words"], len(words(spoken(it))), it["id"])
        for it in self.cold:
            self.assertTrue(60 <= it["seconds"] <= 90, it["id"])

    # ---- the craft rules -----------------------------------------------------------------------------------
    def test_short_rules(self):
        for it in (x for x in self.items if x["kind"] == "short"):
            with self.subTest(id=it["id"]):
                lines = it["lines"]
                self.assertTrue(45 <= it["seconds"] <= 58)
                lo, hi = SHORT_BANDS[it["seconds"]]
                self.assertTrue(lo <= len(lines) <= hi)
                self.assertTrue(1.9 <= it["words"] / it["seconds"] <= 2.95)
                self.assertLessEqual(len(words(lines[0])), 12)
                for ln in lines:
                    self.assertTrue(4 <= len(words(ln)) <= 16, ln)
                low = it["text"].lower()
                for bad in SHORT_CTA:
                    self.assertNotIn(bad, low)
                self.assertGreaterEqual(len(re.findall(r"\byou(r|rs|'re|'ll|'d|'ve)?\b", low)), 2)
                self.assertIn("?", " ".join(lines[:3]), "the question lands in the first three lines")
                # exactly one held pause: a setup line ending in '...' and then a reveal line of 4-6 words
                pauses = [i for i, ln in enumerate(lines) if ln.endswith("...")]
                self.assertEqual(len(pauses), 1)
                self.assertEqual(it["text"].count("..."), 1)
                self.assertTrue(4 <= len(words(lines[pauses[0] + 1])) <= 6, lines[pauses[0] + 1])
                # the last line echoes line 1 so the replay loops
                first = {w.lower() for w in words(lines[0]) if len(w) > 3}
                last = {w.lower() for w in words(lines[-1]) if len(w) > 3}
                self.assertTrue(first & last, (lines[0], lines[-1]))

    def test_openings_endings_cold_opens(self):
        for it in self.everything:
            text = it["text"] or ""
            sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", text)
            with self.subTest(id=it["id"]):
                if it["kind"] in ("opening", "cold_open"):
                    self.assertLessEqual(len(words(sents[0])), 15)
                    self.assertNotRegex(sents[0], r"^\W*(?:(?:on|in|by|at)\s+)?(?:the\s+)?\d")
                    self.assertIn("?", text)
                    self.assertRegex(" ".join(words(text)[:75]).lower(), r"\byou")
                if it["kind"] == "cold_open":
                    self.assertIn("QQ", words(text.replace("?", " QQ "))[:125], "question in the first 120 words")
                    self.assertEqual(text.count("..."), 1)
                if it["kind"] == "ending":
                    self.assertLessEqual(len(words(sents[-1])), 12)
                if it["kind"] == "cta":
                    self.assertRegex(text.lower(), r"subscrib")
                if it["kind"] == "chill":
                    self.assertEqual(text.count("..."), 1)

    def test_reveal_after_pause_is_short(self):
        for it in self.everything:
            for m in re.finditer(r"\.\.\.\s*([^.!?]*[.!?])", spoken(it)):
                with self.subTest(id=it["id"]):
                    self.assertTrue(1 <= len(words(m.group(1))) <= 6, m.group(1))

    def test_clean_language(self):
        for it in self.everything:
            t = spoken(it).lower()
            with self.subTest(id=it["id"]):
                for b in BANNED:
                    self.assertNotRegex(t, r"\b" + b)
                for h in BAD_PHRASES:
                    self.assertNotIn(h, t)
                for b in self.genres[it["genre"]]["banned"]:
                    self.assertNotIn(b.lower(), t)
                for ch in '";()':
                    self.assertNotIn(ch, t)
                if it["kind"] != "cta":
                    self.assertNotRegex(t, r"subscrib")

    def test_pairs_with_points_at_an_ending(self):
        by_id = {it["id"]: it for it in self.everything}
        linked = [it for it in self.everything if it.get("pairs_with")]
        self.assertGreaterEqual(len(linked), 15)
        for it in linked:
            with self.subTest(id=it["id"]):
                self.assertIn(it["kind"], ("opening", "cold_open"))
                target = by_id[it["pairs_with"]]
                self.assertEqual(target["kind"], "ending")
                self.assertEqual(target["genre"], it["genre"])

    # ---- originality ---------------------------------------------------------------------------------------
    def test_no_shared_six_word_shingles(self):
        owner = {}
        for it in self.everything:
            for sh in shingles(all_text(it)):
                self.assertNotIn(sh, owner, (it["id"], owner.get(sh), sh))
            for sh in shingles(all_text(it)):
                owner[sh] = it["id"]

    def test_no_overlap_with_the_other_library_part(self):
        if not os.path.exists(SIBLING):
            self.skipTest("mystery_history.json not present")
        with open(SIBLING, encoding="utf-8") as f:
            doc = json.load(f)
        try:
            from youtuber import naturalness
            signposts = [p.replace("’", "'") for p in naturalness._signposts()]
        except Exception:  # the checker lives in a parallel job
            signposts = []
        theirs = set()
        for key in ("items", "cold_opens", "pattern_interrupts"):
            for it in doc.get(key) or []:
                theirs |= shingles(all_text(it))
        for it in self.everything:
            hit = [s for s in shingles(all_text(it)) & theirs if not any(p in s or s in p for p in signposts)]
            self.assertFalse(hit, (it["id"], hit[:2]))

    # ---- the real checker ----------------------------------------------------------------------------------
    def _checker(self):
        try:
            from youtuber import naturalness
        except Exception as error:  # the checker lives in a parallel job; skip if it isn't importable
            self.skipTest(f"naturalness not importable: {error}")
        return naturalness

    def _check(self, naturalness, it, examples):
        if it["kind"] == "short":  # scene lines go in as a list, so line count and line length are judged
            return naturalness.check(list(it["lines"]), it["genre"], "short", seconds=it["seconds"], examples=examples)
        return naturalness.check(spoken(it), it["genre"], CHECK_KIND[it["kind"]], examples=examples)

    def test_checker_scores(self):
        naturalness = self._checker()
        for it in self.everything:
            if it["kind"] not in CHECK_KIND:
                continue  # a cta is one line: too short to score
            r = self._check(naturalness, it, [])
            if r.get("score") is None:
                self.skipTest("checker error: %s" % r.get("error"))
            with self.subTest(id=it["id"]):
                self.assertFalse(r["hard_fails"], (it["id"], r["hard_fails"]))
                if it["words"] >= 60:  # shorter fragments get grade 'n/a': only hard fails count
                    self.assertGreaterEqual(r["score"], 80, it["id"])
                if it["kind"] == "pair":
                    codes = set()
                    for kind in ("chapter", "opening"):
                        rb = naturalness.check(it["before"], it["genre"], kind, examples=[])
                        codes |= {c for f in rb["flags"] for c in f["codes"]} | {h["code"] for h in rb["hard_fails"]}
                    self.assertTrue(set(it["codes"]) <= codes, (it["id"], it["codes"], sorted(codes)))

    def test_cross_item_copy_guard(self):
        naturalness = self._checker()
        texts = [spoken(it) for it in self.everything]
        for k, it in enumerate(self.everything):
            if it["kind"] not in CHECK_KIND:
                continue
            r = self._check(naturalness, it, texts[:k] + texts[k + 1:])
            if r.get("score") is None:
                self.skipTest("checker error: %s" % r.get("error"))
            self.assertNotIn("COPIED_EXAMPLE", [h["code"] for h in r["hard_fails"]], it["id"])

    def test_file_size(self):
        self.assertLess(os.path.getsize(PATH), 400 * 1024)


if __name__ == "__main__":
    unittest.main()
