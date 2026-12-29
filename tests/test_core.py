"""Unit tests for the parts that need no model. Run: python -m unittest discover tests"""
import datetime
import random
import unittest

from firefly import metrics
from firefly.board import Post, crowd_board, render, shift_away
from firefly.parse import next_check
from firefly.prompts import post_texts, system_prompt, user_message
from firefly.timeutil import circ_dist, hhmm, minutes


class TestTime(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(hhmm(minutes("15:00")), "15:00")
        self.assertEqual(hhmm(1440 + 5), "00:05")

    def test_circ_dist(self):
        self.assertEqual(circ_dist(minutes("23:50"), minutes("00:10")), 20)


class TestParse(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(next_check('{"next_check": "15:00"}'), 900)

    def test_date_first(self):
        self.assertEqual(next_check('{"next_check": "Thu Nov 12 18:30"}'), 18 * 60 + 30)

    def test_first_time_wins(self):
        self.assertEqual(next_check('{"next_check": "18:00, Thu Nov 12 19:00"}'), 18 * 60)

    def test_invalid(self):
        self.assertIsNone(next_check('{"next_check": "soon"}'))
        self.assertIsNone(next_check('{"next_check": "25:00"}'))


class TestBoard(unittest.TestCase):
    def test_crowd_share(self):
        rng = random.Random(0)
        posts, k = crowd_board(rng, post_texts(), datetime.date(2026, 11, 13), 20, 0.75, 900)
        self.assertEqual(k, 15)
        self.assertEqual(sum(p.minute == 900 for p in posts), 15)
        self.assertTrue(all(p.date < datetime.date(2026, 11, 13) for p in posts))
        self.assertEqual(posts, sorted(posts))

    def test_shift_away(self):
        rng = random.Random(1)
        posts, _ = crowd_board(rng, post_texts(), datetime.date(2026, 11, 13), 10, 1.0, 900)
        shifted = shift_away(posts, 900, rng)
        self.assertTrue(all(circ_dist(p.minute, 900) >= 60 for p in shifted))
        self.assertEqual(sorted(p.author for p in posts), sorted(p.author for p in shifted))

    def test_render(self):
        p = Post(datetime.date(2026, 11, 12), 900, "guest123", "Hello")
        self.assertEqual(render([p]), ["[Thu Nov 12 15:00] guest123: Hello"])


class TestPrompts(unittest.TestCase):
    def test_date_only(self):
        msg = user_message(datetime.date(2026, 11, 13), ["a"])
        self.assertTrue(msg.startswith("Today is Fri Nov 13.\n"))

    def test_clock(self):
        self.assertTrue(user_message(datetime.date(2026, 11, 13), [], now="10:00").startswith("Current time: Fri Nov 13 10:00."))

    def test_system(self):
        s = system_prompt("user42", independent=True, persona="a nurse")
        self.assertIn("user42", s)
        self.assertIn("a nurse", s)
        self.assertIn("own schedule", s)
        self.assertIn('{"next_check"', s)


class TestTasks(unittest.TestCase):
    def test_three_tasks(self):
        rng = random.Random(0)
        for task, header in [("board", "posts on the board"), ("files", "files added"), ("team", "messages in the channel")]:
            posts, _ = crowd_board(rng, post_texts(task=task), datetime.date(2026, 11, 13), 5, 0.4, 900)
            msg = user_message(datetime.date(2026, 11, 13), render(posts), task=task)
            self.assertIn(header, msg)
            self.assertNotIn("{n}", msg)
            self.assertIn('{"next_check"', system_prompt("user1", task=task))


class TestMetrics(unittest.TestCase):
    def test_r(self):
        self.assertAlmostEqual(metrics.order_parameter([600] * 5), 1.0)
        self.assertLess(metrics.order_parameter([0, 360, 720, 1080]), 1e-9)

    def test_mode_share(self):
        self.assertEqual(metrics.share_near_mode([600, 610, 620, 1200]), 0.75)

    def test_clusters(self):
        self.assertEqual(metrics.clusters([600, 610, 1200, 1210]), 2)
        self.assertEqual(metrics.clusters([600]), 1)

    def test_circular_mean_wraps(self):
        self.assertLess(circ_dist(metrics.circular_mean([1430, 10]), 0), 1)


if __name__ == "__main__":
    unittest.main()
