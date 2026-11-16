import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from temperature import temperature_at_step, validate_schedule


class TemperatureTests(unittest.TestCase):
    def config(self, schedule):
        return {'schedule': schedule, 'start': 0.01,
                'end': 0.01 if schedule == 'fixed' else 0.005, 'history_policy': 'retain_ema'}

    def test_endpoints_and_monotonic_cooling(self):
        for schedule in ('fixed', 'linear', 'cosine'):
            config = self.config(schedule)
            validate_schedule(config, 0.01)
            values = [temperature_at_step(config, s, 40) for s in range(40)]
            self.assertEqual(values[0], config['start'])
            self.assertAlmostEqual(values[-1], config['end'])
            self.assertTrue(all(a >= b > 0 for a, b in zip(values, values[1:])))

    def test_linear_and_cosine_are_distinct_between_same_endpoints(self):
        linear = temperature_at_step(self.config('linear'), 10, 40)
        cosine = temperature_at_step(self.config('cosine'), 10, 40)
        self.assertGreater(cosine, linear)
        self.assertAlmostEqual(cosine, 0.005 + 0.005 * (1 + math.cos(math.pi * 10 / 39)) / 2)

    def test_no_restart_at_second_epoch(self):
        for schedule in ('linear', 'cosine'):
            before = temperature_at_step(self.config(schedule), 19, 40)
            after = temperature_at_step(self.config(schedule), 20, 40)
            self.assertLess(after, before)
            self.assertLess(after, 0.01)

    def test_invalid_temperature_rejected(self):
        for end in (0, -1, float('nan'), float('inf'), 0.02, True):
            config = self.config('linear')
            config['end'] = end
            with self.assertRaises(ValueError):
                validate_schedule(config, 0.01)
        with self.assertRaises(ValueError):
            temperature_at_step(self.config('linear'), 40, 40)


if __name__ == '__main__':
    unittest.main()
