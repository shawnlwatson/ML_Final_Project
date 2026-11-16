"""Global-temperature schedules evaluated once before each training batch."""
import math


def validate_schedule(settings, initial_temperature):
    if settings['schedule'] not in ('fixed', 'linear', 'cosine'):
        raise ValueError('temperature.schedule must be fixed, linear, or cosine')
    start, end = settings['start'], settings['end']
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
               and math.isfinite(x) and x > 0 for x in (start, end)):
        raise ValueError('Temperature endpoints must be finite and strictly positive')
    if start != initial_temperature:
        raise ValueError('temperature.start must equal training.temp')
    if settings['schedule'] == 'fixed' and start != end:
        raise ValueError('A fixed schedule requires equal start and end temperatures')
    if settings['schedule'] != 'fixed' and end > start:
        raise ValueError('Cooling requires end <= start')
    if settings['history_policy'] != 'retain_ema':
        raise ValueError('Only the documented retain_ema temperature history policy is supported')


def temperature_at_step(settings, step, total_steps):
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError('Step must be in [0, total_steps) with total_steps positive')
    start, end = settings['start'], settings['end']
    if settings['schedule'] == 'fixed' or total_steps == 1:
        return float(start)
    progress = step / (total_steps - 1)
    if settings['schedule'] == 'linear':
        return start + (end - start) * progress
    if settings['schedule'] == 'cosine':
        return end + (start - end) * (1 + math.cos(math.pi * progress)) / 2
    raise ValueError('Unknown temperature schedule')
