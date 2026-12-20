"""Keep kernel span boundaries without the production profiler."""

from contextlib import nullcontext


class _Timing:
    active = None

    def span(self, *args, **kwargs):
        return nullcontext()


timing = _Timing()


def measured_device(label, fn, *args, **kwargs):
    return fn(*args, **kwargs)
