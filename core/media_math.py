"""Integer calculations for the editing deck. No user expressions are evaluated."""
import re

HELP = ("Use /media tc FRAME FPS (integer fps, zero-based MM:SS:FF), "
        "/media pcm MS HZ CHANNELS BITS (payload bytes, whole frames), "
        "or /media union START-END ... (distinct frames, end excluded).")


def calculate(query):
    if len(query) > 4096:
        return HELP
    parts = query.lower().split()
    if not parts:
        return HELP
    op, *args = parts
    if op == "union" and args:
        intervals = []
        for arg in args:
            if not re.fullmatch(r"[0-9]{1,12}-[0-9]{1,12}", arg):
                return HELP
            start, end = map(int, arg.split("-"))
            if end < start:
                return HELP
            intervals.append((start, end))
        covered = right = 0
        for start, end in sorted(intervals):
            covered += max(0, end - max(start, right))
            right = max(right, end)
        return str(covered)
    if any(not re.fullmatch(r"[0-9]{1,12}", a) for a in args):
        return HELP
    if op == "tc" and len(args) == 2:
        frame, fps = map(int, args)
        if 1 <= fps <= 100:
            seconds, ff = divmod(frame, fps)
            minutes, ss = divmod(seconds, 60)
            return f"{minutes:02}:{ss:02}:{ff:02}"
    if op == "pcm" and len(args) == 4:
        ms, hz, channels, bits = map(int, args)
        if hz and channels and bits in (8, 16, 24, 32, 64):
            return str((ms * hz // 1000) * channels * (bits // 8))
    return HELP
