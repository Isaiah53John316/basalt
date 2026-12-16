"""Report completed Basalt prompt times by total length and reuse from existing engine logs."""

import argparse
import re
import statistics


def prompt_stats(lines):
    """Parse Basalt C++20 prompt log lines, return dict keyed by
    (('cold'|'cached'), prompt_tokens) -> list of float ms."""
    pat = re.compile(
        r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms'
    )
    result = {}
    for line in lines:
        m = pat.search(line)
        if not m:
            continue
        prompt, reused, read, ms = int(m[1]), int(m[2]), int(m[3]), int(m[4])
        if reused + read != prompt:          # skip incomplete reads
            continue
        if 'cancelled' in line.lower():      # skip cancelled
            continue
        key = ('cold' if reused == 0 else 'cached', prompt)
        result.setdefault(key, []).append(float(ms))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r", encoding="utf-8", errors="replace"))
    with parser.parse_args().log as log:
        samples = prompt_stats(log)
    print("tokens,cache,count,median_ms")
    for (kind, tokens), times in sorted(samples.items(), key=lambda item: item[0][::-1]):
        print(f"{tokens},{kind},{len(times)},{statistics.median(times)}")


if __name__ == "__main__":
    main()
