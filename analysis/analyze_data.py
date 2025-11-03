#!/usr/bin/env python3
"""Simple data analysis for Team2_MLHackathon Data files.

Produces analysis/stats.json and analysis/report.md and optional figures.
"""
from pathlib import Path
import json
from collections import Counter
import statistics
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / 'Data' / 'Data'
OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


def count_vowels_consonants(text):
    """Count vowels and consonants in text."""
    vowels = set('aeiouAEIOU')
    consonants = set('bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ')
    
    vowel_count = 0
    consonant_count = 0
    
    for char in text:
        if char in vowels:
            vowel_count += 1
        elif char in consonants:
            consonant_count += 1
    
    return vowel_count, consonant_count


def analyze_file(path: Path):
    counts = Counter()
    lengths = []
    total_lines = 0
    empty_lines = 0
    duplicates = 0
    seen = set()
    samples = []
    full_text = []

    with path.open('r', encoding='utf-8', errors='replace') as f:
        for i, raw in enumerate(f, start=1):
            line = raw.rstrip('\n')
            if i <= 30:
                samples.append(line)
            total_lines += 1
            if not line.strip():
                empty_lines += 1
            counts[line] += 1
            lengths.append(len(line))
            full_text.append(line)
            if line in seen:
                duplicates += 1
            else:
                seen.add(line)

    top10 = counts.most_common(50)
    
    # Count vowels and consonants
    text_combined = ''.join(full_text)
    vowel_count, consonant_count = count_vowels_consonants(text_combined)
    total_letters = vowel_count + consonant_count
    vowel_percentage = (vowel_count / total_letters * 100) if total_letters > 0 else 0
    consonant_percentage = (consonant_count / total_letters * 100) if total_letters > 0 else 0

    stats = {
        'path': str(path),
        'total_lines': total_lines,
        'empty_lines': empty_lines,
        'duplicate_lines': duplicates,
        'unique_lines': len(seen),
        'avg_length_chars': statistics.mean(lengths) if lengths else 0,
        'median_length_chars': statistics.median(lengths) if lengths else 0,
        'min_length_chars': min(lengths) if lengths else 0,
        'max_length_chars': max(lengths) if lengths else 0,
        'vowel_count': vowel_count,
        'consonant_count': consonant_count,
        'vowel_percentage': vowel_percentage,
        'consonant_percentage': consonant_percentage,
        'top_tokens': top10,
        'sample_lines': samples
    }
    return stats, lengths


def try_plot_hist(lengths, out_path: Path, title: str = 'Line length distribution'):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False
    plt.figure(figsize=(6, 4))
    plt.hist(lengths, bins=40, color='#2b8cbe')
    plt.title(title)
    plt.xlabel('Line length (chars)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return True


def main():
    corpus = DATA_DIR / 'corpus.txt'
    testf = DATA_DIR / 'test.txt'
    files = [corpus, testf]
    results = {}
    figures_made = []

    for p in files:
        if not p.exists():
            print(f'WARNING: missing file {p}', file=sys.stderr)
            continue
        stats, lengths = analyze_file(p)
        results[p.name] = stats
        fig_path = FIG_DIR / f'{p.name}_length_hist.png'
        ok = try_plot_hist(lengths, fig_path, title=f'{p.name} line length')
        if ok:
            figures_made.append(str(fig_path))

    # Write JSON
    out_json = OUT_DIR / 'stats.json'
    with out_json.open('w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Write a human-readable report
    out_md = OUT_DIR / 'report.md'
    with out_md.open('w', encoding='utf-8') as f:
        f.write('# Data analysis report\n\n')
        for name, s in results.items():
            f.write(f'## {name}\n')
            f.write(f"- path: {s['path']}\n")
            f.write(f"- total lines: {s['total_lines']}\n")
            f.write(f"- empty lines: {s['empty_lines']}\n")
            f.write(f"- duplicate lines: {s['duplicate_lines']}\n")
            f.write(f"- unique lines: {s['unique_lines']}\n")
            f.write(f"- length (chars): min {s['min_length_chars']}, median {s['median_length_chars']}, avg {s['avg_length_chars']:.2f}, max {s['max_length_chars']}\n")
            f.write(f"- vowels: {s['vowel_count']:,} ({s['vowel_percentage']:.2f}%)\n")
            f.write(f"- consonants: {s['consonant_count']:,} ({s['consonant_percentage']:.2f}%)\n")
            f.write('\n')
            f.write('Top 20 tokens (token, count):\n\n')
            for tok, c in s['top_tokens'][:20]:
                f.write(f'- {tok!r}: {c}\n')
            f.write('\nSample lines:\n\n')
            for line in s['sample_lines']:
                f.write(f'- {line}\n')
            f.write('\n')

        if figures_made:
            f.write('## Figures generated\n')
            for fig in figures_made:
                f.write(f'- {fig}\n')

    print('Analysis complete. Wrote:', out_json, out_md)


if __name__ == '__main__':
    main()
