import argparse
import json
import os
from collections import Counter
from typing import Dict, List, Tuple

UNICODE_VARIANTS = {
    "ه (U+0647 Arabic Heh)": "\u0647",
    "ھ (U+06BE Do-chashmi Heh)": "\u06BE",
    "ہ (U+06C1 Urdu Heh Goal)": "\u06C1",
    "ي (U+064A Sindhi/Arabic Yeh)": "\u064A",
    "ی (U+06CC Urdu/Farsi Yeh)": "\u06CC",
    "ڪ (U+06AA Sindhi Swash Kaf)": "\u06AA",
    "ک (U+06A9 Sindhi Keheh / kh)": "\u06A9",
    "ك (U+0643 Arabic Kaf)": "\u0643",
    "ے (U+06D2 Urdu Bari Yeh)": "\u06D2",
    "ZWNJ (U+200C)": "\u200C",
    "ZWJ (U+200D)": "\u200D",
    "Replacement (U+FFFD)": "\uFFFD",
}

SPLIT_WORD_PAIRS = [
    ("آهي", "آھي"),
    ("هڪ", "ھڪ"),
    ("هن", "ھن"),
    ("هي", "ھي"),
    ("هو", "ھو"),
    ("شهر", "شھر"),
    ("اهو", "اھو"),
    ("شاهه", "شاھه"),
]

# Distinct Sindhi letters not used in standard Persian or Urdu
SINDHI_UNIQUE_CHARS = set("ٻڀٺٽڄڃڇڊڌڍڏڙڦڪڳڱڻ۽۾")
NON_SINDHI_MARKERS = {"\u06CC", "\u06D2", "\u06C1"}  # ی, ے, ہ


def load_directory_stats(folder: str) -> Tuple[Counter, Counter, Dict[str, List[str]]]:
    char_counts: Counter = Counter()
    word_counts: Counter = Counter()
    file_lines: Dict[str, List[str]] = {}

    if not os.path.isdir(folder):
        return char_counts, word_counts, file_lines

    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".txt"):
            continue
        fpath = os.path.join(folder, fname)
        lines: List[str] = []
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)
                    char_counts.update(stripped)
                    word_counts.update(stripped.split())
        file_lines[fname] = lines

    return char_counts, word_counts, file_lines


def analyze_lines(file_lines: Dict[str, List[str]]) -> dict:
    all_lines: List[str] = []
    before_do_chashmi: Counter = Counter()
    per_file = {}

    for fname, lines in file_lines.items():
        all_lines.extend(lines)
        word_lengths = [len(line.split()) for line in lines]

        farsi_yeh_lines = 0
        bari_yeh_lines = 0
        marker_without_sindhi = 0

        for line in lines:
            has_sindhi_unique = any(ch in SINDHI_UNIQUE_CHARS for ch in line)
            if "\u06CC" in line:
                farsi_yeh_lines += 1
            if "\u06D2" in line:
                bari_yeh_lines += 1
            if any(ch in NON_SINDHI_MARKERS for ch in line) and not has_sindhi_unique:
                marker_without_sindhi += 1

            for idx, ch in enumerate(line):
                if ch == "\u06BE":
                    prev = line[idx - 1] if idx > 0 else "<START>"
                    before_do_chashmi[prev] += 1

        per_file[fname] = {
            "total_lines": len(lines),
            "le_3_words": sum(1 for x in word_lengths if x <= 3),
            "le_5_words": sum(1 for x in word_lengths if x <= 5),
            "ge_150_words": sum(1 for x in word_lengths if x >= 150),
            "max_words": max(word_lengths, default=0),
            "lines_with_farsi_yeh": farsi_yeh_lines,
            "lines_with_urdu_bari_yeh": bari_yeh_lines,
            "lines_with_markers_no_sindhi_unique": marker_without_sindhi,
        }

    unique_lines = set(all_lines)
    top_before_heh = []
    for ch, count in before_do_chashmi.most_common(15):
        label = "<SPACE>" if ch == " " else ch
        codepoint = f"U+{ord(ch):04X}" if len(ch) == 1 else None
        top_before_heh.append({"char": label, "codepoint": codepoint, "count": count})

    return {
        "total_non_empty_lines": len(all_lines),
        "unique_lines": len(unique_lines),
        "exact_duplicate_lines": len(all_lines) - len(unique_lines),
        "top_chars_before_do_chashmi_heh": top_before_heh,
        "per_file": per_file,
    }


def main():
    parser = argparse.ArgumentParser(description="Read-only quality & Unicode audit for MehranLM corpus.")
    parser.add_argument("--corpus_dir", type=str, default="../Corpus/Cleaned")
    parser.add_argument("--testing_dir", type=str, default="../Corpus/Testing-data")
    parser.add_argument("--output_json", type=str, default="./QA/corpus_audit_report.json")
    args = parser.parse_args()

    clean_chars, clean_words, clean_file_lines = load_directory_stats(args.corpus_dir)
    test_chars, _, _ = load_directory_stats(args.testing_dir)
    line_stats = analyze_lines(clean_file_lines)

    unicode_comparison = {
        label: {
            "corpus_cleaned": clean_chars[ch],
            "testing_data": test_chars[ch],
        }
        for label, ch in UNICODE_VARIANTS.items()
    }

    split_pairs = [
        {"standard": a, "standard_count": clean_words[a], "variant": b, "variant_count": clean_words[b]}
        for a, b in SPLIT_WORD_PAIRS
    ]

    report = {
        "corpus_dir": args.corpus_dir,
        "testing_dir": args.testing_dir,
        "unicode_variants": unicode_comparison,
        "split_word_pairs": split_pairs,
        **line_stats,
    }

    print("=== 1. Unicode Variant Counts (Corpus/Cleaned vs Testing-data) ===")
    print(f"{'Character':32s} | {'Corpus/Cleaned':>14s} | {'Testing-data':>14s}")
    print("-" * 66)
    for label, counts in unicode_comparison.items():
        print(f"{label:32s} | {counts['corpus_cleaned']:14,d} | {counts['testing_data']:14,d}")

    print("\n=== 2. Split Sindhi Word Pairs (Corpus/Cleaned) ===")
    for item in split_pairs:
        print(f"{item['standard']:6s}: {item['standard_count']:8,d}  vs  {item['variant']:6s}: {item['variant_count']:8,d}")

    print("\n=== 3. Top Preceding Characters Before ھ (U+06BE) ===")
    for item in line_stats["top_chars_before_do_chashmi_heh"]:
        cp = f" ({item['codepoint']})" if item["codepoint"] else ""
        print(f"  {item['char']:8s}{cp:10s}: {item['count']:,d}")

    print("\n=== 4. Per-File Line Length & Script Marker Summary ===")
    for fname, stats in line_stats["per_file"].items():
        print(
            f"{fname:42s} | lines: {stats['total_lines']:7,d} | "
            f"<=3w: {stats['le_3_words']:6,d} | >=150w: {stats['ge_150_words']:5,d} | "
            f"ی/ے/ہ no-Sindhi-unique: {stats['lines_with_markers_no_sindhi_unique']:5,d}"
        )

    print("\n=== 5. Cross-File Exact Duplicates (Corpus/Cleaned) ===")
    print(
        f"Total: {line_stats['total_non_empty_lines']:,d} | "
        f"Unique: {line_stats['unique_lines']:,d} | "
        f"Exact duplicates: {line_stats['exact_duplicate_lines']:,d}"
    )

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved audit report to {args.output_json}")


if __name__ == "__main__":
    main()
