"""Automatic diagnostics: quick warning lights, not measures of meaning.

These measures help find problems, such as a rewrite that dropped a name or a
number, or a "rewrite" that is just a copy of the source. They cannot see a
dropped "not" or swapped roles; whether meaning was kept is decided by people.

Per output:

- ``tfidf_cosine``: similarity of the word and two-word-sequence profiles of
  source and rewrite (TF-IDF, fitted on the 80 source passages).
- ``jaccard_words``: share of distinct words the two texts have in common.
- ``char_similarity``: letter-by-letter similarity.
- ``exact_copy``: the rewrite equals the source (ignoring case, quote style,
  and final punctuation).
- ``names_*`` and ``numbers_*``: names and numbers of the source kept in, or
  added by, the rewrite.
- ``rewrite_word_count`` and ``source_word_count``.

Copy control: the unchanged source is added once per passage and style as an
output of the pseudo-model ``control`` with strategy ``COPY``. It shows the
scores of perfect content preservation with no change of style.
"""

import csv
import difflib
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .data import Source
from .prompts import STYLES

logger = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")
_UNITS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    w: 10 * i
    for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split())
    if w != "_"
}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_NUM_TOKEN = re.compile(
    r"\d{1,2}:\d{2}|\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?|[a-z]+(?:-[a-z]+)?", re.IGNORECASE
)
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")

TITLES = {"mr", "mrs", "ms", "dr", "prof", "i"}
# Sentence-initial proper nouns that never appear later in a sentence in the
# 80 source passages, listed by hand before any evaluation.
SUPPLEMENTARY_PROPER_NOUNS = {"Alice", "Philadelphia"}

DIAGNOSTIC_COLUMNS = [
    "output_id",
    "task_id",
    "model_key",
    "phase",
    "sentence_id",
    "split",
    "source_family",
    "target_style",
    "strategy",
    "is_control",
    "collection_status",
    "fallback_used",
    "plan_status",
    "plan_word_count",
    "original_text",
    "extracted_rewrite",
    "tfidf_cosine",
    "jaccard_words",
    "char_similarity",
    "exact_copy",
    "names_in_source",
    "names_all_preserved",
    "names_preserved_share",
    "names_missing",
    "names_added",
    "numbers_in_source",
    "numbers_all_preserved",
    "numbers_missing",
    "numbers_added",
    "rewrite_word_count",
    "source_word_count",
]


def _token_value(token: str) -> float | None:
    """Read the numeric value of one token.

    Args:
        token: A token such as ``12``, ``2.5``, ``5:00``, ``3rd``, ``seven``, or ``twenty-five``.

    Returns:
        The value, or ``None`` if the token is not a number.
    """
    t = token.lower()
    if re.fullmatch(r"\d{1,2}:\d{2}", t):
        hours, minutes = t.split(":")
        return float(hours) + float(minutes) / 60
    match = re.fullmatch(r"(\d+(?:,\d{3})*(?:\.\d+)?)(?:st|nd|rd|th)?", t)
    if match:
        return float(match.group(1).replace(",", ""))
    if t in _UNITS:
        return float(_UNITS[t])
    if t in _TENS:
        return float(_TENS[t])
    if "-" in t:
        tens, unit = t.split("-", 1)
        if tens in _TENS and unit in _UNITS and _UNITS[unit] < 10:
            return float(_TENS[tens] + _UNITS[unit])
    return None


def extract_numbers(text: str) -> list[float]:
    """Find the numeric values in a text.

    Handles digits ("10", "225,000", "2.5", "5:00"), number words up to the
    billions ("two million", "twenty-five", "one hundred and five"), and
    digits with scale words ("495 million"). Not handled: vague amounts
    (several, a couple, most), "a" meaning one, fractions in words, and roman
    numerals.

    Args:
        text: The text.

    Returns:
        The values, in order.
    """
    values: list[float] = []
    current = total = 0.0
    in_number = False
    tokens = _NUM_TOKEN.findall(text or "")
    for i, token in enumerate(tokens):
        low = token.lower()
        value = _token_value(token)
        if value is not None:
            if in_number and current and not (current >= 20 and value < 10 and low in _UNITS):
                values.append(total + current)
                total, current = 0.0, 0.0
            current += value
            in_number = True
        elif low in _SCALES and in_number:
            scale = _SCALES[low]
            if scale >= 1000:
                total += (current or 1) * scale
                current = 0.0
            else:
                current = (current or 1) * scale
        elif (
            low == "and"
            and in_number
            and i + 1 < len(tokens)
            and _token_value(tokens[i + 1]) is not None
            and current >= 100
        ):
            continue
        else:
            if in_number:
                values.append(total + current)
            total, current, in_number = 0.0, 0.0, False
    if in_number:
        values.append(total + current)
    return [round(v, 6) for v in values]


def _numbers_to_digits(text: str) -> str:
    """Replace single number words with digits, so "five" and "5" match.

    Args:
        text: Lower-case text.

    Returns:
        The text with unit and tens words (and forms like "twenty-five") as digits.
    """

    def replace(match: re.Match) -> str:
        """Turn one matched number word into digits when it is a whole number."""
        value = _token_value(match.group(0))
        return str(int(value)) if value is not None and float(value).is_integer() else match.group(0)

    words = "|".join(sorted([*_UNITS, *_TENS], key=len, reverse=True))
    return re.sub(rf"\b(?:{words})(?:-(?:{'|'.join(_UNITS)}))?\b", replace, text)


def normalize_text(text: str) -> str:
    """Normalize a text for comparison.

    Curly quotes become straight quotes, long dashes become hyphens, the text
    is lower-cased, number words become digits, and spaces are collapsed.

    Args:
        text: The text.

    Returns:
        The normalized text.
    """
    t = (text or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("–", "-").replace("—", "-").casefold()
    t = _numbers_to_digits(t)
    return _WHITESPACE.sub(" ", t).strip()


def _copy_key(text: str) -> str:
    """Reduce a text to the form used to detect copies (no final punctuation or quotes).

    Args:
        text: The text.

    Returns:
        The comparison key.
    """
    return re.sub(r"[\s\"'.,;:!?]+$", "", normalize_text(text)).strip("\"' ")


def is_exact_copy(source: str, rewrite: str) -> bool:
    """Tell whether a rewrite is the source unchanged.

    Args:
        source: The source passage.
        rewrite: The rewrite.

    Returns:
        ``True`` if they are equal apart from case, quote style, number
        words versus digits, spacing, and final punctuation.
    """
    return _copy_key(source) == _copy_key(rewrite)


def compare_numbers(source: str, rewrite: str) -> dict:
    """Compare the numbers of a source and its rewrite.

    Args:
        source: The source passage.
        rewrite: The rewrite.

    Returns:
        ``numbers_in_source``, ``numbers_missing``, ``numbers_added`` (values
        separated by ``; ``), and ``numbers_all_preserved`` (``NA`` when the
        source has no numbers).
    """
    src, rew = extract_numbers(source), extract_numbers(rewrite)
    missing = [v for v in dict.fromkeys(src) if v not in rew]
    added = [v for v in dict.fromkeys(rew) if v not in src]
    return {
        "numbers_in_source": len(set(src)),
        "numbers_missing": "; ".join(f"{v:g}" for v in missing),
        "numbers_added": "; ".join(f"{v:g}" for v in added),
        "numbers_all_preserved": (not missing) if src else "NA",
    }


def jaccard_words(source: str, rewrite: str) -> float:
    """Share of distinct words that two texts have in common.

    Args:
        source: The source passage.
        rewrite: The rewrite.

    Returns:
        Words in both divided by words in either (1.0 for two empty texts).
    """
    a = set(re.findall(r"\w+", normalize_text(source)))
    b = set(re.findall(r"\w+", normalize_text(rewrite)))
    return round(len(a & b) / len(a | b), 4) if a | b else 1.0


def char_similarity(source: str, rewrite: str) -> float:
    """Letter-by-letter similarity of two texts.

    Args:
        source: The source passage.
        rewrite: The rewrite.

    Returns:
        A value from 0 (nothing in common) to 1 (identical).
    """
    return round(difflib.SequenceMatcher(None, source, rewrite).ratio(), 4)


def _strip_possessive(token: str) -> str:
    """Remove a final 's from a word.

    Args:
        token: A word.

    Returns:
        The word without its possessive ending.
    """
    return re.sub(r"['’]s$", "", token)


def _sentence_starts(text: str) -> set[int]:
    """Find where sentences start in a text.

    Args:
        text: The text.

    Returns:
        Character positions of sentence starts.
    """
    starts = {0}
    for match in re.finditer(r"[.!?]\s+", text):
        starts.add(match.end())
    return starts


class Diagnostician:
    """Computes the diagnostics, using the 80 source passages as the reference collection.

    The reference collection is fixed before any evaluation. It is used to fit
    the TF-IDF weights and to learn which sentence-initial capitalized words
    are proper names.

    Attributes:
        sources: The source passages.
        vectorizer: The fitted TF-IDF vectorizer.
        known_names: Capitalized words used as names in the reference collection.
    """

    def __init__(self, sources: list[Source]):
        """Fit the reference measures on the source passages.

        Args:
            sources: The 80 source passages.
        """
        self.sources = sources
        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize_text, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", sublinear_tf=True
        )
        self.vectorizer.fit([s.text for s in sources])
        self.known_names = self._reference_names()

    def _reference_names(self) -> frozenset[str]:
        """Collect capitalized words that appear after the start of a sentence in the sources.

        Returns:
            Those words plus the supplementary list.
        """
        names = set(SUPPLEMENTARY_PROPER_NOUNS)
        for source in self.sources:
            starts = _sentence_starts(source.text)
            for match in _WORD.finditer(source.text):
                token = _strip_possessive(match.group(0))
                if (
                    match.start() not in starts
                    and token[0].isupper()
                    and len(token) > 1
                    and token.lower() not in TITLES
                ):
                    names.add(token)
        return frozenset(names)

    def tfidf_cosine(self, source: str, rewrite: str) -> float:
        """TF-IDF similarity of two texts.

        Each text becomes a profile of its words and two-word sequences,
        where words that are rare in the reference collection weigh more. The
        cosine compares the two profiles.

        Args:
            source: The source passage.
            rewrite: The rewrite.

        Returns:
            A value from 0 to 1.
        """
        matrix = self.vectorizer.transform([source, rewrite])
        dot = matrix[0].multiply(matrix[1]).sum()
        norm = np.sqrt(matrix[0].multiply(matrix[0]).sum() * matrix[1].multiply(matrix[1]).sum())
        return round(float(dot / norm), 4) if norm else 0.0

    def extract_names(self, text: str) -> list[str]:
        """Find proper names in a text.

        A name is a capitalized word that is not at the start of a sentence,
        or a sentence-initial word known as a name from the reference
        collection. Limits: lower-case names are missed, capitalized words
        such as "Commission" or "Monday" count as names, and "the EU" and
        "the European Union" are not matched.

        Args:
            text: The text.

        Returns:
            The names, without duplicates, in order.
        """
        starts = _sentence_starts(text or "")
        names = []
        for match in _WORD.finditer(text or ""):
            token = _strip_possessive(match.group(0))
            if len(token) < 2 or not token[0].isupper() or token.lower() in TITLES:
                continue
            if match.start() in starts and token not in self.known_names:
                continue
            if token.lower() in ENGLISH_STOP_WORDS and token not in self.known_names:
                continue
            names.append(token)
        return list(dict.fromkeys(names))

    def compare_names(self, source: str, rewrite: str) -> dict:
        """Compare the names of a source and its rewrite.

        A swap of roles (who did what to whom) keeps every name and is not
        detected.

        Args:
            source: The source passage.
            rewrite: The rewrite.

        Returns:
            ``names_in_source``, ``names_missing``, ``names_added``,
            ``names_all_preserved``, and ``names_preserved_share`` (``NA`` when
            the source has no names).
        """
        src = self.extract_names(source)
        rewrite_words = {_strip_possessive(t).lower() for t in _WORD.findall(rewrite or "")}
        missing = [n for n in src if n.lower() not in rewrite_words]
        source_words = {_strip_possessive(t).lower() for t in _WORD.findall(source or "")}
        added = [n for n in self.extract_names(rewrite) if n.lower() not in source_words]
        return {
            "names_in_source": len(src),
            "names_missing": "; ".join(missing),
            "names_added": "; ".join(added),
            "names_all_preserved": (not missing) if src else "NA",
            "names_preserved_share": round(1 - len(missing) / len(src), 4) if src else "NA",
        }

    def diagnose(self, row: dict) -> dict:
        """Compute every diagnostic for one output row.

        Args:
            row: A row of ``outputs.csv`` (or a copy-control row).

        Returns:
            The row's identifying columns plus the diagnostics. Outputs that
            are not complete keep their identifying columns only.
        """
        result = {k: row.get(k) for k in DIAGNOSTIC_COLUMNS if k in row}
        result["is_control"] = row.get("model_key") == "control"
        source, rewrite = row["original_text"], row.get("extracted_rewrite")
        if row.get("collection_status") != "complete" or rewrite is None:
            return result
        result.update(
            tfidf_cosine=self.tfidf_cosine(source, rewrite),
            jaccard_words=jaccard_words(source, rewrite),
            char_similarity=char_similarity(source, rewrite),
            exact_copy=is_exact_copy(source, rewrite),
            rewrite_word_count=len(rewrite.split()),
            source_word_count=len(source.split()),
        )
        result.update(self.compare_names(source, rewrite))
        result.update(compare_numbers(source, rewrite))
        return result

    def copy_control_rows(self, phase: str, sentence_ids: set[str] | None = None) -> list[dict]:
        """Build copy-control outputs: the unchanged source for each passage and style.

        Args:
            phase: ``pilot``, ``dev``, or ``test`` (the pilot uses development passages).
            sentence_ids: Only these passages; ``None`` means every passage of the split.

        Returns:
            One output row per passage and style, with model ``control`` and strategy ``COPY``.
        """
        split = "dev" if phase in ("pilot", "dev") else "test"
        rows = []
        for source in self.sources:
            if source.split != split or (sentence_ids is not None and source.source_id not in sentence_ids):
                continue
            for style in STYLES:
                task_id = f"control-{phase}-{source.source_id}-{style}-COPY"
                rows.append(
                    {
                        "output_id": task_id,
                        "task_id": task_id,
                        "model_key": "control",
                        "phase": phase,
                        "sentence_id": source.source_id,
                        "split": source.split,
                        "source_family": source.source_family,
                        "target_style": style,
                        "strategy": "COPY",
                        "collection_status": "complete",
                        "fallback_used": False,
                        "plan_status": "NA",
                        "plan_word_count": "NA",
                        "original_text": source.text,
                        "extracted_rewrite": source.text,
                    }
                )
        return rows

    def run(self, outputs_csvs: list[Path], out_path: Path, include_controls: bool = True) -> list[dict]:
        """Diagnose the outputs of one or more runs and write one table.

        Copy controls are added for exactly the passages that were collected.

        Args:
            outputs_csvs: ``outputs.csv`` files (any models).
            out_path: The CSV file to write.
            include_controls: Add the copy-control rows.

        Returns:
            The diagnosed rows.
        """
        rows: list[dict] = []
        collected: dict[str, set[str]] = {}
        for path in outputs_csvs:
            with open(path, encoding="utf-8", newline="") as fp:
                for row in csv.DictReader(fp):
                    rows.append(row)
                    collected.setdefault(row["phase"], set()).add(row["sentence_id"])
        if include_controls:
            for phase in sorted(collected):
                rows.extend(self.copy_control_rows(phase, collected[phase]))
        diagnosed = [self.diagnose(row) for row in rows]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=DIAGNOSTIC_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(diagnosed)
        logger.info("diagnosed %d outputs from %d runs into %s", len(diagnosed), len(outputs_csvs), out_path)
        return diagnosed


def summarize_diagnostics(diagnostics_csv: Path) -> pd.DataFrame:
    """Summarize the diagnostics by model, strategy, and target style.

    Args:
        diagnostics_csv: The table written by ``Diagnostician.run``.

    Returns:
        One row per model, strategy, and style: the number of complete
        outputs, mean similarities, the rates of exact copies, of all names
        kept, of all numbers kept (among outputs whose source has them), and
        of fallbacks, the mean plan length, and counts by collection status.
    """
    df = pd.read_csv(diagnostics_csv)
    keys = ["model_key", "strategy", "target_style"]
    df["fallback_used"] = df["fallback_used"].astype(str).str.lower().eq("true")
    done = df[df["collection_status"] == "complete"].copy()
    for column in ("exact_copy", "names_all_preserved", "numbers_all_preserved"):
        done[column] = done[column].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    done["plan_word_count"] = pd.to_numeric(done["plan_word_count"], errors="coerce")
    summary = (
        done.groupby(keys)
        .agg(
            n=("output_id", "count"),
            tfidf_cosine_mean=("tfidf_cosine", "mean"),
            char_similarity_mean=("char_similarity", "mean"),
            exact_copy_rate=("exact_copy", "mean"),
            names_all_preserved_rate=("names_all_preserved", "mean"),
            numbers_all_preserved_rate=("numbers_all_preserved", "mean"),
            fallback_rate=("fallback_used", "mean"),
            plan_word_count_mean=("plan_word_count", "mean"),
        )
        .round(3)
        .reset_index()
    )
    status = df.groupby(keys)["collection_status"].value_counts().unstack(fill_value=0)
    return summary.merge(status.reset_index(), on=keys, how="left")


def copy_rates_by_source_type(diagnostics_csv: Path, sources: list[Source]) -> pd.DataFrame:
    """Rate of unchanged copies by model, strategy, and kind of passage.

    Copying is expected to differ between CoEdIT passages and the challenge
    pairs, which are short and already neutral.

    Args:
        diagnostics_csv: The table written by ``Diagnostician.run``.
        sources: The source passages (to look up each passage's type).

    Returns:
        One row per model, strategy, and source type, with the number of
        complete outputs and the exact-copy rate.
    """
    df = pd.read_csv(diagnostics_csv)
    df = df[(df["collection_status"] == "complete") & (df["model_key"] != "control")].copy()
    source_type = {s.source_id: s.source_type for s in sources}
    df["source_type"] = df["sentence_id"].map(source_type)
    df["exact_copy"] = df["exact_copy"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    table = (
        df.groupby(["model_key", "strategy", "source_type"])
        .agg(n=("output_id", "count"), exact_copy_rate=("exact_copy", "mean"))
        .round(3)
        .reset_index()
    )
    return table
