"""Candidate extraction, evaluation and shared utilities for the Avito price task."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
MASK_RE = re.compile(r"<[^<>]{1,60}>|\\u[0-9A-Fa-f]{4}")
RUSSIAN_SCALE = (
    r"тыс(?:яч(?:а|и|у|е|ей|ами)?|ч\w*|\.)?|тыщ\w*|тиш\w*|тис\w*|тыч\w*|тсч\w*|тч(?![а-яё])|"
    r"тисяч\w*|ҳазор\w*|тыр\w*|ты(?![а-яё])|т\.?\s*р\.?|т(?![а-яё])|ть(?![а-яё])|"
    r"млн\.?|миллион\w*|мильон\w*|милион\w*|мил(?![а-яё])|мл(?![а-яё])|м(?![а-яё])|л(?![а-яё])|мр(?![а-яё])|лям\w*|лямон\w*|лимон\w*|"
    r"сотк\w*|сотен|сотн\w*|десят\w*|кк(?![а-яё])|к(?![а-яё])|k(?![a-z])|-?ку(?![а-яё])"
)
CURRENCY_RE = r"руб(?:лей|ля|ль|лям|лей)?\.?|(?<![а-яё])рэ\w*|(?<![а-яё])р\.?(?![а-яё])|₽|доллар\w*|бакс\w*|\$|евро|€|usd|eur|дирхам\w*|лур\w*"
BASE_NUMBER_RE = re.compile(
    rf"(?<!\d)\d+(?:[.,:]\s?\d{{3}}(?!\d)|[.,']\d+|[ \u00a0'’\u2019]\d{{3}}(?!\d))*",
    re.IGNORECASE | re.UNICODE,
)
INTEGER_COMPONENT_RE = re.compile(r"(?<!\d)\d+(?!\d)", re.UNICODE)
COMPOUND_NUMBER_RE = re.compile(r"(?<!\d)\d+(?:[.,]\s?\d{1,2})?(?!\d)", re.UNICODE)
PLAN_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*", re.UNICODE)
SCALE_RE = re.compile(rf"(?i)(?:{RUSSIAN_SCALE})")
CURRENCY_TOKEN_RE = re.compile(rf"(?i)(?:{CURRENCY_RE})")
NUMBER_WORDS = (
    "ноль нуль один одна одно одну одного одной двум двум\u0020две два трех трёх три"
    " четыре четырёх четырeх пять шесть семь восемь девять десять одиннадцать"
    " двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать"
    " восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят"
    " семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот"
    " шестьсот семьсот восемьсот девятьсот полтора полторы полтораста"
    " половина половину полцены пол цены цены пара пару несколько десяток десятка десятку"
    " пятёрка пятерка пятёрку пятерку полтинник полтинника единичка единичку"
    " пятак пятёрочка пятерочка сотка сотку сотни сотен тысяча тысячу тысячи"
    " тысяч тысячу тысячка тысячку тыща тыщу тыщи тыс тысч тис тыч тсч тч ты тисяч ҳазор миллион милион мильон миллиона миллионов"
    " млн мил мл м л лям ляма лямов лямчик лямон лимон лимона рубль рубля рублей"
    " двухсот трехсот трёхсот трешот двестиписят писят полмиллион полмиллиона"
    " ть т ку о рэ дирхам дирхама дирхамов лур кк тыр тыров макс максимум бюджет налич наличными"
    " месяц месяца месяце мес квадрат квадрата кв штука штук счетчики"
    " доллар долларов доллара бакс баксов евро тыр тыров"
).split()
NUMBER_WORD_PATTERN = "|".join(sorted({re.escape(x) for x in NUMBER_WORDS}, key=len, reverse=True))
WORD_CANDIDATE_RE = re.compile(
    rf"(?<![A-Za-zА-Яа-яЁё])(?:{NUMBER_WORD_PATTERN})"
    rf"(?:[ \u00a0-]+(?:{NUMBER_WORD_PATTERN})){{0,5}}"
    rf"(?![A-Za-zА-Яа-яЁё])",
    re.IGNORECASE | re.UNICODE,
)
WORD_TOKEN_RE = re.compile(
    rf"(?<![A-Za-zА-Яа-яЁё])(?:{NUMBER_WORD_PATTERN})(?![A-Za-zА-Яа-яЁё])",
    re.IGNORECASE | re.UNICODE,
)

OFFER_RE = re.compile(
    r"(?iu)\b(?:за|до|бюджет\w*|максимум\w*|макс|max|потолок\w*|"
    r"дам|даю|предлагаю|предложу|могу|готов\w*|у меня|есть|"
    r"заберу|куплю|устроит|подойд\w*|соглас\w*|внесу|можно|прошу|рассчитыва\w*|"
    r"собираем|предлаг\w*|цен\w*|оплат\w*|предел\w*|придел\w*|наличк\w*|торг\w*|договор\w*|возьм\w*|вазм\w*)\b"
)
OFFER_AFTER_RE = re.compile(
    r"(?iu)\b(?:отдадите|отда[её]те|заберу|куплю|готов\w*|устроит|"
    r"подойд\w*|предлагаю|дам|даю|беру|возьму|можно|соглас\w*)\b"
)
DISCOUNT_RE = re.compile(r"(?iu)(скидк|скинуть|скинет|скидыва|сброс|уступ|торг|подешев|дешевле|снизить цену)")
DELIVERY_RE = re.compile(r"(?iu)(доставк|курьер|такси|пересылк|почт[аыу]|отправк|доплат|обмен|в обмен)")
DATE_UNIT_RE = re.compile(r"(?iu)(?:\b(?:год|года|месяц|мес\.?|день|дня|час|часа|минут|лет|дней)\b|\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b)")
MEASURE_RE = re.compile(r"(?iu)(?:\b(?:м2|м²|кв\.?\s*м|метр\w*|см|мм|км|кг|грамм\w*|литр\w*|мл|га|сотк\w*)\b)")
DISCOUNT_AMOUNT_RE = re.compile(r"(?iu)(скидк\w*|сброс\w*|скинуть|скинет|уступ\w*)")


@dataclass(frozen=True)
class Message:
    side: bool
    text: str


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list[Message]
    target: str | None = None


@dataclass
class Candidate:
    message_index: int
    start: int
    end: int
    text: str
    value: str | None
    currency: str | None
    scale: str | None
    kind: str
    is_upper_bound: bool = False
    ambiguous: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def decimal_value(self) -> Decimal | None:
        if self.value is None:
            return None
        try:
            return Decimal(self.value)
        except InvalidOperation:
            return None


def load_csv(path: str | Path, labeled: bool | None = None) -> list[Chat]:
    """Read UTF-8 CSV without numeric ID or NA coercion; preserve message text verbatim."""
    chats: list[Chat] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"chat_id", "vertical", "payload"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns {required}")
        if labeled is True and "target" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: expected target column")
        if labeled is False and "target" in (reader.fieldnames or []):
            raise ValueError(f"{path}: test file unexpectedly contains target")
        for row in reader:
            if row["chat_id"] is None or row["vertical"] is None or row["payload"] is None:
                raise ValueError(f"{path}: row with missing required value")
            raw_messages = json.loads(row["payload"])
            messages = [Message(bool(message["side"]), message["text"]) for message in raw_messages]
            target = row.get("target")
            chats.append(Chat(row["chat_id"], row["vertical"], messages, target))
    return chats


def chat_signature(chat: Chat) -> str:
    """Exact sequence signature; no whitespace or case normalization."""
    return json.dumps(
        [[message.side, message.text] for message in chat.messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def clean_train(chats: Sequence[Chat]) -> tuple[list[Chat], dict[str, Any]]:
    """Keep one row for consistent repeated IDs and remove both rows for label conflicts."""
    by_id: dict[str, list[Chat]] = defaultdict(list)
    for chat in chats:
        by_id[chat.chat_id].append(chat)
    kept: list[Chat] = []
    removed_duplicates: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for chat_id, group in by_id.items():
        labels = {chat.target for chat in group}
        signatures = {chat_signature(chat) for chat in group}
        if len(labels) > 1:
            conflicts.append(
                {
                    "chat_id": chat_id,
                    "targets": [chat.target for chat in group],
                    "same_dialogue": len(signatures) == 1,
                    "reason": "duplicate ID has conflicting price/NONE labels; excluded all rows",
                }
            )
            continue
        kept.append(group[0])
        for duplicate in group[1:]:
            removed_duplicates.append(
                {
                    "chat_id": chat_id,
                    "target": duplicate.target,
                    "same_dialogue": chat_signature(group[0]) == chat_signature(duplicate),
                    "reason": "repeated ID with identical label; retained first row",
                }
            )
    report = {
        "input_rows": len(chats),
        "unique_ids": len(by_id),
        "kept_rows": len(kept),
        "removed_duplicate_rows": removed_duplicates,
        "conflicting_id_groups": conflicts,
    }
    return kept, report


def mask_numbers(text: str) -> str:
    """Blank placeholders without shifting source character coordinates."""
    chars = list(text)
    for match in MASK_RE.finditer(text):
        for position in range(match.start(), match.end()):
            chars[position] = "\n" if text[position] == "\n" else " "
    return "".join(chars)


def _currency_of(text: str) -> str | None:
    folded = text.casefold()
    if any(token in folded for token in ("€", "евро", "eur")):
        return "EUR"
    if "дирхам" in folded:
        return "AED"
    if any(token in folded for token in ("$", "доллар", "бакс", "usd")):
        return "USD"
    if any(token in folded for token in ("₽", "руб", "р.", "рэ", "т.р.")) or re.search(r"(?iu)(?:\d|\s)р\.?$", text):
        return "RUB"
    return None


def _scale_of(text: str) -> tuple[Decimal, str | None, bool]:
    folded = text.casefold().replace("ё", "е")
    found = SCALE_RE.search(folded)
    if not found:
        return Decimal(1), None, False
    token = found.group(0)
    if token in {"к", "k"} or token.endswith("ку") or token.startswith(("тыс", "тыщ", "тиш", "тис", "тыч", "тсч", "тч", "тыр", "ҳазор", "т")):
        return Decimal(1000), token, False
    if token == "кк":
        return Decimal(1000000), token, False
    if token.startswith(("млн", "миллион", "мильон", "милион", "мил", "мр", "лям", "лямон", "лимон")):
        return Decimal(1000000), token, False
    if token in {"м", "мл"}:
        return Decimal(1000000), token, True
    if token == "л":
        return Decimal(100000), token, True
    if token.startswith("десят"):
        return Decimal(10), token, True
    if token.startswith(("сотк", "сотен", "сотн")):
        # «сотка» has materially different meanings across verticals; retain it as an
        # ambiguous textual candidate and do not compare it as a numeric amount.
        return Decimal(100000), token, True
    return Decimal(1), token, False


def _numeric_value(number_text: str, suffix_text: str = "", currency_text: str = "") -> tuple[str | None, str | None, str | None, bool]:
    raw = number_text.replace("\u00a0", " ")
    has_group_spaces = bool(re.search(r"\d[\s'’\u2019]+\d{3}(?:\D|$)", raw))
    compact = re.sub(r"[\s'’\u2019]+", "", raw)
    ambiguous = False
    if ":" in compact:
        parts = compact.split(":")
        if len(parts) == 2 and len(parts[1]) == 3 and all(part.isdigit() for part in parts):
            compact = "".join(parts)
            ambiguous = True
    marks = [position for position, char in enumerate(compact) if char in ",."]
    if marks:
        parts = re.split(r"[,.]", compact)
        right = parts[-1]
        if len(marks) > 1 and len(right) <= 2 and right.isdigit():
            compact = "".join(parts[:-1]) + "." + right
        elif all(len(part) == 3 and part.isdigit() for part in parts[1:]):
            compact = "".join(parts)
            ambiguous = True
        elif len(parts) == 2 and len(right) == 3 and right.isdigit() and not has_group_spaces:
            compact = "".join(parts)
            ambiguous = True
        elif len(parts) == 2 and right.isdigit():
            compact = parts[0] + "." + right
        else:
            # Keep a nominal integer for diagnostics, but do not use it to rank amounts.
            compact = "".join(parts)
            ambiguous = True
    try:
        value = Decimal(compact)
    except InvalidOperation:
        return None, _currency_of(currency_text), None, True
    multiplier, scale, scale_ambiguous = _scale_of(suffix_text)
    value *= multiplier
    ambiguous = ambiguous or scale_ambiguous
    if not scale and re.search(r"[.,]", number_text):
        ambiguous = True
    if ambiguous:
        # Preserve a nominal value for display/features but exclude from rank comparisons.
        return str(value), _currency_of(currency_text), scale, True
    return str(value), _currency_of(currency_text), scale, False


_NUM_ATOM = r"\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*"
_SCALE_AT_END = re.compile(rf"(?i)\s*(?:{RUSSIAN_SCALE})")
_CURRENCY_AT_END = re.compile(rf"(?i)\s*(?:{CURRENCY_RE})")


def _candidate_value(text: str, numeric_core: str | None = None, kind: str = "numeric") -> tuple[str | None, str | None, str | None, bool]:
    if numeric_core is not None:
        suffix_match = SCALE_RE.search(text[len(numeric_core):])
        suffix = suffix_match.group(0) if suffix_match else ""
        value, currency, scale, ambiguous = _numeric_value(numeric_core, suffix, text)
        if value is not None and not suffix and kind == "word":
            return value, currency, scale, ambiguous
        return value, currency, scale, ambiguous
    words = re.findall(r"(?iu)[а-яё]+", text)
    value = parse_russian_amount_words(words)
    return (str(value) if value is not None else None, _currency_of(text), None, value is None)


WORD_VALUES = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одно": 1, "одну": 1,
    "одного": 1, "одной": 1, "однажды": 1, "две": 2, "два": 2, "двум": 2,
    "трех": 3, "трех": 3, "трёх": 3, "три": 3, "четыре": 4, "четырёх": 4,
    "четырeх": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
    "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30,
    "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
    "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
    "семьсот": 700, "восемьсот": 800, "девятьсот": 900, "полтора": 1.5,
    "полторы": 1.5, "полтораста": 150, "трехсот": 300, "трёхсот": 300,
    "трешот": 300, "двухсот": 200, "двестиписят": 250, "писят": 50,
    "двеcтиписят": 250,
}


def parse_russian_amount_words(words: Sequence[str]) -> Decimal | None:
    """Small deterministic parser for common colloquial Russian amounts."""
    normalized = [word.casefold().replace("ё", "е") for word in words]
    if not normalized:
        return None
    total = Decimal(0)
    group = Decimal(0)
    recognized = False
    for word in normalized:
        if word in WORD_VALUES:
            group += Decimal(str(WORD_VALUES[word]))
            recognized = True
        elif word.startswith(("тысяч", "тыщ", "тыс", "тыш", "тиш", "тис", "тыч", "тсч", "тч", "тыр", "ҳазор", "ть")) or word == "т":
            total += (group if group else Decimal(1)) * Decimal(1000)
            group = Decimal(0)
            recognized = True
        elif word.startswith(("миллион", "милион", "мильон", "лям", "лимон")) or word in {"млн", "мил", "мл", "м", "мр", "полмиллион", "полмиллиона"}:
            if word in {"полмиллион", "полмиллиона"}:
                total += Decimal(500000)
                group = Decimal(0)
                recognized = True
                continue
            total += (group if group else Decimal(1)) * Decimal(1000000)
            group = Decimal(0)
            recognized = True
        elif word == "кк":
            total += (group if group else Decimal(1)) * Decimal(1000000)
            group = Decimal(0)
            recognized = True
        elif word.startswith("десят"):
            total += (group if group else Decimal(1)) * Decimal(10)
            group = Decimal(0)
            recognized = True
        elif word.startswith(("сотк", "сотен", "сотн")):
            if word.startswith("сотен") or word.startswith("сотн"):
                total += (group if group else Decimal(1)) * Decimal(100)
            else:
                # A bare «сотка» is usually a real-estate shorthand; leave its scale uncertain.
                total += (group if group else Decimal(1)) * Decimal(100000)
            group = Decimal(0)
            recognized = True
        elif word.startswith(("полтинник", "полтинника")):
            group += Decimal(50)
            recognized = True
        elif word in {"пятак", "пятака"}:
            group += Decimal(5)
            recognized = True
        elif word in {"пару", "пара"}:
            group += Decimal(2)
            recognized = True
        elif word in {"половина", "половину", "полцены", "пол"}:
            return None
    if not recognized:
        return None
    return total + group


def _range_upper(text: str, start: int) -> bool:
    before = text[max(0, start - 24):start]
    return bool(re.search(r"(?iu)(?:\d|[а-яё]+)\s*(?:-|–|—|\.\.)\s*$", before) or re.search(r"(?iu)\bдо\s+$", before))


def _extension_marker(token: str) -> bool:
    folded = token.casefold().strip(".,!?;:()[]{}\"'")
    return bool(
        SCALE_RE.search(folded)
        or CURRENCY_TOKEN_RE.search(folded)
        or re.search(r"(?iu)(?:максимум|макс|бюджет|нал|месяц|мес|сутки|день|час|квадрат|кв\b|куб|штук|штука|десят|счетчик|челов|ндс|коммуналк|креди|ку$|^[оo]$)", folded)
    )


def _add_free_span_extensions(
    by_span: dict[tuple[int, int, int], Candidate], message_index: int, original: str,
) -> None:
    anchors = [candidate for (index, _, _), candidate in by_span.items() if index == message_index]
    for anchor in anchors:
        context = original[max(0, anchor.start - 75):min(len(original), anchor.end + 95)]
        if not (OFFER_RE.search(context) or _extension_marker(anchor.text) or _extension_marker(context)):
            continue
        if not (anchor.value is not None or anchor.kind in {"numeric", "scaled", "currency", "range_upper"}):
            continue

        # Common scale abbreviations sometimes precede the number («мил 5», «тыс 50»).
        prefix_text = original[max(0, anchor.start - 24):anchor.start]
        prefix_tokens = list(re.finditer(r"\S+", prefix_text))
        if prefix_tokens:
            previous = prefix_tokens[-1]
            prefix = previous.group(0)
            prefix_start = max(0, anchor.start - 24) + previous.start()
            prefix_end = max(0, anchor.start - 24) + previous.end()
            if anchor.start - prefix_end <= 2 and _extension_marker(prefix) and len(original[prefix_start:anchor.end]) <= 40:
                candidate_text = original[prefix_start:anchor.end]
                by_span.setdefault(
                    (message_index, prefix_start, anchor.end),
                    Candidate(message_index, prefix_start, anchor.end, candidate_text, anchor.value,
                              anchor.currency, anchor.scale, "free_span", anchor.is_upper_bound, True),
                )

        tail = original[anchor.end:min(len(original), anchor.end + 55)]
        tokens = list(re.finditer(r"\S+", tail))[:6]
        if not tokens:
            continue
        for token_index, token in enumerate(tokens):
            token_text = token.group(0)
            token_is_numberish = bool(re.search(r"\d", token_text))
            has_scale_context = bool(anchor.scale) or anchor.kind == "word"
            range_like = bool(re.search(r"^[-–—+]\s*\d", token_text))
            split_amount = token_is_numberish and has_scale_context
            compound_plus = token_text in {"+", "-"} and token_index + 1 < len(tokens) and bool(re.search(r"\d", tokens[token_index + 1].group(0)))
            next_text = tokens[token_index + 1].group(0) if token_index + 1 < len(tokens) else ""
            previous_text = tokens[token_index - 1].group(0) if token_index > 0 else ""
            unit_phrase = token_text.casefold() in {"за", "в", "на", "с"} and bool(
                re.search(r"(?iu)(квадрат|мес|месяц|руб|тыс|кв|куб|сутки|день|час|челов|ндс)", next_text)
            )
            money_suffix = bool(re.fullmatch(r"(?iu)(?:\+/-|\+-|±|\+(?:коммуналка|коммун\.?)|/(?:час|ч|мес|месяц|сутки))\.?", token_text))
            continuation_unit = token_index > 0 and bool(
                _extension_marker(previous_text) and re.fullmatch(r"(?iu)[а-яё]{2,16}[,.]?", token_text)
            )
            relevant = _extension_marker(token_text) or split_amount or range_like or compound_plus or unit_phrase or money_suffix or continuation_unit
            if not relevant:
                continue
            relevant_end_index = token_index
            if unit_phrase:
                relevant_end_index = token_index + 1
            if compound_plus:
                relevant_end_index = token_index + 1
            if money_suffix:
                relevant_end_index = token_index
            end = anchor.end + tokens[relevant_end_index].end()
            while end > anchor.end and original[end - 1] in "?!,;:":
                end -= 1
            if end <= anchor.end or end - anchor.start > 70:
                continue
            text = original[anchor.start:end]
            candidate = Candidate(
                message_index, anchor.start, end, text, anchor.value, anchor.currency, anchor.scale,
                "free_span", anchor.is_upper_bound or _range_upper(original, anchor.start), True,
            )
            key = (message_index, anchor.start, end)
            if key not in by_span:
                by_span[key] = candidate
            # Add nested completions after a useful suffix (for example «рублей за квадрат»).
            if relevant_end_index != token_index:
                end = anchor.end + tokens[token_index].end()
                if end > anchor.end:
                    partial = Candidate(
                        message_index, anchor.start, end, original[anchor.start:end], anchor.value,
                        anchor.currency, anchor.scale, "free_span", anchor.is_upper_bound, True,
                    )
                    by_span.setdefault((message_index, anchor.start, end), partial)


def _add_compound_numeric_candidates(
    by_span: dict[tuple[int, int, int], Candidate], message_index: int, original: str,
) -> None:
    """Keep atomic numbers and compact colloquial ranges as verbatim candidate spans."""
    masked = mask_numbers(original)
    matches = list(INTEGER_COMPONENT_RE.finditer(masked))
    for match in matches:
        start, end = match.span()
        text = original[start:end]
        value, currency, scale, ambiguous = _numeric_value(text)
        by_span.setdefault(
            (message_index, start, end),
            Candidate(message_index, start, end, text, value, currency, scale, "numeric", False, ambiguous),
        )

    compound_matches = list(COMPOUND_NUMBER_RE.finditer(masked))
    for left, right in zip(compound_matches, compound_matches[1:]):
        gap = masked[left.end():right.start()]
        if len(gap) > 18 or not re.fullmatch(r"[\s\u00a0.,:/+–—-]*(?:[a-zа-яёҳ]{1,8}[\s\u00a0.,:/+–—-]*)?", gap, re.IGNORECASE):
            continue
        nearby = original[max(0, left.start() - 55):min(len(original), right.end() + 55)]
        only_punctuation = not re.search(r"[a-zа-яёҳ]", gap, re.IGNORECASE)
        if not (only_punctuation or OFFER_RE.search(nearby) or _extension_marker(gap) or _extension_marker(original[left.start():right.end()])):
            continue
        end = right.end()
        suffix = re.match(r"(?iu)(?:[а-яё]{1,10}|₽|[@])", masked[end:])
        if suffix:
            end += suffix.end()
        text = original[left.start():end]
        by_span.setdefault(
            (message_index, left.start(), end),
            Candidate(message_index, left.start(), end, text, None, _currency_of(text), None, "composite", False, True),
        )


CandidateSpans = dict[tuple[int, int, int], Candidate]


def _add_numeric_candidates(
    by_span: CandidateSpans, message_index: int, original: str, masked: str
) -> None:
    numeric_matches = list(BASE_NUMBER_RE.finditer(masked))
    for match in numeric_matches:
        start, end = match.span()
        core = original[start:end]
        upper = _range_upper(masked, start)
        value, currency, scale, ambiguous = _numeric_value(core)
        base = Candidate(message_index, start, end, core, value, currency, scale, "numeric", upper, ambiguous)
        by_span[(message_index, start, end)] = base

        # Emit forms with a price scale and/or currency as separate verbatim options.
        tail = masked[end:]
        scale_match = _SCALE_AT_END.match(tail)
        currency_start = end
        if scale_match:
            scale_end = end + scale_match.end()
            # The candidate includes its unit but never trailing whitespace.
            while scale_end > end and original[scale_end - 1].isspace():
                scale_end -= 1
            suffix_text = original[end:scale_end]
            value, currency, scale, ambiguous = _numeric_value(core, suffix_text)
            scaled_text = original[start:scale_end]
            by_span[(message_index, start, scale_end)] = Candidate(
                message_index, start, scale_end, scaled_text, value, currency, scale,
                "range_upper" if upper else "scaled", upper, ambiguous,
            )
            currency_start = end + scale_match.end()
        currency_match = _CURRENCY_AT_END.match(masked[currency_start:])
        if currency_match:
            currency_end = currency_start + currency_match.end()
            while currency_end > start and original[currency_end - 1].isspace():
                currency_end -= 1
            full_text = original[start:currency_end]
            value, currency, scale, ambiguous = _numeric_value(core, original[end:currency_start], full_text)
            by_span[(message_index, start, currency_end)] = Candidate(
                message_index, start, currency_end, full_text, value, currency, scale,
                "range_upper" if upper else "currency", upper, ambiguous,
            )

        # Prefix currency symbols are common in copied price fragments.
        prefix = masked[max(0, start - 2):start]
        prefix_match = re.search(r"(?:₽|\$|€)\s*$", prefix)
        if prefix_match:
            pstart = start - len(prefix) + prefix_match.start()
            full_text = original[pstart:end]
            value, currency, scale, ambiguous = _numeric_value(core, "", full_text)
            by_span[(message_index, pstart, end)] = Candidate(
                message_index, pstart, end, full_text, value, currency, scale, "currency", upper, ambiguous,
            )


def _add_attached_units(
    by_span: CandidateSpans, message_index: int, original: str, masked: str
) -> None:
    # Preserve attached colloquial suffixes such as «70тис», «500тысяч» and «400рт».
    for anchor in [item for item in by_span.values() if item.message_index == message_index and item.kind == "numeric"]:
        suffix_match = re.match(r"(?iu)(?:[а-яё]{1,14}|[@])\.?", masked[anchor.end:])
        if not suffix_match:
            continue
        suffix_end = anchor.end + suffix_match.end()
        suffix = original[anchor.end:suffix_end]
        context = original[max(0, anchor.start - 45):min(len(original), suffix_end + 60)]
        if not (_extension_marker(suffix) or OFFER_RE.search(context) or _extension_marker(context)):
            continue
        attached = original[anchor.start:suffix_end]
        value, currency, scale, ambiguous = _numeric_value(anchor.text, suffix, attached)
        by_span[(message_index, anchor.start, suffix_end)] = Candidate(
            message_index, anchor.start, suffix_end, attached, value or anchor.value,
            currency or anchor.currency, scale or anchor.scale, "attached", anchor.is_upper_bound, ambiguous,
        )


def _add_amount_words(
    by_span: CandidateSpans, message_index: int, original: str, masked: str
) -> None:
    # Generate all short contiguous word spans so a gold fragment ending before
    # «рублей» or another nearby word remains recoverable exactly.
    word_tokens = list(WORD_TOKEN_RE.finditer(masked))
    for token_start in range(len(word_tokens)):
        for token_end in range(token_start, min(len(word_tokens), token_start + 6)):
            if token_end > token_start:
                gap = masked[word_tokens[token_end - 1].end():word_tokens[token_end].start()]
                if not re.fullmatch(r"[\s\u00a0-]+", gap):
                    break
            start = word_tokens[token_start].start()
            end = word_tokens[token_end].end()
            exact = original[start:end]
            words = re.findall(r"(?iu)[а-яё]+", exact)
            has_amount_unit = any(
                word.casefold().replace("ё", "е").startswith(
                    ("тыс", "тыщ", "миллион", "милион", "мильон", "лям", "лимон", "сотк", "сотен", "сотн", "полтинник", "руб", "тысяч")
                )
                or word.casefold() in {"млн", "доллар", "долларов", "бакс", "баксов", "евро", "рублей", "цены"}
                for word in words
            )
            local = original.casefold()[max(0, start - 45):min(len(original), end + 70)]
            value = parse_russian_amount_words(words)
            standalone_amount_word = any(
                word.casefold().replace("ё", "е") in {"полтора", "полторы", "полтораста", "полтинник", "пятак"}
                for word in words
            )
            if not has_amount_unit and not OFFER_RE.search(local) and not standalone_amount_word:
                continue
            ambiguous = value is None or any(w.startswith("сотк") for w in words)
            upper = _range_upper(masked, start)
            by_span[(message_index, start, end)] = Candidate(
                message_index, start, end, exact, str(value) if value is not None else None,
                _currency_of(exact), None, "range_upper" if upper else "word", upper, ambiguous,
            )


def _add_period_variants(by_span: CandidateSpans, chat: Chat) -> None:
    # Keep both exact spellings of abbreviations such as «тыс.» and «тыс».
    for candidate in list(by_span.values()):
        text = chat.messages[candidate.message_index].text
        if candidate.text.endswith("."):
            end = candidate.end - 1
        elif text[candidate.end:candidate.end + 1] == ".":
            end = candidate.end + 1
        else:
            continue
        spelling = text[candidate.start:end]
        variant = replace(candidate, end=end, text=spelling)
        by_span.setdefault((candidate.message_index, candidate.start, end), variant)


def extract_candidates(chat: Chat) -> list[Candidate]:
    """Find plausible buyer prices and retain their original text and offsets."""
    by_span: CandidateSpans = {}
    for message_index, message in enumerate(chat.messages):
        if message.side:  # true is the seller
            continue
        text = message.text
        masked = mask_numbers(text)
        _add_numeric_candidates(by_span, message_index, text, masked)
        _add_attached_units(by_span, message_index, text, masked)
        _add_compound_numeric_candidates(by_span, message_index, text)
        _add_amount_words(by_span, message_index, text, masked)
        _add_free_span_extensions(by_span, message_index, text)

    _add_period_variants(by_span, chat)
    candidates = sorted(
        by_span.values(),
        key=lambda candidate: (candidate.message_index, candidate.start, candidate.end, candidate.text),
    )
    for candidate in candidates:
        message = chat.messages[candidate.message_index]
        if message.side or message.text[candidate.start:candidate.end] != candidate.text:
            raise AssertionError(f"candidate offsets do not recover source: {candidate}")
    return candidates


def baseline_number_candidates(chat: Chat) -> list[tuple[int, int, int, str]]:
    """The plan's unscaled, left-to-right regex candidate set used for reproductions."""
    found: list[tuple[int, int, int, str]] = []
    for message_index, message in enumerate(chat.messages):
        if message.side:
            continue
        masked = mask_numbers(message.text)
        for match in PLAN_NUMBER_RE.finditer(masked):
            start, end = match.span()
            found.append((message_index, start, end, message.text[start:end]))
    return found


def buyer_contains_target(chat: Chat, target: str) -> bool:
    escaped = re.compile(re.escape(target))
    for message in chat.messages:
        if message.side:
            continue
        for match in escaped.finditer(message.text):
            if target[:1].isdigit() and match.start() and message.text[match.start() - 1].isdigit():
                continue
            if target[-1:].isdigit() and match.end() < len(message.text) and message.text[match.end()].isdigit():
                continue
            if target[:1].isalpha() and match.start() and message.text[match.start() - 1].isalpha():
                continue
            if target[-1:].isalpha() and match.end() < len(message.text) and message.text[match.end()].isalpha():
                continue
            return True
    return False


def candidate_available(chat: Chat, candidates: Sequence[Candidate], target: str) -> bool:
    return any(candidate.text == target for candidate in candidates)


def comparable_value(candidate: Candidate) -> Decimal | None:
    if candidate.ambiguous:
        return None
    return candidate.decimal_value


def compatible_currency(left: Candidate, right: Candidate) -> bool:
    return left.currency in (None, "RUB") and right.currency in (None, "RUB") or left.currency == right.currency


def _candidate_context(chat: Chat, candidate: Candidate, char_radius: int = 70) -> str:
    message = chat.messages[candidate.message_index]
    return message.text[max(0, candidate.start - char_radius):min(len(message.text), candidate.end + char_radius)]


def direct_offer_evidence(chat: Chat, candidate: Candidate) -> bool:
    message = chat.messages[candidate.message_index]
    local = message.text[max(0, candidate.start - 55):min(len(message.text), candidate.end + 85)]
    before = message.text[max(0, candidate.start - 45):candidate.start]
    after = message.text[candidate.end:min(len(message.text), candidate.end + 70)]
    if DISCOUNT_RE.search(local) and not re.search(r"(?iu)\b(?:за|дам|даю|бюджет|максимум|предлагаю|предложу)\b", before):
        return False
    if DELIVERY_RE.search(local) and not re.search(r"(?iu)\b(?:за|дам|бюджет|максимум)\b", before):
        return False
    return bool(OFFER_RE.search(before) or OFFER_AFTER_RE.search(after))


def heuristic_max_price(chat: Chat, candidates: Sequence[Candidate] | None = None) -> str:
    """Context-filtered max-comparable baseline; preserves the chosen original fragment."""
    candidates = list(candidates if candidates is not None else extract_candidates(chat))
    offers = [candidate for candidate in candidates if direct_offer_evidence(chat, candidate)]
    if not offers:
        return NONE
    comparable: list[tuple[Decimal, Candidate]] = []
    for candidate in offers:
        value = comparable_value(candidate)
        if value is not None:
            comparable.append((value, candidate))
    if comparable:
        # A worded range and its upper-bound marker outrank a smaller amount; stable ties
        # prefer the last occurrence, which best reflects the final buyer position.
        compatible = [item for item in comparable if compatible_currency(item[1], comparable[-1][1])]
        if not compatible:
            compatible = comparable
        value_max = max(value for value, _ in compatible)
        winners = [candidate for value, candidate in compatible if value == value_max]
        return max(winners, key=lambda candidate: (candidate.is_upper_bound, candidate.message_index, candidate.start)).text
    return offers[-1].text


def _seller_candidates(chat: Chat) -> list[Candidate]:
    output: list[Candidate] = []
    for seller_message in (item for item in chat.messages if item.side):
        seller_chat = Chat(chat.chat_id, chat.vertical, [Message(False, seller_message.text)], chat.target)
        output.extend(extract_candidates(seller_chat))
    return output


def candidate_features(
    chat: Chat, candidates: Sequence[Candidate], candidate: Candidate | None,
    seller_candidates: Sequence[Candidate] | None = None,
) -> dict[str, Any]:
    total_messages = max(len(chat.messages), 1)
    if candidate is None:
        return {
            "vertical": chat.vertical,
            "kind": "NONE",
            "message_count_bucket": min(len(chat.messages), 12),
            "candidate_count_bucket": min(len(candidates), 20),
            "chat_has_offer_cue": int(any(OFFER_RE.search(m.text) for m in chat.messages if not m.side)),
            "chat_has_rejection": int(any(re.search(r"(?iu)(дорого|не подходит|не готов|не могу|нет)", m.text) for m in chat.messages if not m.side)),
        }
    message = chat.messages[candidate.message_index]
    text = message.text
    local = _candidate_context(chat, candidate, 100)
    values = [
        (comparable_value(other), other)
        for other in candidates
        if other is not candidate and compatible_currency(candidate, other)
    ]
    numeric = [(value, other) for value, other in values if value is not None]
    value = comparable_value(candidate)
    if numeric and value is not None:
        rank = sum(1 for other_value, _ in numeric if other_value <= value)
        reference_values = [value, *(other_value for other_value, _ in numeric)]
        max_value = max(reference_values)
        min_value = min(reference_values)
    elif value is not None:
        rank, max_value, min_value = 0, value, value
    else:
        rank, max_value, min_value = 0, Decimal(0), Decimal(0)
    seller_candidates = list(seller_candidates) if seller_candidates is not None else _seller_candidates(chat)
    seller_same_value = False
    if value is not None:
        seller_same_value = any(
            comparable_value(seller_candidate) == value
            and compatible_currency(candidate, seller_candidate)
            for seller_candidate in seller_candidates
        )
    repeat_count = sum(1 for other in candidates if other.text == candidate.text)
    scale_bucket = "none" if not candidate.scale else ("thousand" if candidate.scale.casefold().startswith(("тыс", "тыщ", "т", "к")) else "million" if candidate.scale.casefold().startswith(("млн", "м", "л", "лимон")) else "other")
    before = text[max(0, candidate.start - 55):candidate.start]
    after = text[candidate.end:min(len(text), candidate.end + 70)]
    return {
        "vertical": chat.vertical,
        "kind": candidate.kind,
        "scale": scale_bucket,
        "currency": candidate.currency or "unspecified",
        "upper_bound": int(candidate.is_upper_bound),
        "ambiguous": int(candidate.ambiguous),
        "has_numeric_digits": int(bool(re.search(r"\d", candidate.text))),
        "has_decimal_mark": int(bool(re.search(r"[.,]\d", candidate.text))),
        "has_grouping_space": int(bool(re.search(r"\d[ \u00a0]\d{3}", candidate.text))),
        "candidate_len": len(candidate.text),
        "message_position": candidate.message_index / total_messages,
        "message_position_bucket": min(9, int(candidate.message_index / total_messages * 10)),
        "relative_start": candidate.start / max(len(text), 1),
        "candidate_count_bucket": min(len(candidates), 20),
        "buyer_numeric_count": sum(1 for c in candidates if c.kind != "word"),
        "candidate_rank_fraction": rank / max(len(numeric), 1),
        "candidate_is_max": int(value is not None and value >= max_value),
        "candidate_is_min": int(value is not None and value <= min_value),
        "value_log10": math.log10(max(float(value), 1e-6)) if value is not None else 0.0,
        "relative_to_chat_max": float(value / max_value) if value is not None and max_value > 0 else 0.0,
        "repeat_count": min(repeat_count, 10),
        "offer_cue_before": int(bool(OFFER_RE.search(before))),
        "offer_cue_after": int(bool(OFFER_AFTER_RE.search(after))),
        "direct_offer": int(direct_offer_evidence(chat, candidate)),
        "question_nearby": int("?" in local or bool(re.search(r"(?iu)(можно|возможно|отдадите|сделаете|устроит ли)", local))),
        "budget_nearby": int(bool(re.search(r"(?iu)(бюджет|максимум|макс\.?|потолок|у меня есть|готов\w*)", local))),
        "discount_nearby": int(bool(DISCOUNT_RE.search(local))),
        "delivery_or_exchange_nearby": int(bool(DELIVERY_RE.search(local))),
        "date_or_duration_nearby": int(bool(DATE_UNIT_RE.search(local))),
        "measure_or_quantity_nearby": int(bool(MEASURE_RE.search(local))),
        "negation_nearby": int(bool(re.search(r"(?iu)(дорого|не готов|не могу|не подходит|нет|не соглас\w*)", local))),
        "seller_same_text": int(any(candidate.text in other.text for other in chat.messages if other.side)),
        "seller_same_value": int(seller_same_value),
        "buyer_role": "BUYER",
    }


def candidate_text(chat: Chat, candidate: Candidate | None) -> str:
    prefix = f"[VERTICAL_{chat.vertical}] "
    parts = [prefix]
    if candidate is not None:
        selected = set(range(max(0, candidate.message_index - 2), min(len(chat.messages), candidate.message_index + 3)))
        if chat.messages:
            selected.update((0, len(chat.messages) - 1))
        for index in sorted(selected):
            message = chat.messages[index]
            role = "[SELLER]" if message.side else "[BUYER]"
            if index == candidate.message_index:
                left = message.text[max(0, candidate.start - 220):candidate.start]
                right = message.text[candidate.end:min(len(message.text), candidate.end + 220)]
                current = f"{role} {left} <CANDIDATE> {candidate.text} </CANDIDATE> {right}"
            else:
                snippet = message.text
                if len(snippet) > 180:
                    snippet = f"{snippet[:125]} … {snippet[-45:]}"
                current = f"{role} {snippet}"
            parts.append(current)
    else:
        selected = sorted(set(range(min(3, len(chat.messages)))) | set(range(max(0, len(chat.messages) - 3), len(chat.messages))))
        for index in selected:
            message = chat.messages[index]
            role = "[SELLER]" if message.side else "[BUYER]"
            snippet = message.text
            if len(snippet) > 240:
                snippet = f"{snippet[:170]} … {snippet[-60:]}"
            parts.append(f"{role} {snippet}")
    return " [TURN] ".join(parts)


def build_candidate_examples(chat: Chat, candidates: Sequence[Candidate] | None = None) -> list[dict[str, Any]]:
    candidates = list(candidates if candidates is not None else extract_candidates(chat))
    seller_candidates = _seller_candidates(chat)
    rows = [
        {
            "candidate_index": index,
            "candidate": candidate,
            "text": candidate_text(chat, candidate),
            "features": candidate_features(chat, candidates, candidate, seller_candidates),
        }
        for index, candidate in enumerate(candidates)
    ]
    rows.append(
        {
            "candidate_index": None,
            "candidate": None,
            "text": candidate_text(chat, None),
            "features": candidate_features(chat, candidates, None, seller_candidates),
        }
    )
    return rows


def evaluation_metrics(chats: Sequence[Chat], predictions: Mapping[str, str]) -> dict[str, Any]:
    expected_ids = [chat.chat_id for chat in chats]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("evaluation dataset has duplicate chat_id values")
    prediction_ids = set(predictions)
    expected_set = set(expected_ids)
    if prediction_ids != expected_set:
        missing = sorted(expected_set - prediction_ids)[:5]
        extra = sorted(prediction_ids - expected_set)[:5]
        raise ValueError(f"prediction IDs mismatch; missing={missing}, extra={extra}")
    if any(value == "" for value in predictions.values()):
        raise ValueError("empty prediction is invalid; use NONE for no price")
    per_vertical: dict[str, dict[str, Any]] = {}
    for vertical in VERTICALS:
        rows = [chat for chat in chats if chat.vertical == vertical]
        positive = [chat for chat in rows if chat.target != NONE]
        predicted_prices = [chat for chat in rows if predictions[chat.chat_id] != NONE]
        correct = [chat for chat in positive if predictions[chat.chat_id] == chat.target]
        p, t, c = len(predicted_prices), len(positive), len(correct)
        f1 = 2 * c / (p + t) if p + t else 0.0
        per_vertical[vertical] = {
            "N": len(rows), "P": p, "T": t, "C": c,
            "precision": c / p if p else 0.0,
            "recall": c / t if t else 0.0,
            "F1": f1,
        }
    macro = sum(per_vertical[vertical]["F1"] for vertical in VERTICALS) / len(VERTICALS)
    return {"macro_f1": macro, "verticals": per_vertical}


def validate_answer_csv(path: str | Path, test_chats: Sequence[Chat]) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError(f"invalid answer header: {reader.fieldnames}")
        rows = list(reader)
    ids = [row["chat_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("answer.csv has duplicate IDs")
    expected = {chat.chat_id for chat in test_chats}
    actual = set(ids)
    if actual != expected:
        raise ValueError(f"answer IDs mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}")
    if any(row["target_price"] == "" for row in rows):
        raise ValueError("answer.csv contains an empty target_price")
    return {"rows": len(rows), "unique_ids": len(actual), "header": reader.fieldnames}


def write_answer_csv(path: str | Path, test_chats: Sequence[Chat], predictions: Mapping[str, str]) -> None:
    expected = {chat.chat_id for chat in test_chats}
    if set(predictions) != expected or len(predictions) != len(expected):
        raise ValueError("predictions must contain exactly one entry per test chat")
    if any(value == "" for value in predictions.values()):
        raise ValueError("empty answers are forbidden")
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=",", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["chat_id", "target_price"])
        for chat in test_chats:
            writer.writerow([chat.chat_id, predictions[chat.chat_id]])
    validate_answer_csv(path, test_chats)


def softmax_groups(candidate_scores: Sequence[float], candidates: Sequence[Candidate], none_score: float) -> tuple[list[dict[str, Any]], float]:
    def logsumexp(scores: Sequence[float]) -> float:
        if not scores:
            return -math.inf
        maximum = max(scores)
        if maximum == math.inf:
            return math.inf
        if maximum == -math.inf:
            return -math.inf
        return maximum + math.log(math.fsum(math.exp(score - maximum) for score in scores))

    scores = [float(score) for score in candidate_scores]
    none_score = float(none_score)
    log_denominator = logsumexp([*scores, none_score])
    none_probability = math.exp(none_score - log_denominator) if math.isfinite(log_denominator) else 0.0
    grouped: dict[str, list[float]] = defaultdict(list)
    indices: dict[str, list[int]] = defaultdict(list)
    for index, (candidate, score) in enumerate(zip(candidates, scores)):
        grouped[candidate.text].append(score)
        indices[candidate.text].append(index)
    output = []
    for text, values in grouped.items():
        logit = logsumexp(values)
        log_probability = logit - log_denominator
        probability = math.exp(log_probability) if log_probability > -745 else 0.0
        output.append({"text": text, "probability": probability, "log_probability": log_probability, "score": logit, "indices": indices[text]})
    output.sort(key=lambda item: (-item["score"], item["text"]))
    return output, none_probability


def prediction_from_scores(
    candidates: Sequence[Candidate], candidate_scores: Sequence[float], none_score: float,
    threshold: float = 0.0,
) -> dict[str, Any]:
    groups, none_probability = softmax_groups(candidate_scores, candidates, none_score)
    if not groups:
        return {
            "prediction": NONE, "none_score": float(none_score), "none_probability": 1.0,
            "best_candidate": None, "best_candidate_score": None, "margin": -math.inf,
            "candidate_groups": [],
        }
    best = groups[0]
    margin = best["score"] - float(none_score)
    prediction = best["text"] if margin >= threshold else NONE
    return {
        "prediction": prediction,
        "none_score": float(none_score),
        "none_probability": none_probability,
        "best_candidate": best["text"],
        "best_candidate_score": best["score"],
        "best_candidate_probability": best["probability"],
        "margin": margin,
        "candidate_groups": groups,
    }


def optimize_threshold(chats: Sequence[Chat], margins: Mapping[str, float], best_texts: Mapping[str, str]) -> dict[str, Any]:
    """Sweep sorted OOF margins with exact macro-F1 and exact-string correctness."""
    gold_by_id = {chat.chat_id: chat.target for chat in chats}
    vertical_by_id = {chat.chat_id: chat.vertical for chat in chats}
    ids = list(gold_by_id)
    values = [margins.get(chat_id, -math.inf) for chat_id in ids]
    order = sorted(range(len(ids)), key=lambda index: values[index], reverse=True)
    total_t = {vertical: sum(1 for chat in chats if chat.vertical == vertical and chat.target != NONE) for vertical in VERTICALS}
    p = Counter({vertical: 0 for vertical in VERTICALS})
    c = Counter({vertical: 0 for vertical in VERTICALS})
    candidates_to_check: list[tuple[float, float]] = [(math.inf, 0.0)]
    best_threshold = math.inf
    best_score = 0.0
    cursor = 0
    while cursor < len(order):
        value = values[order[cursor]]
        stop = cursor
        while stop < len(order) and values[order[stop]] == value:
            index = order[stop]
            chat_id = ids[index]
            prediction = best_texts.get(chat_id, NONE)
            if prediction != NONE:
                vertical = vertical_by_id[chat_id]
                p[vertical] += 1
                if gold_by_id[chat_id] != NONE and prediction == gold_by_id[chat_id]:
                    c[vertical] += 1
            stop += 1
        f1s = [2 * c[vertical] / (p[vertical] + total_t[vertical]) if p[vertical] + total_t[vertical] else 0.0 for vertical in VERTICALS]
        score = sum(f1s) / len(VERTICALS)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and value > best_threshold):
            best_score = score
            best_threshold = value
        cursor = stop
    return {"threshold": best_threshold, "macro_f1": best_score}


def optimize_threshold_by_vertical(chats: Sequence[Chat], margins: Mapping[str, float], best_texts: Mapping[str, str]) -> dict[str, Any]:
    thresholds: dict[str, float] = {}
    for vertical in VERTICALS:
        subset = [chat for chat in chats if chat.vertical == vertical]
        result = optimize_threshold(subset, margins, best_texts)
        thresholds[vertical] = result["threshold"]
    predictions = {
        chat.chat_id: best_texts.get(chat.chat_id, NONE)
        if margins.get(chat.chat_id, -math.inf) >= thresholds[chat.vertical]
        else NONE
        for chat in chats
    }
    metrics = evaluation_metrics(chats, predictions)
    return {"thresholds": thresholds, "macro_f1": metrics["macro_f1"], "metrics": metrics}


def all_threshold_predictions(chats: Sequence[Chat], margins: Mapping[str, float], best_texts: Mapping[str, str], threshold: float | Mapping[str, float]) -> dict[str, str]:
    output: dict[str, str] = {}
    for chat in chats:
        limit = threshold[chat.vertical] if isinstance(threshold, Mapping) else threshold
        output[chat.chat_id] = best_texts.get(chat.chat_id, NONE) if margins.get(chat.chat_id, -math.inf) >= limit else NONE
    return output


def json_safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def dump_json(path: str | Path, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
