"""Matched contrast pairs and leakage-safe controls for the single V3 run."""

from __future__ import annotations

import random
import csv
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Sequence

from avito_price import (
    Chat,
    Message,
    NONE,
    buyer_contains_target,
    candidate_available,
    comparable_value,
    extract_candidates,
)


FAMILY_COUNTS = {
    "foreign_price_vs_offer": 160,
    "deal_direction": 140,
    "quantity_vs_rate": 120,
    "repeated_price_acceptance": 100,
    "discount_vs_total": 100,
    "maximum_and_negation": 120,
    "range_and_format": 60,
}
VERTICAL_COUNTS = {"Services": 400, "Realty": 160, "Transport": 140, "Goods": 100}
VERTICAL_STEP = {"Services": 100, "Goods": 100, "Transport": 1000, "Realty": 10000}
VERTICAL_VALUE_BOUNDS = {
    "Services": (300, 1_000_000),
    "Goods": (500, 2_000_000),
    "Transport": (5_000, 20_000_000),
    "Realty": (100_000, 200_000_000),
}
ITEMS = {
    "Goods": ["шкаф", "телефон", "стол", "комплект колес", "диван", "холодильник", "велосипед", "монитор"],
    "Transport": ["автомобиль", "машину", "мотоцикл", "прицеп", "комплект колес", "фургон", "скутер"],
    "Realty": ["квартиру", "дом", "участок", "гараж", "комнату", "дачу", "помещение"],
    "Services": ["работу", "заказ", "ремонт", "сборку шкафа", "монтаж", "доставку", "услугу"],
}

TRAIN_PHRASES = {
    "foreign_price_vs_offer": [
        ("В соседней мастерской за такую работу назвали {price}.", "Вы за {price} возьмётесь?"),
        ("Мне уже считали эту услугу в {price}.", "А вы готовы сделать за {price}?"),
        ("У другого мастера вышло {price}.", "У вас можно заказать за {price}?"),
        ("За эту работу в другом месте просят {price}.", "Сможете выполнить за {price}?"),
        ("Нашёл объявление с ценой {price} за такую же вещь.", "За {price} продадите?"),
        ("У знакомого похожий вариант оценили в {price}.", "Если предложу {price}, договоримся?"),
        ("В сервисе рядом озвучили {price} за ремонт.", "Вы согласны сделать за {price}?"),
        ("Мне назвали сумму {price} в другой компании.", "У вас получится за {price}?"),
        ("Похожее предложение видел за {price}.", "У вас за {price} договоримся?"),
        ("Заказ в другой фирме выходит на {price}.", "Возьмётесь за {price}?"),
    ],
    "quantity_vs_rate": [
        ("Нужно подготовить {quantity} {unit}.", "Нужно подготовить {quantity} {unit}, за {price} возьмётесь?"),
        ("В заявке указано {quantity} {unit}.", "В заявке указано {quantity} {unit}. Сколько возьмёте за {price}?"),
        ("Потребуется заменить {quantity} {unit}.", "Потребуется заменить {quantity} {unit}. Сделаете за {price}?"),
        ("Для заказа нужно {quantity} {unit}.", "Для заказа нужно {quantity} {unit}. Готов оплатить {price}, берётесь?"),
        ("Объём задачи — {quantity} {unit}.", "Объём задачи — {quantity} {unit}. За {price} сможете всё сделать?"),
        ("Есть {quantity} {unit}, нужно проверить состояние.", "Есть {quantity} {unit}. За {price} готовы приехать и проверить?"),
        ("Для заказа понадобится {quantity} {unit}.", "Для заказа понадобится {quantity} {unit}. За {price} возьмётесь за весь объём?"),
        ("В перечне работ стоит {quantity} {unit}.", "В перечне работ стоит {quantity} {unit}. Выполните всё за {price}?"),
        ("По объекту указано {quantity} {unit}.", "По объекту указано {quantity} {unit}. За {price} готовы взяться?"),
        ("В заказе указано {quantity} {unit}.", "В заказе указано {quantity} {unit}. Берёте весь заказ за {price}?"),
    ],
    "repeated_price_acceptance": [
        ("{price} мне дорого, за эту сумму не готов.", "{price} меня устраивает, давайте оформим."),
        ("За {price} не подходит, выходит слишком дорого.", "За {price} подходит, можно записать."),
        ("{price} не потяну, это выше бюджета.", "{price} могу оплатить, договариваемся."),
        ("Нет, {price} для меня дороговато.", "Да, {price} меня устраивает."),
        ("{price} не рассматриваю, дорого.", "{price} подходит, подтверждаю заказ."),
        ("За {price} не готов брать.", "За {price} готов забрать сегодня."),
        ("{price} слишком много, откажусь.", "{price} нормально, согласен."),
        ("Нет, {price} не устроит.", "Да, {price} устроит, фиксируйте."),
        ("{price} мне не подходит по цене.", "{price} мне подходит по цене."),
        ("При цене {price} тогда не буду брать.", "При цене {price} беру, оформляйте."),
    ],
    "discount_vs_total": [
        ("Сможете уступить {discount}?", "Сможете уступить {discount}? За {price} заберу."),
        ("Можно скидку {discount}?", "За {price} готов оформить, скидку {discount} получится сделать?"),
        ("А {discount} скинете?", "Заберу за {price}; {discount} сможете уступить?"),
        ("Уступите хотя бы {discount}?", "Я предлагаю {price} за весь заказ, {discount} уступите?"),
        ("Если скидка {discount}, устроит?", "За {price} беру, скидку {discount} ещё обсуждаем?"),
        ("Сбросите {discount} от цены?", "Я забираю за {price}. Сможете сбросить {discount}?"),
        ("Возможен торг на {discount}?", "Могу заплатить {price} за всё, торг на {discount} возможен?"),
        ("Скидку {discount} дадите?", "За {price} согласен, скидку {discount} дадите?"),
        ("Скиньте {discount}, пожалуйста.", "Готов за {price} забрать, скиньте {discount}, пожалуйста."),
        ("На {discount} уступить сможете?", "За {price} договоримся? И сможете уступить {discount}?"),
    ],
    "maximum_and_negation": [
        ("Могу предложить {low}. За {high} точно не возьму.", "Могу предложить {low}. Если вариант будет с комплектом, заплачу {high}."),
        ("Бюджет {low}, {high} уже не потяну.", "Бюджет {low}, но с доставкой готов заплатить {high}."),
        ("За {high} не согласен, могу дать {low}.", "Сначала думал про {low}, но за {high} готов купить при хорошем состоянии."),
        ("Мой предел {low}; {high} для меня дорого.", "Обычно рассчитывал на {low}, но с учётом работ согласен заплатить {high}."),
        ("Больше {low} не предложу, {high} не подходит.", "Могу предложить {low}, а с гарантией подниму сумму до {high}."),
        ("{high} не рассматриваю. Мой вариант — {low}.", "{low} был первым предложением, но за {high} готов забрать сегодня."),
        ("За {low} могу взять, выше до {high} не дойду.", "Начинал с {low}; за {high} тоже готов купить, если всё в комплекте."),
        ("{low} мой максимум, {high} не устроит.", "Планировал потратить {low}, но при доставке соглашусь заплатить {high}."),
        ("Только {low}. {high} точно не потяну.", "Сначала предлагал {low}, теперь готов оплатить {high}."),
        ("Согласен на {low}, но не на {high}.", "Могу начать с {low}, за {high} тоже готов взять после проверки."),
    ],
}

DIRECTION_PROMPTS = {
    "sale": [
        "Сколько хотите выручить от продажи?",
        "За какую сумму планируете продать?",
        "Какую цену выставили бы на продажу?",
        "Сколько хотите получить, если продаёте?",
        "Почём готовы отдать свой вариант?",
        "На какую стоимость рассчитываете при продаже?",
        "Какую сумму хотите выручить за свой предмет?",
        "Сколько хотите получить за вещь?",
        "Какова ваша цена как продавца?",
        "Сколько хотите получить от сделки?",
    ],
    "budget": [
        "Какую сумму заложили на покупку?",
        "Сколько готовы потратить?",
        "Какой бюджет рассматриваете?",
        "До какой суммы ищете подходящий вариант?",
        "Какой максимум готовы заплатить?",
        "Сколько планируете отдать за покупку?",
        "Какой ценовой предел для вас приемлем?",
        "Какую сумму можете выделить?",
        "На какую стоимость ориентируетесь как покупатель?",
        "Сколько рассчитываете заплатить?",
    ],
}

CONTROL_PHRASES = {
    "foreign_price_vs_offer": [
        ("В другой фирме расчёт за это получился {price}.", "Если у вас будет {price}, оформлю."),
        ("Сравнивал похожие варианты, видел цену {price}.", "Ваш вариант за {price} готов забрать."),
        ("На стороне мне озвучили {price}.", "Вы за {price} согласитесь выполнить?"),
    ],
    "quantity_vs_rate": [
        ("В исходных данных указано {quantity} {unit}.", "В исходных данных указано {quantity} {unit}; за {price} сможете взяться?"),
        ("Всего потребуется {quantity} {unit}.", "Всего потребуется {quantity} {unit}. Готов заплатить {price} за работу."),
    ],
    "repeated_price_acceptance": [
        ("Эта сумма {price} мне не подходит.", "По цене {price} согласен, подтверждаю."),
        ("Нет, {price} для меня выше бюджета.", "Да, {price} нормально, бронируйте."),
    ],
    "discount_vs_total": [
        ("От общей суммы можно убрать {discount}?", "Готов купить за {price}; от общей суммы можно убрать {discount}?"),
        ("На {discount} дешевле сделаете?", "За {price} оформляю. На {discount} дешевле сделаете?"),
    ],
    "maximum_and_negation": [
        ("{high} не подходит, мой бюджет {low}.", "Рассчитывал на {low}, однако {high} устроит при доставке."),
        ("Выше {high} точно не согласен, могу {low}.", "Предложил {low}, но до {high} готов подняться, если всё исправно."),
    ],
    "range_and_format": [
        ("Рассматриваю сумму между {low} и {high} тыс.", "Потолок расходов {cap} ₽, дороже уже не получится."),
        ("Ориентир от {low} до {high} тыс.", "Выше {cap} рублей не потяну."),
    ],
}

UNITS = {
    "Goods": ["листов", "деталей", "штук", "комплектов", "упаковок"],
    "Transport": ["километров", "дисков", "шин", "мест", "часов"],
    "Realty": ["квадратных метров", "комнат", "соток", "этажей", "участков"],
    "Services": ["листов", "окон", "этапов", "точек", "часов", "деталей"],
}


@dataclass(frozen=True)
class SyntheticRecord:
    chat: Chat
    pair_id: str
    family: str
    source: str
    changed_meaning: str
    rival: str | None
    pair_side: str
    is_control: bool = False
    source_chat_id: str | None = None


def _rounded(value: Decimal, step: int) -> int:
    return max(step, int((value / step).quantize(Decimal("1"))) * step)


def _format_price(value: int, style: int) -> str:
    if style == 0:
        return str(value)
    if style == 1:
        return f"{value:,}".replace(",", " ") + " ₽"
    if style == 2:
        return f"{value:,}".replace(",", " ") + " руб"
    if style == 3 and value >= 1_000_000:
        scaled = Decimal(value) / Decimal(1_000_000)
        text = f"{scaled:.1f}".rstrip("0").rstrip(".").replace(".", ",")
        return f"{text} млн"
    if style in (3, 4) and value >= 1_000:
        scaled = Decimal(value) / Decimal(1_000)
        text = f"{scaled:.1f}".rstrip("0").rstrip(".").replace(".", ",")
        suffix = "к" if style == 4 else " тыс"
        return f"{text}{suffix}"
    return str(value) + " ₽"


def _amount_pools(train: Sequence[Chat]) -> dict[str, list[Decimal]]:
    pools = {vertical: [] for vertical in VERTICAL_COUNTS}
    for chat in train:
        if chat.target in (None, NONE):
            continue
        candidate = next((item for item in extract_candidates(chat) if item.text == chat.target), None)
        value = comparable_value(candidate) if candidate is not None else None
        lower, upper = VERTICAL_VALUE_BOUNDS[chat.vertical]
        if value is not None and Decimal(lower) <= value <= Decimal(upper):
            pools[chat.vertical].append(value)
    if any(not pools[vertical] for vertical in pools):
        raise ValueError("training data has no usable positive price in one or more verticals")
    return pools


def _draw_amount(rng: random.Random, pools: dict[str, list[Decimal]], vertical: str) -> int:
    step = VERTICAL_STEP[vertical]
    base = rng.choice(pools[vertical])
    factor = Decimal(rng.choice(("0.78", "0.88", "0.96", "1.0", "1.06", "1.14", "1.24")))
    lower, upper = VERTICAL_VALUE_BOUNDS[vertical]
    value = min(Decimal(upper), max(Decimal(lower), base * factor))
    return _rounded(value, step)


def _draw_discount(rng: random.Random, total: int, vertical: str) -> int:
    step = VERTICAL_STEP[vertical]
    fraction = Decimal(rng.choice(("0.025", "0.04", "0.06", "0.08")))
    return min(total - step, max(step, _rounded(Decimal(total) * fraction, step)))


def _template_dialogues(
    family: str,
    vertical: str,
    rng: random.Random,
    pools: dict[str, list[Decimal]],
    phrase_pair: tuple[str, str],
    index: int,
    control: bool,
) -> tuple[Chat, Chat, str | None, str | None, str]:
    item = rng.choice(ITEMS[vertical])
    step = VERTICAL_STEP[vertical]
    style = rng.randrange(5)
    price_value = _draw_amount(rng, pools, vertical)
    price = _format_price(price_value, style)
    pair_side_a: str | None = None
    pair_side_b: str | None = None

    if family == "foreign_price_vs_offer":
        reported, offer = phrase_pair
        shared = reported.format(price=price)
        # Match the amount and its number of mentions across both sides. The
        # only material change is whether the buyer accepts this seller's price.
        a = Chat("", vertical, [Message(True, "Что уже сравнивали по цене?"), Message(False, f"{shared} Ваша цена {price} мне не подходит, дорого.")], NONE)
        b = Chat("", vertical, [Message(True, "Что уже сравнивали по цене?"), Message(False, f"{shared} Ваша цена {price} меня устраивает, оформляйте.")], price)
        pair_side_a, pair_side_b = price, NONE
        changed = "чужая сумма сравнения превращается в собственное предложение"

    elif family == "deal_direction":
        response = price
        if control:
            prompt_a = "Какую выручку ждёте от продажи?"
            prompt_b = "Какую сумму выделили на покупку?"
        else:
            prompt_a = rng.choice(DIRECTION_PROMPTS["sale"])
            prompt_b = rng.choice(DIRECTION_PROMPTS["budget"])
        a = Chat("", vertical, [Message(True, prompt_a), Message(False, response)], NONE)
        b = Chat("", vertical, [Message(True, prompt_b), Message(False, response)], price)
        pair_side_a, pair_side_b = price, NONE
        changed = "короткая сумма означает цену продажи или бюджет покупателя"

    elif family == "quantity_vs_rate":
        quantity = rng.choice(("16", "18", "19", "20", "26", "30", "36", "48", "50", "80", "120", "240", "360", "480"))
        unit = rng.choice(UNITS[vertical])
        neg, pos = phrase_pair
        a = Chat("", vertical, [Message(True, "Уточните количество или объём."), Message(False, neg.format(quantity=quantity, unit=unit, price=price))], NONE)
        b = Chat("", vertical, [Message(True, "Уточните количество или объём."), Message(False, pos.format(quantity=quantity, unit=unit, price=price))], price)
        pair_side_a, pair_side_b = quantity, quantity
        changed = "количество или характеристика отделяется от предложенной ставки"

    elif family == "repeated_price_acceptance":
        negative, positive = phrase_pair
        if vertical == "Services":
            quote = f"Могу оказать услугу за {price}."
        elif vertical == "Realty":
            quote = f"Готов продать за {price}."
        else:
            quote = f"Могу отдать за {price}."
        a = Chat("", vertical, [Message(True, quote), Message(False, negative.format(price=price))], NONE)
        b = Chat("", vertical, [Message(True, quote), Message(False, positive.format(price=price))], price)
        pair_side_a, pair_side_b = price, NONE
        changed = "повтор суммы выражает отказ или согласие"

    elif family == "discount_vs_total":
        total = max(price_value * 2, price_value + 20 * step)
        full = _format_price(total, style)
        discount = _format_price(_draw_discount(rng, total, vertical), rng.choice((0, 1, 2)))
        negative, positive = phrase_pair
        a = Chat("", vertical, [Message(True, f"В объявлении указана цена {full}."), Message(False, negative.format(discount=discount, price=full))], NONE)
        b = Chat("", vertical, [Message(True, f"В объявлении указана цена {full}."), Message(False, positive.format(discount=discount, price=full))], full)
        pair_side_a, pair_side_b = discount, discount
        changed = "сумма скидки отделяется от полной цены покупки"

    elif family == "maximum_and_negation":
        low_value = _draw_amount(rng, pools, vertical)
        high_value = max(low_value + step, _rounded(Decimal(low_value) * Decimal(rng.choice(("1.12", "1.2", "1.3", "1.45"))), step))
        low = _format_price(low_value, rng.randrange(5))
        high = _format_price(high_value, rng.randrange(5))
        # Counterbalance whether the largest amount is mentioned early or late.
        # Both sides of a pair use the same amount order, so position alone
        # cannot reveal which amount is gold.
        if index % 2:
            negative = "За {high} точно не потяну; мой предел — {low}."
            positive = "За {high} готов оформить; раньше предлагал {low}."
        else:
            negative = "Сначала предлагал {low}, но {high} уже не потяну."
            positive = "Сначала предлагал {low}, теперь готов заплатить {high}."
        a = Chat("", vertical, [Message(True, f"Что готовы предложить за {item}?") , Message(False, negative.format(low=low, high=high))], low)
        b = Chat("", vertical, [Message(True, f"Что готовы предложить за {item}?") , Message(False, positive.format(low=low, high=high))], high)
        pair_side_a, pair_side_b = high, low
        changed = "отрицание исключает большую сумму либо условие делает её приемлемой"

    elif family == "range_and_format":
        low_value = max(_draw_amount(rng, pools, vertical), VERTICAL_VALUE_BOUNDS[vertical][0])
        high_value = max(low_value + step, _rounded(Decimal(low_value) * Decimal(rng.choice(("1.1", "1.16", "1.25"))), step))
        cap_value = max(high_value, _rounded(Decimal(high_value) * Decimal(rng.choice(("1.0", "1.08", "1.12"))), step))
        # A compact range with one trailing unit gives the extractor a recoverable upper slice.
        unit_style = "тыс" if high_value >= 1_000_000 else rng.choice(("тыс", "тыс.", "к"))
        divisor = 1000
        lo_short = _format_compact(low_value, divisor, "к" if unit_style == "к" else "")
        hi_short = _format_compact(high_value, divisor, unit_style)
        upper = hi_short
        cap = _format_price(cap_value, rng.choice((1, 2)))
        if control:
            range_text = f"Рассматриваю сумму от {lo_short} до {hi_short}{'' if hi_short.endswith('.') else '.'}"
            # `cap` already includes ₽ or руб; don't append a second currency.
            bound_text = f"Больше {cap} выделить не смогу."
        else:
            range_text = f"Бюджет держу в пределах {lo_short}–{hi_short}{'' if hi_short.endswith('.') else '.'}"
            bound_text = f"Потолок расходов {cap}, выше не потяну."
        a = Chat("", vertical, [Message(True, "Какой бюджет рассматриваете?"), Message(False, range_text)], upper)
        b = Chat("", vertical, [Message(True, "Какой бюджет рассматриваете?"), Message(False, bound_text)], cap)
        pair_side_a, pair_side_b = _format_compact(low_value, divisor, ""), None
        changed = "для диапазона берётся верхняя граница, для бюджета сохраняется формат суммы"

    else:
        raise ValueError(f"unknown synthetic family: {family}")

    a.chat_id = f"v3syn-{family[:5]}-{index:04d}-a"
    b.chat_id = f"v3syn-{family[:5]}-{index:04d}-b"
    _vary_conversation_shape(a, b, index)
    return a, b, pair_side_a, pair_side_b, changed


def _vary_conversation_shape(a: Chat, b: Chat, index: int) -> None:
    """Keep the scenario intact while varying who starts and turn count."""
    shape = index % 5
    if shape == 0:
        return
    for chat in (a, b):
        seller_prompt, buyer_reply = chat.messages
        if shape == 1:
            chat.messages = [Message(False, "Здравствуйте, вопрос по объявлению."), seller_prompt, buyer_reply]
        elif shape == 2:
            chat.messages = [seller_prompt, Message(False, "Да, уточняю условия."), buyer_reply]
        elif shape == 3:
            chat.messages = [
                Message(False, "Здравствуйте, объявление ещё актуально?"),
                Message(True, "Да, актуально."), seller_prompt, buyer_reply,
            ]
        else:
            chat.messages = [
                Message(False, "Здравствуйте, объявление ещё актуально?"),
                Message(True, "Да, актуально."),
                Message(False, "Тогда уточню по цене."),
                seller_prompt, buyer_reply, Message(True, "Понял, спасибо."),
            ]


def build_balanced_control_pairs(train: Sequence[Chat], seed: int = 421) -> list[SyntheticRecord]:
    """Build 70 independent pairs, evenly spread across all verticals."""
    rng = random.Random(seed)
    pools = _amount_pools(train)
    verticals = list(VERTICAL_COUNTS)
    controls: list[SyntheticRecord] = []
    pair_index = 0
    for family_index, family in enumerate(FAMILY_COUNTS):
        phrases = CONTROL_PHRASES.get(family)
        if not phrases:
            phrases = [
                ("Рассматриваю от {low} до {high} тыс.", "Не могу потратить больше {cap} ₽."),
                ("Вилка выходит {low}–{high} тысяч.", "Лимит расходов — {cap} рублей."),
            ]
        # Two pairs per vertical, plus two rotating extras. Across seven
        # families this yields 17/18 pairs per vertical in total.
        family_verticals = (verticals * 2) + [verticals[family_index % 4], verticals[(family_index + 1) % 4]]
        rng.shuffle(family_verticals)
        for pair_number, vertical in enumerate(family_verticals):
            phrase_pair = rng.choice(phrases)
            a, b, rival_a, rival_b, changed = _template_dialogues(
                family, vertical, rng, pools, phrase_pair, pair_index, True,
            )
            a.chat_id = f"v3control-{family[:5]}-{pair_number:02d}-a"
            b.chat_id = f"v3control-{family[:5]}-{pair_number:02d}-b"
            for chat in (a, b):
                if chat.target != NONE and not _check_exact(chat, chat.target):
                    raise ValueError(f"control target is not an exact candidate: {family} {chat.chat_id} {chat.target!r}")
                if not extract_candidates(chat):
                    raise ValueError(f"control example has no candidate: {family} {chat.chat_id}")
            pair_id = f"v3-control-pair-{pair_index:04d}"
            controls.extend((
                SyntheticRecord(a, pair_id, family, "held_out_template", changed, rival_a, "a", True),
                SyntheticRecord(b, pair_id, family, "held_out_template", changed, rival_b, "b", True),
            ))
            pair_index += 1
    return controls


@dataclass(frozen=True)
class RealContrastPair:
    source: Chat
    variant: SyntheticRecord


def build_real_contrast_pairs(
    train: Sequence[Chat],
    oof_path: str | Path,
    seed: int = 42,
    heldout_per_vertical: dict[str, int] | None = None,
    min_training_pairs: int | None = 300,
    max_training_pairs: int | None = 400,
) -> tuple[list[RealContrastPair], list[RealContrastPair], dict[str, int]]:
    """Use OOF cases with the gold string ranked second; hold some out first."""
    heldout_per_vertical = heldout_per_vertical or {"Goods": 9, "Transport": 9, "Realty": 9, "Services": 8}
    by_id = {chat.chat_id: chat for chat in train}
    with Path(oof_path).open("r", encoding="utf-8-sig", newline="") as handle:
        oof_rows = list(csv.DictReader(handle))
    oof_by_id = {row["chat_id"]: row for row in oof_rows}
    if len(oof_by_id) != len(oof_rows) or set(oof_by_id) != set(by_id):
        raise ValueError("OOF predictions do not align with the cleaned train IDs")

    eligible: dict[str, list[tuple[Chat, str, str]]] = {vertical: [] for vertical in VERTICAL_COUNTS}
    for chat in train:
        row = oof_by_id[chat.chat_id]
        if row["target"] != (chat.target or NONE) or row["vertical"] != chat.vertical:
            raise ValueError(f"OOF target or vertical mismatch for {chat.chat_id}")
        if row["prediction"] == row["target"] or row["target"] in (None, NONE):
            continue
        ranked: list[str] = []
        for item in json.loads(row["best_candidates"]):
            text = item.get("text")
            if text and text not in ranked:
                ranked.append(text)
        if len(ranked) < 2 or ranked[1] != row["target"]:
            continue
        candidates = extract_candidates(chat)
        if not candidate_available(chat, candidates, row["target"]) or not buyer_contains_target(chat, row["target"]):
            continue
        gold = next((candidate for candidate in candidates if candidate.text == row["target"]), None)
        if gold is None:
            continue

        # Prefer the OOF top rival. If it is only a formatting variant of the
        # gold price, choose a distinct parsed amount from the original chat.
        rival = next((candidate for candidate in candidates if candidate.text == ranked[0]), None)
        gold_value = comparable_value(gold)
        rival_value = comparable_value(rival) if rival is not None else None
        if rival is None or rival_value is None or gold_value is None or rival_value == gold_value:
            alternatives = [
                candidate for candidate in candidates
                if candidate.text != row["target"]
                and comparable_value(candidate) is not None
                and (gold_value is None or comparable_value(candidate) != gold_value)
            ]
            if alternatives:
                rival = max(alternatives, key=lambda candidate: comparable_value(candidate) or Decimal(0))
            else:
                rival = None
        rival_text = rival.text if rival is not None else NONE
        last_buyer = max(index for index, message in enumerate(chat.messages) if not message.side)
        messages = list(chat.messages)
        if rival_text == NONE:
            contrast = f"Я отзываю предложение {row['target']}; за обсуждавшиеся суммы покупать не буду."
        else:
            contrast = f"За {row['target']} не готов(а); мой максимум — {rival_text}, за него готов(а) оформить."
        messages[last_buyer] = Message(False, messages[last_buyer].text.rstrip() + "\n" + contrast)
        changed_chat = Chat(f"v3cf-{chat.chat_id}", chat.vertical, messages, rival_text)
        if rival_text != NONE and not candidate_available(changed_chat, extract_candidates(changed_chat), rival_text):
            raise ValueError(f"counterfactual maximum is not an exact candidate for {chat.chat_id}: {rival_text!r}")
        if not candidate_available(changed_chat, extract_candidates(changed_chat), row["target"]):
            raise ValueError(f"original price disappeared from counterfactual {chat.chat_id}")
        variant = SyntheticRecord(
            chat=changed_chat,
            pair_id=f"v3-real-pair-{chat.chat_id}",
            family="real_oof_second_choice",
            source="clean_train_oof_error",
            changed_meaning="последняя реплика явно отклоняет эталон и задаёт новый максимум",
            rival=row["target"],
            pair_side="b",
            is_control=False,
            source_chat_id=chat.chat_id,
        )
        eligible[chat.vertical].append((chat, row["target"], rival_text))

    rng = random.Random(seed)
    controls: list[RealContrastPair] = []
    training: list[RealContrastPair] = []
    vertical_audit: dict[str, int] = {}
    for vertical, items in eligible.items():
        rng.shuffle(items)
        holdout_count = min(heldout_per_vertical.get(vertical, 0), len(items))
        controls.extend(
            RealContrastPair(source, _make_real_variant(source, target, rival, control=True))
            for source, target, rival in items[:holdout_count]
        )
        training.extend(
            RealContrastPair(source, _make_real_variant(source, target, rival, control=False))
            for source, target, rival in items[holdout_count:]
        )
        vertical_audit[vertical] = len(items)
    if min_training_pairs is not None and len(training) < min_training_pairs:
        raise ValueError(
            f"requires at least {min_training_pairs} real train scenarios after holdout; got {len(training)}"
        )
    if max_training_pairs is not None and len(training) > max_training_pairs:
        raise ValueError(
            f"requires at most {max_training_pairs} real train scenarios after holdout; got {len(training)}"
        )
    return training, controls, vertical_audit


def _make_real_variant(source: Chat, target: str, rival: str, control: bool) -> SyntheticRecord:
    candidates = extract_candidates(source)
    if not any(candidate.text == target for candidate in candidates):
        raise ValueError(f"real contrast gold is not an exact candidate in {source.chat_id}")
    last_buyer = max(index for index, message in enumerate(source.messages) if not message.side)
    messages = list(source.messages)
    if rival == NONE:
        contrast = f"Я отзываю предложение {target}; за обсуждавшиеся суммы покупать не буду."
    else:
        contrast = f"За {target} не готов(а); мой максимум — {rival}, за него готов(а) оформить."
    messages[last_buyer] = Message(False, messages[last_buyer].text.rstrip() + "\n" + contrast)
    chat_id = f"v3cf-{source.chat_id}"
    variant_chat = Chat(chat_id, source.vertical, messages, rival)
    if rival != NONE and not candidate_available(variant_chat, extract_candidates(variant_chat), rival):
        raise ValueError(f"real counterfactual maximum is not an exact candidate for {source.chat_id}: {rival!r}")
    return SyntheticRecord(
        chat=variant_chat,
        pair_id=f"v3-real-control-{source.chat_id}" if control else f"v3-real-pair-{source.chat_id}",
        family="real_oof_second_choice",
        source="held_out_train_oof_error" if control else "clean_train_oof_error",
        changed_meaning="последняя реплика явно отклоняет эталон и задаёт новый максимум",
        rival=target,
        pair_side="b",
        is_control=control,
        source_chat_id=source.chat_id,
    )


def _format_compact(value: int, divisor: int, suffix: str) -> str:
    scaled = Decimal(value) / Decimal(divisor)
    if scaled == scaled.to_integral_value():
        number = f"{int(scaled):,}".replace(",", " ") if scaled >= 1000 else str(int(scaled))
    else:
        number = f"{scaled:.1f}".rstrip("0").rstrip(".").replace(".", ",")
    space = "" if suffix == "к" else " "
    return f"{number}{space}{suffix}".rstrip()


def _check_exact(chat: Chat, expected: str) -> bool:
    return expected == NONE or any(candidate.text == expected for candidate in extract_candidates(chat))


def build_training_pairs(train: Sequence[Chat], seed: int = 42) -> tuple[list[SyntheticRecord], dict[str, int]]:
    rng = random.Random(seed)
    pools = _amount_pools(train)
    vertical_sequence = [vertical for vertical, count in VERTICAL_COUNTS.items() for _ in range(count)]
    rng.shuffle(vertical_sequence)
    records: list[SyntheticRecord] = []
    vertical_cursor = 0
    family_index = 0
    for family, count in FAMILY_COUNTS.items():
        phrases = TRAIN_PHRASES.get(family)
        for _ in range(count):
            vertical = vertical_sequence[vertical_cursor]
            vertical_cursor += 1
            phrase_pair = rng.choice(phrases) if phrases else ("", "")
            a, b, rival_a, rival_b, changed = _template_dialogues(
                family, vertical, rng, pools, phrase_pair, family_index, False,
            )
            family_index += 1
            target_a, target_b = a.target or NONE, b.target or NONE
            for chat, expected in ((a, target_a), (b, target_b)):
                if expected != NONE and not _check_exact(chat, expected):
                    raise ValueError(f"synthetic target is not an exact candidate: {family} {chat.chat_id} {expected!r}")
                if not extract_candidates(chat):
                    raise ValueError(f"synthetic example has no candidate: {family} {chat.chat_id}")
            records.extend((
                SyntheticRecord(a, f"v3-pair-{family_index:04d}", family, "independent_template", changed, rival_a, "a"),
                SyntheticRecord(b, f"v3-pair-{family_index:04d}", family, "independent_template", changed, rival_b, "b"),
            ))
    return records, dict(VERTICAL_COUNTS)


def build_control_pairs(train: Sequence[Chat], seed: int = 421) -> list[SyntheticRecord]:
    rng = random.Random(seed)
    pools = _amount_pools(train)
    controls: list[SyntheticRecord] = []
    verticals = list(VERTICAL_COUNTS)
    next_id = 0
    for family in FAMILY_COUNTS:
        phrases = CONTROL_PHRASES.get(family)
        if not phrases:
            phrases = [
                ("Рассматриваю от {low} до {high} тыс.", "Не могу потратить больше {cap} ₽."),
                ("Вилка выходит {low}–{high} тысяч.", "Лимит расходов — {cap} рублей."),
            ]
        for pair_number in range(10):
            vertical = verticals[(next_id + pair_number) % len(verticals)]
            phrase_pair = rng.choice(phrases)
            a, b, rival_a, rival_b, changed = _template_dialogues(
                family, vertical, rng, pools, phrase_pair, next_id, True,
            )
            a.chat_id = f"v2control-{family[:5]}-{pair_number:02d}-a"
            b.chat_id = f"v2control-{family[:5]}-{pair_number:02d}-b"
            for chat in (a, b):
                if chat.target != NONE and not _check_exact(chat, chat.target):
                    raise ValueError(f"control target is not an exact candidate: {family} {chat.chat_id} {chat.target!r}")
                if not extract_candidates(chat):
                    raise ValueError(f"control example has no candidate: {family} {chat.chat_id}")
            controls.extend((
                SyntheticRecord(a, f"v2-control-pair-{next_id:04d}", family, "held_out_template", changed, rival_a, "a", True),
                SyntheticRecord(b, f"v2-control-pair-{next_id:04d}", family, "held_out_template", changed, rival_b, "b", True),
            ))
            next_id += 1
    return controls
