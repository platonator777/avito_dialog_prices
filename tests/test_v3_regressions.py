"""Short exact-slice regressions for the V3 candidate generator."""

from __future__ import annotations

import unittest

from avito_price import Chat, Message, NONE, candidate_available, extract_candidates


class V3RegressionExamples(unittest.TestCase):
    def test_comma_decimal_k_suffix_is_preserved(self) -> None:
        chat = Chat("r1", "Goods", [Message(False, "За 12,5к заберу.")], "12,5к")
        self.assertTrue(candidate_available(chat, extract_candidates(chat), "12,5к"))

    def test_competitor_amount_alone_is_not_an_offer(self) -> None:
        chat = Chat("r2", "Goods", [Message(False, "У соседей 6800. Ваши 6800 мне дорого.")], NONE)
        self.assertTrue(any(candidate.text == "6800" for candidate in extract_candidates(chat)))
        self.assertEqual(chat.target, NONE)

    def test_same_competitor_amount_can_be_accepted(self) -> None:
        chat = Chat("r3", "Goods", [Message(False, "У соседей 6800. Ваши 6800 меня устраивают.")], "6800")
        self.assertTrue(candidate_available(chat, extract_candidates(chat), "6800"))

    def test_rejected_larger_amount_does_not_win(self) -> None:
        chat = Chat("r4", "Transport", [Message(False, "20к не потяну, максимум 18к.")], "18к")
        self.assertTrue(candidate_available(chat, extract_candidates(chat), "18к"))

    def test_earlier_larger_accepted_amount_stays_the_maximum(self) -> None:
        chat = Chat("r5", "Goods", [Message(False, "20к потяну; сначала предлагал 18к.")], "20к")
        self.assertTrue(candidate_available(chat, extract_candidates(chat), "20к"))

    def test_nbsp_and_ruble_sign_are_preserved(self) -> None:
        price = "42\u00a0000 ₽"
        chat = Chat("r6", "Goods", [Message(False, f"За {price} куплю.")], price)
        self.assertTrue(candidate_available(chat, extract_candidates(chat), price))


if __name__ == "__main__":
    unittest.main()
