import unittest

from cardinal_tarot import MAJOR, MINOR, RANKS, tarot_context, tarot_symbols


class TarotContextTests(unittest.TestCase):
    def test_actual_summon_recognizes_mixed_names_and_number_in_order(self):
        result = tarot_context("so death 4 of cups and the world for my future")
        self.assertLess(len(result), 300)
        self.assertLess(result.index("Death:"), result.index("Four of Cups:"))
        self.assertLess(result.index("Four of Cups:"), result.index("The World:"))
        self.assertIn("overlooked offer", result)
        self.assertEqual(
            [
                name
                for name, _ in tarot_symbols(
                    "so death 4 of cups and the world for my future"
                )
            ],
            ["Death", "Four of Cups", "The World"],
        )

    def test_entire_deck_has_distinct_upright_and_reversed_themes(self):
        names = [*MAJOR, *(f"{rank} of {suit}" for suit in MINOR for rank in RANKS)]
        self.assertEqual(len(set(names)), 78)
        for name in names:
            with self.subTest(name=name):
                normal = tarot_context(f"tarot: {name}")
                reversed_card = tarot_context(f"tarot: {name} (reversed)")
                self.assertIn(f"{name}:", normal)
                self.assertIn(f"{name} reversed:", reversed_card)
                self.assertNotEqual(
                    normal.rsplit(":", 1)[1], reversed_card.rsplit(":", 1)[1]
                )

    def test_numeric_aliases_and_local_orientation(self):
        result = tarot_context(
            "my tarot spread: reversed vi of coins, KnS, 4C upright and Judgement"
        )
        self.assertIn("Six of Pentacles reversed:", result)
        self.assertIn("Knight of Swords:", result)
        self.assertIn("Four of Cups:", result)
        self.assertIn("Judgement:", result)
        self.assertIn("The World:", tarot_context("Death, 4C, The World"))
        self.assertIn("The Tower:", tarot_context("What does the Tower card mean?"))
        self.assertIn("The Hermit:", tarot_context("I drew the Hermit"))

    def test_selecting_a_post_or_naming_a_new_spread(self):
        selected = "Ace of Coins, The Star"
        answer = tarot_context("interpret my spread, one line for each card", selected)
        self.assertIn("Ace of Pentacles:", answer)
        self.assertIn("The Star:", answer)
        new_spread = tarot_context(
            "this reading is now Four of Cups reversed.", selected
        )
        self.assertIn("Four of Cups reversed:", new_spread)
        self.assertNotIn("Ace of Pentacles", new_spread)

    def test_ordinary_prose_and_unsupplied_cards(self):
        for text in (
            "I need four cups of tea",
            "What does death mean in the world?",
            "Check the AC",
            "Can you spread butter on my toast?",
            "Do a tarot reading",
        ):
            with self.subTest(text=text):
                self.assertEqual(tarot_context(text), "")
        self.assertEqual(
            tarot_context("How do I bake bread?", "The World and The Tower"), ""
        )

    def test_channel_lookup_is_not_a_tarot_reading(self):
        for question in (
            "who posted the Four of Cups?",
            "quote the message about the Four of Cups",
            "what did Sam say about the Four of Cups?",
            "Find the post about Four of Cups.",
        ):
            self.assertEqual(tarot_symbols(question, "tarot spread"), [])
        self.assertEqual(
            tarot_symbols("What does the Four of Cups suggest about my future?")[0][0],
            "Four of Cups",
        )
