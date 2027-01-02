# SPDX-License-Identifier: Apache-2.0
"""Original fixtures and deliberate corruptions for the extractors."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from clarity_lessons import textbook, worked

HEAT = """A small tank of hot water can store energy for an evening shower. The water in the tank cools because the room is colder than the tank. The difference between those temperatures affects how quickly energy leaves the water. For example, a tank in a cold shed loses more heat overnight than an identical tank in a warm kitchen. The amount of energy that escapes also depends on the area of the tank and the material around it. A thick jacket of foam slows the transfer by trapping pockets of air. The jacket cannot supply new energy, so eventually the water approaches room temperature."""

PANS = """The shape of a container changes how much of its surface touches the air. Imagine pouring the same volume of warm soup into a shallow pan and a tall cup. More soup is exposed in the pan, so evaporation can carry away energy more quickly. A lid can slow that process by keeping moist air close to the surface. A metal spoon can also conduct energy out of the soup through its handle. To test the effect of shape alone, use the same material for both containers and keep the starting temperatures and room conditions alike."""

QUESTION = "A printer needs 46 sheets for a booklet. It has 43 sheets and receives 59 more. How many sheets will be left?"
ANSWER = """First add the sheets already in the tray to the number delivered:

43 + 59 = 102

Printing the booklet uses 46 sheets, so subtract those from the total:

102 - 46 = 56

The answer is 56."""


class LessonTests(unittest.TestCase):
    def test_intact_windows(self):
        pair = HEAT + "\r\n \r\n" + PANS
        passages = textbook(" Introduction:\n\n" + pair + "\n\n1. Preheat the pan:")
        self.assertIn(pair, [s for _, s in passages])
        self.assertTrue(all(s in (pair, HEAT, PANS) for _, s in passages))

    def test_boundary(self):
        separate = textbook(HEAT + "\n\n1. Preheat the pan:\n\n" + PANS)
        self.assertCountEqual(separate, textbook(HEAT) + textbook(PANS))
        self.assertFalse(textbook("However, " + HEAT))
        self.assertFalse(textbook("In this course unit, " + HEAT))
        self.assertFalse(textbook(HEAT[:-1]))
        self.assertFalse(textbook(""))

    def test_rank_and_limit(self):
        passages = textbook("\n\n".join([HEAT, PANS] * 4))
        self.assertEqual(len(passages), 4)
        scores = [score for score, _ in passages]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(isinstance(score, int) for score in scores))

    def test_worked(self):
        [(score, text)] = worked(" " + QUESTION, ANSWER + "\n")
        self.assertIsInstance(score, int)
        self.assertEqual(text, QUESTION + "\n\n" + ANSWER)

    def test_explicit_rounding(self):
        answer = (
            "We divide the length of the rope by the number of equal cuts. "
            "This gives the length in meters of each piece.\n"
            "19 / 5 = 3.8\nRounded to the nearest whole number, the result is 4."
        )
        prompt = "Divide 19 meters of rope into 5 equal pieces. How long is each in whole meters?"
        self.assertTrue(worked(prompt, answer))
        self.assertFalse(worked(prompt, answer[:-2] + "3."))

    def test_bad_work(self):
        for answer in (
            "56",
            ANSWER.replace("= 102", "= 103"),
            ANSWER.replace("43 + 59", "43 / 0"),
            ANSWER.replace("= 56", "= (56"),
            ANSWER[:-3] + "57.",
            ANSWER + "\nSorry.",
            ANSWER + "\n102 - 46 =",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(worked(QUESTION, answer))
        self.assertFalse(worked("", ANSWER))
        self.assertFalse(worked(QUESTION, ""))
