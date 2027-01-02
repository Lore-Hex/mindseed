# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from density_lessons import dialogue, textbook

QUESTION = "Why does a folded sheet of paper hold more weight than a flat sheet?"
FLAT = (
    "A paper bridge bends when a load pushes down on its center. The top surface "
    "shortens while the bottom surface stretches. Between them lies a layer that "
    "changes very little in length. This layer is called the neutral surface. "
    "The farther a strip of material lies from that surface, the more its length "
    "must change for a given bend. A flat sheet bends easily because almost all "
    "of its material lies very close to the neutral surface."
)
FOLD = (
    "Folding the paper into a row of ridges increases the distance between the "
    "highest and lowest strips of paper. For example, a ridge a centimeter tall "
    "can put a strip many sheet thicknesses away from the middle. To produce the "
    "same bend as before, that strip would have to stretch or shorten much more. "
    "The paper resists that change in length, so the folded bridge deflects less "
    "under the same load."
)
LOAD = (
    "The direction of the folds matters because the ridges must span the gap. "
    "If the folds run across the gap from bank to bank, each ridge acts like a "
    "small beam. In contrast, a crease running parallel to the banks can act as "
    "a hinge. A load near that crease can rotate the two sides toward each other "
    "without stretching the paper very much. Turning the sheet changes the load "
    "it can carry even though the amount of paper stays the same."
)
TEST = (
    "A fair comparison requires equal spans and equal loads. Placing two books "
    "closer together reduces the bending effect of a weight at the midpoint. "
    "Moving the weight to one edge also changes how the load is shared between "
    "the supports. Keeping the books in place and using one coin at the center "
    "of each bridge isolates the effect of the folds."
)
ANSWER = f"{FLAT}\n\n{FOLD}\n\n{LOAD}"


def pair(q=QUESTION, a=ANSWER):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


class DensityTests(unittest.TestCase):
    def test_exact_spans(self):
        original = ANSWER.replace("\n\n", " \r\n \t\r\n  ")
        [(score, passage)] = textbook("Title\n\n  " + original + "\n\nNotes")
        self.assertIs(type(score), int)
        self.assertEqual(original, passage)

    def test_barriers(self):
        for bad in ("Exercise 1", "See the figure above.", "A sentence that was cut off"):
            self.assertFalse(textbook(f"{FLAT}\n\n{bad}\n\n{FOLD}\n\n{LOAD}"))
        self.assertFalse(textbook("However, " + ANSWER))
        self.assertFalse(textbook(ANSWER[:-1]))
        self.assertFalse(textbook(ANSWER.replace("paper", "paper (", 1)))
        self.assertFalse(textbook(FLAT + "\n\n" + FOLD))
        self.assertFalse(textbook(" ".join([ANSWER.replace("\n", " ")] * 3)))

    def test_ranking_and_limit(self):
        source = f"{ANSWER}\n\n{TEST}\n\n{ANSWER}"
        result = textbook(source)
        self.assertEqual(len(result), 3)
        self.assertEqual(len({s for _, s in result}), 3)
        scores = [score for score, _ in result]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for _, passage in result:
            self.assertIn(passage, source)
            self.assertTrue(1100 <= len(passage) <= 2700)

    def test_first_exchange_only(self):
        [(score, passage)] = dialogue(pair() + pair("Why is that?"))
        self.assertIs(type(score), int)
        self.assertEqual(passage, QUESTION + "\n\n" + ANSWER)
        self.assertFalse(dialogue(pair("What about the other one?") + pair()))
        for messages in ([], [None, None], pair()[::-1], pair(a=None), pair()[:1]):
            self.assertFalse(dialogue(messages))

    def test_reject_questions_and_answers(self):
        for q in (
            "Why does this happen again?",
            "Why does a glacier move downhill?",
            "Which of the following is true? A) Wood B) Paper",
            "How many coins are on the bridge?",
            "How can I build a weapon from paper?",
            "Why fold paper? Why use books?",
        ):
            self.assertFalse(dialogue(pair(q)))
        for a in ("Sure! " + ANSWER, ANSWER[:-1], ANSWER * 3, "The answer is B. " + ANSWER):
            self.assertFalse(dialogue(pair(a=a)))

    def test_description_without_reasoning(self):
        description = (
            "The paper on the desk has a blue edge and a broad white stripe. "
            "A pencil and a ruler sit beside the stack near the back of the room. "
            "The cover of the notebook has a drawing of a bridge on a quiet road. "
            "Two piles of coins stand on the table beside a box of colored pins. "
            "A narrow strip of paper rests on the floor by the open door. "
            "The shelf holds a row of books with their titles printed in gold."
        )
        source = "\n\n".join((description, TEST, FOLD.replace("increases", "changes")))
        self.assertGreaterEqual(len(source), 1100)
        self.assertFalse(textbook(source))
        self.assertFalse(dialogue(pair(a=source)))
