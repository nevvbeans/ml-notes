"""python -m unittest discover -s 01-supervised-learning -p test_rps.py"""
from io import StringIO
import unittest
from unittest.mock import patch

import rps


class RpsTest(unittest.TestCase):
    def test_all_nine_pairs(self):
        for x in rps.HANDS:
            for y in rps.HANDS:
                model = rps.new_model()
                rps.learn(model, x, y)
                self.assertEqual(rps.predict(model, x), y)
                self.assertEqual(sum(sum(row.values()) for row in model.values()), 1)

    def test_ties_and_changing_habits(self):
        model = rps.new_model()
        with patch("rps.choice", side_effect=lambda hands: hands[0]) as pick:
            rps.predict(model, "布")
            self.assertEqual(set(pick.call_args.args[0]), set(rps.HANDS))
            for y in ("剪刀", "布"):
                rps.learn(model, "石头", y)
            rps.predict(model, "石头")
            self.assertEqual(set(pick.call_args.args[0]), {"剪刀", "布"})
            rps.learn(model, "石头", "布")
            self.assertEqual(rps.predict(model, "石头"), "布")

    def test_predict_then_reveal_then_learn(self):
        events = []

        def choose(hands):
            events.append("锁定")
            return hands[0]

        keys = iter(["误按", "1", "1", "1", "2", "q"])

        def respond(prompt):
            events.append("输入")
            return next(keys)

        with patch("rps.choice", choose), patch("builtins.input", respond), patch("sys.stdout", new_callable=StringIO) as stream:
            rps.play()
        self.assertEqual(events, ["锁定", "输入", "输入"] + ["锁定", "输入"] * 4)
        output = stream.getvalue()
        self.assertEqual(output.count("特征 x"), 3)
        self.assertIn("电脑猜你出石头，所以出布。你出剪刀，你赢了", output)
        self.assertIn("样本 3 · 特征 x = 石头 → 标签 y = 剪刀", output)
        self.assertIn("{'石头': 2, '剪刀': 1, '布': 0}", output)


if __name__ == "__main__":
    unittest.main()
