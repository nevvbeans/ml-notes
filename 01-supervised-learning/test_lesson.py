"""在本目录运行 python -m unittest -v。"""
import unittest

import numpy as np

import digits
import orders
import make_reader
import reader_build


class OrdersTest(unittest.TestCase):
    def test_predictions(self):
        model = orders.fit(orders.history)
        self.assertEqual(orders.predict(model, 1), ("准时", 9))
        self.assertEqual(orders.predict(model, 3), ("准时", 16))
        self.assertEqual(orders.predict(model, 5), ("超时", 23))
        with self.assertRaises(ValueError):
            orders.predict(model, 4)

    def test_change_one_label(self):
        model = orders.fit({3: [12, 15, 22]})
        self.assertEqual(orders.predict(model, 3), ("准时", 49 / 3))
        model = orders.fit({3: [12, 18, 22]})
        self.assertEqual(orders.predict(model, 3), ("超时", 52 / 3))


class DigitsTest(unittest.TestCase):
    def test_train_and_score(self):
        train, test, train_y, test_y = digits.split_digits()
        self.assertEqual((len(train), len(test)), (260, 100))
        centers = digits.fit(train, train_y)
        np.testing.assert_allclose(centers, (0.72, 13.56), atol=0.005)
        pred = np.array([digits.predict(digits.center_ink(im), *centers) for im in test])
        self.assertEqual(np.count_nonzero(test_y == 0), 49)
        self.assertEqual(np.count_nonzero(pred != test_y), 5)
        self.assertTrue((test_y[pred != test_y] == 1).all())
        self.assertEqual((digits.center_ink(test[8]), pred[8], test_y[8]), (4.5, 0, 1))

    def test_labels_matter(self):
        train, _, y, _ = digits.split_digits()
        self.assertEqual(digits.fit(train, 1 - y), digits.fit(train, y)[::-1])


class ReaderTest(unittest.TestCase):
    @staticmethod
    def score(data):
        table = data["model"]["table"]
        return sum(table[sum(pix[i] for i in (27, 28, 35, 36))] == label
                   for label, pix in data["test"])

    def test_workshop_does_not_ship_a_solution_or_personal_data(self):
        data = reader_build.payload()
        self.assertEqual(set(data), {"train", "test", "prefix", "suffix"})
        self.assertEqual(sum(map(len, data["train"])), 260)
        self.assertEqual(len(data["test"]), 100)
        self.assertNotIn("def predict(", data["prefix"] + data["suffix"])

    def test_full_range_and_scores(self):
        model = reader_build.payload(digits.predict)
        self.assertEqual(len(model["model"]["table"]), 65)
        self.assertEqual(self.score(model), 95)
        # The exercise file belongs to the learner. Test its output range
        # without requiring that the learner leave the initial rule intact.
        trial = reader_build.payload(make_reader.predict)
        self.assertTrue(set(trial["model"]["table"]) <= {0, 1})
        self.assertEqual(self.score(reader_build.payload(always_zero)), 49)

    def test_wrong_return_value(self):
        with self.assertRaises(ValueError):
            reader_build.payload(lambda *args: 2)


def always_zero(ink, avg_zero, avg_one):
    return 0


if __name__ == "__main__":
    unittest.main()
