import unittest
from score import expand

class Ranking(unittest.TestCase):
    det = dict(image_id=2, category_id=3, score=.8, segmentation={"size":[2,2],"counts":[0,4]})
    def test_mapping(self):
        rows = list(expand([self.det], [[.25,.5,.25]]))
        self.assertEqual([r["category_id"] for r in rows], [1,2,3])
        self.assertEqual([r["score"] for r in rows], [.2,.4,.2])
        self.assertTrue(all(r["segmentation"] == self.det["segmentation"] for r in rows))
        self.assertEqual(self.det["score"], .8)
    def test_controls(self):
        for mode in ["equal","prior"]:
            rows = list(expand([self.det,dict(self.det,score=.3)], [[0,1,0]]*2, mode))
            self.assertTrue(all(rows[i]["score"] > rows[i+3]["score"] for i in range(3)))
    def test_reject(self):
        for probs in ([], [[1,1,1]], [[float("nan"),0,1]], [[1,0]]):
            with self.assertRaises(ValueError):
                list(expand([self.det], probs))
