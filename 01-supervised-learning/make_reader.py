"""第一课作品 · 只改 predict 的最后一行，再运行 python make_reader.py。"""

from reader_build import build


def predict(ink, avg_zero, avg_one):
    # ink 是新图中央四格的平均值。d0 和 d1 分别是它离两类代表值的距离。
    d0 = abs(ink - avg_zero)
    d1 = abs(ink - avg_one)
    # 把下一行改成 return 0 if 条件 else 1。哪个距离更小时应该选 0？
    return 0


if __name__ == "__main__":
    build(predict)
