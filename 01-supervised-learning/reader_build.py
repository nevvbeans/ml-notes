"""把一个只用中央墨迹的分类函数做成独立的离线手写板。"""
import inspect
import json
from pathlib import Path
from textwrap import dedent

from digits import center_ink, fit, split_digits

HERE = Path(__file__).resolve().parent


def payload(predict=None):
    train, test, train_y, test_y = split_digits()
    centers = fit(train, train_y)
    source = (HERE / "digits.py").read_text(encoding="utf-8")
    prefix = source[:source.index("def predict(")]
    suffix = source[source.index("def main()"):]
    # 网页版保留训练集中每个类别的四格总和。测试图保留完整像素，供逐张检查。
    data = {
        "train": [[int(center_ink(im) * 4) for im in train[train_y == y]] for y in (0, 1)],
        "test": [[int(y), im.astype(int).ravel().tolist()] for im, y in zip(test, test_y)],
        "prefix": prefix, "suffix": suffix
    }
    if predict is not None:
        # 四个像素各取 0 到 16，故总和只有 0 到 64 共 65 种可能。
        # 在 Python 中算完每种输入，网页离线查表，支持自己的任意确定性规则。
        outputs = [predict(s / 4, *centers) for s in range(65)]
        if any(x not in (0, 1) for x in outputs):
            raise ValueError("predict 必须对每一个输入返回 0 或 1。请检查 return 那一行。")
        source = dedent(inspect.getsource(predict)).rstrip()
        data["model"] = {"table": list(map(int, outputs)), "source": source}
    return data


def build(predict=None, dest=None):
    data = payload(predict)
    template = (HERE / "reader.template.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    page = template.replace("@@LESSON_DATA@@", encoded)
    name = "my-reader.html" if predict is not None else "reader.html"
    path = Path(dest) if dest else HERE / "build" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    if predict is not None:
        table = data["model"]["table"]
        results = [table[sum(pixels[i] for i in (27, 28, 35, 36))] == y for y, pixels in data["test"]]
        baseline = sum(y == 0 for y, _ in data["test"])
        print(f"全猜 0 答对 {baseline}/100。这版答对 {sum(results)}/100，变化 {sum(results)-baseline:+d} 张。")
        print("错图编号", [i for i, ok in enumerate(results) if not ok])
    print("用浏览器打开", path.resolve().as_uri())
    return path


if __name__ == "__main__":
    build()
