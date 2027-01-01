"""猜拳 v0.1 · 用你的上一手 x，预测你这一手 y。直接运行，无需安装依赖。"""
from random import choice

HANDS = ("石头", "剪刀", "布")
COUNTER = {"石头": "布", "剪刀": "石头", "布": "剪刀"}


def new_model():
    # 每一行是上一手，每一列是接下来实际出的手。开局还没见过任何样本。
    return {x: {y: 0 for y in HANDS} for x in HANDS}


def predict(model, x):
    """只查过去的记录。选次数最多的手，没记录或并列时随机打破平局。"""
    if x is None:
        return choice(HANDS)
    row = model[x]
    most = max(row.values())
    return choice([hand for hand in HANDS if row[hand] == most])


def learn(model, x, y):
    """揭晓后才训练。哪怕电脑输了，正确标签也是你实际出的手。"""
    model[x][y] += 1


def play():
    model = new_model()
    x = None
    rounds = hits = 0
    print("猜拳 · 监督学习  |  1 石头   2 剪刀   3 布   q 退出")
    while True:
        guess = predict(model, x)     # ① 先预测，电脑在你出拳前就锁定选择
        computer = COUNTER[guess]     # ② 按固定规则克制预测的手势
        try:
            key = input(f"第 {rounds + 1} 局 · 电脑已锁定，请出拳 > ").strip().lower()
            while key not in ("1", "2", "3", "q"):
                key = input("请输入 1、2、3 或 q > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if key == "q":
            return
        y = HANDS[int(key) - 1]       # ③ 现在才知道真实标签
        rounds += 1
        if computer == y:
            result = "平局"
        elif COUNTER[computer] == y:
            result = "你赢了"
        else:
            result = "电脑赢了"
        print(f"电脑猜你出{guess}，所以出{computer}。你出{y}，{result}。")
        if x is None:
            print("第一局随机猜。记住这一手，下一局就能凑成第一条样本。")
        else:
            hits += int(guess == y)
            learn(model, x, y)        # ④ 用 (上一手, 这一手) 训练，再开始下一局
            print(f"样本 {rounds - 1} · 特征 x = {x} → 标签 y = {y}")
            print(f"{x}之后的次数 {model[x]}  |  从第 2 局起猜中 {hits}/{rounds - 1}")
        x = y


if __name__ == "__main__":
    play()
