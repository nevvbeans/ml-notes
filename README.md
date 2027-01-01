# 机器学习笔记

[课程地图](https://nevvbeans.github.io/ml/) · [第 01 课 · 在线实验](https://nevvbeans.github.io/ml/01/#orders) · [用 Colab 改 Python](https://colab.research.google.com/github/nevvbeans/ml-notes/blob/main/01-supervised-learning/lesson.ipynb)

**第一课学监督学习。** 旧订单有配送距离，也有实际用时。新订单刚刚下单，只知道距离。能从旧订单学到什么，帮忙估计下一单要多久？

![监督学习借助标签做分类或回归，无监督学习从无标签的数据找结构，强化学习从行动反馈学策略](figures/map.svg)

这是按学习时能得到的线索画的一张简图。先学监督学习，容易检查每一步。神经网络是一种模型，能用在多种学习方式里。

## 01　监督学习 · 从带答案的例子做预测

[概念笔记](01-supervised-learning/) · [两种预测的源码](01-supervised-learning/orders.py) · [手写数字的源码](01-supervised-learning/digits.py)

| 已经知道什么 | 要预测什么 | 任务 |
| --- | --- | --- |
| 新订单的配送距离 | 会准时还是超时 | 分类，选类别 |
| 同一笔订单的配送距离 | 要送多少分钟 | 回归，估数量 |
| 一张手写数字图 | 写的是 0 还是 1 | 图片分类，0 和 1 是类别名 |

**先跑最小实验。** 下载仓库后，在仓库根目录运行下面的命令。第一个实验只用 Python 标准库。

```sh
python 01-supervised-learning/orders.py
```

3 公里的三笔旧订单用了 12、14、22 分钟。多数在 15 分钟内送到，平均却要 16 分钟。打开 `orders.py`，把 14 改成 15，再改成 18。每次运行前猜一猜，两个预测会一起变吗？

**再用真实图片试一次。** 建议在独立 Python 环境中运行。包含图示的 [Notebook](01-supervised-learning/lesson.ipynb) 也能在 Colab 中逐格运行，无需上传数据。

```sh
python -m pip install -r requirements.txt
python 01-supervised-learning/digits.py
python -m unittest discover -s 01-supervised-learning -v
```

在这次固定划分中，全猜 0 答对 49/100，看中央四格答对 95/100。脚本会画出五张错图。测试使用 Python 3.13 和 scikit-learn 1.8。

## 接下来

- **02–03　分类与评估**　把范围扩到 0–9，比较整张图，再统计容易认错的数字。
- **04–06　模型训练**　回到配送时间，用直线预测没见过的距离，再看梯度下降和神经网络。
- **07–08　强化学习**　给机器人动作和奖励，观察它怎样选择路线。

只有第 01 课已提供实验。每课的 Markdown 记录概念、代码、结果和一个可修改的问题。完成情况由学习者自己记录。

## 数据与阅读

订单由教学示例构造。数字来自 E. Alpaydin 和 C. Kaynak（1998）的 [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，UCI，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。通过 [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 选取 0、1，重新划分、提取特征和绘图。

[Google 机器学习简介](https://developers.google.com/machine-learning/intro-to-ml/what-is-ml?hl=zh-cn) · [监督学习的基本概念](https://developers.google.com/machine-learning/intro-to-ml/supervised?hl=zh-cn)
