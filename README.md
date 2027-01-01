# 机器学习笔记

[课程地图](https://nevvbeans.github.io/ml/) · [亲手做识别器](https://nevvbeans.github.io/ml/01/reader.html) · [试试订单实验](https://nevvbeans.github.io/ml/01/#orders) · [用 Colab 改 Python](https://colab.research.google.com/github/nevvbeans/ml-notes/blob/main/01-supervised-learning/lesson.ipynb)

**第一课学监督学习。** 旧订单有配送距离，也有实际用时。新订单刚刚下单，只知道距离。能从旧订单学到什么，帮忙估计下一单要多久？

![监督学习借助标签做分类或回归，无监督学习从无标签的数据找结构，强化学习从行动反馈学策略](figures/map.svg)

这是按学习时能得到的线索画的一张简图。先学监督学习，容易检查每一步。神经网络是一种模型，能用在多种学习方式里。

## 01　监督学习 · 猜拳和手写数字识别

**作品 01 · 会学习的猜拳对手**　[rps.py](01-supervised-learning/rps.py) 从你相邻的两次出拳中学习。可以[自动回放六局](01-supervised-learning/README.md)，看看电脑从哪一局开始能猜中，又在哪一局被骗。只需要 Python 标准库。

**配套练习 · 手写数字识别器**　在[手写板](https://nevvbeans.github.io/ml/01/reader.html)补一句比较条件，试跑 100 张图，亲手写一下 0 和 1。最后保存能离线打开的 `my-reader.html` 和能继续修改的 `my_reader.py`。也可以直接在[本机的 Python 练习](01-supervised-learning/make_reader.py)里改一行，生成网页。

[概念笔记](01-supervised-learning/) · [两种预测的源码](01-supervised-learning/orders.py) · [手写数字的源码](01-supervised-learning/digits.py)

| 已经知道什么 | 要预测什么 | 任务 |
| --- | --- | --- |
| 上一局的出拳 | 下一手是石头、剪刀还是布 | 三分类 |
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

## 接下来要做的作品

| 课 | 概念 | 可以保存或演示的成果 |
| --- | --- | --- |
| 02 | 最近邻 | 支持 0–9 的识别器 |
| 03 | 模型评估 | 一份用错图和混淆矩阵解释误判的报告 |
| 04 | 线性回归 | 输入距离就能给出分钟数的外卖用时估算器 |
| 05 | 梯度下降 | 两种学习率的误差曲线对比图 |
| 06 | 神经网络 | 一个小型识别网络和一张对比最近邻的成绩表 |
| 07 | 强化学习 | 送货机器人和两条路线的回放 |
| 08 | 游戏智能体 | 一张自制寻路关卡和两种策略的通关记录 |

目前第 01 课已开放。后续课程列出计划作品。个人进度由学习者自己记录。

## 数据与阅读

订单由教学示例构造。数字来自 E. Alpaydin 和 C. Kaynak（1998）的 [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，UCI，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。通过 [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 选取 0、1，重新划分、提取特征和绘图。

[Google 机器学习简介](https://developers.google.com/machine-learning/intro-to-ml/what-is-ml?hl=zh-cn) · [监督学习的基本概念](https://developers.google.com/machine-learning/intro-to-ml/supervised?hl=zh-cn)
