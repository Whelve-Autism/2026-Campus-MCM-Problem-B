<div align="center">

# 2026 年校赛数学建模 · B 题

**🏆 全校一等奖**

**分子相似图 · 活性悬崖 · 候选筛选**

用 Python 分三个步骤处理赛题给出的分子描述符、生物活性得分和 K 近邻图。

[English](./README.md) · **简体中文**

</div>

[题目流程](#workflow) · [运行流程](#quick-start) · [查看筛选结果](./2026校赛数模B/problem_3/outputs/02_selected_8_molecules.csv)

<a id="workflow"></a>
## 题目流程

| 题目 | 代码实现 | 已保存结果 |
| --- | --- | --- |
| 问题一 | 对二维嵌入做 DBSCAN 聚类，汇总各区域并选出代表分子。 | [问题一输出](./2026校赛数模B/problem_1/outputs/) |
| 问题二 | 根据近邻边计算活性悬崖、局部敏感度和区域稳定性。 | [问题二输出](./2026校赛数模B/problem_2/outputs/) |
| 问题三 | 综合活性、敏感度、多样性和区域覆盖，用贪心规则选出八个候选分子。 | [问题三输出](./2026校赛数模B/problem_3/outputs/) |

<a id="quick-start"></a>
## 运行分析

在 Python 环境中安装 [`requirements.txt`](./2026校赛数模B/requirements.txt) 列出的依赖，再用入口脚本按顺序运行三道题。每一步的 CSV 保存至各自的 `outputs/` 目录。

```bash
cd '2026校赛数模B'
python3 -m pip install -r requirements.txt
python3 run_all.py
```

两份输入 CSV 放在 [data/](./2026校赛数模B/data/)，另有结果导出和绘图工具放在 [scripts/](./2026校赛数模B/scripts/)。
