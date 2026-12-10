<div align="center">

# 2026 Campus MCM · Problem B

**🏆 University-wide First Prize**

**Molecular similarity graph · Activity cliffs · Candidate selection**

A three-part Python workflow for analysing the competition dataset of molecular descriptors, bioactivity scores, and k-nearest-neighbour edges.

**English** · [简体中文](./README.zh-CN.md)

</div>

[Workflows](#workflow) · [Run the pipeline](#quick-start) · [View selected candidates](./2026校赛数模B/problem_3/outputs/02_selected_8_molecules.csv)

<a id="workflow"></a>
## Workflow

| Problem | What the code does | Saved results |
| --- | --- | --- |
| 1 | Clusters the two-dimensional embedding with DBSCAN, summarises regions, and identifies representatives. | [Problem 1 outputs](./2026校赛数模B/problem_1/outputs/) |
| 2 | Uses neighbourhood edges to quantify activity cliffs, local sensitivity, and regional stability. | [Problem 2 outputs](./2026校赛数模B/problem_2/outputs/) |
| 3 | Uses a greedy rule to pick eight candidates based on activity, sensitivity, diversity, and region coverage. | [Problem 3 outputs](./2026校赛数模B/problem_3/outputs/) |

<a id="quick-start"></a>
## Run the analysis

Set up a Python environment with the packages in [`requirements.txt`](./2026校赛数模B/requirements.txt). Run the three problems in order with the supplied driver. Each step writes CSV files to its own `outputs/` folder.

```bash
cd '2026校赛数模B'
python3 -m pip install -r requirements.txt
python3 run_all.py
```

The two input CSV files are under [data/](./2026校赛数模B/data/). [scripts/](./2026校赛数模B/scripts/) contains separate result exports and plotting utilities.
