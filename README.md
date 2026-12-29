# XAI 新项目：轨迹邻域边界解释

工作标题：Where the Trajectory Flips: Neighborhood Boundary Explanations for LLM Agent Failures

## 一句话

给定一条失败的 agent trajectory，生成邻域轨迹（改工具参数、换 observation、删一步），
在环境里 replay，找到最小的、能把失败翻成成功的编辑。那一步、那个参数、那个翻转点，就是解释。

## 为什么是这个

- 接他 PhD 的 generated neighborhood + verbatim boundary identification（CD-MAKE 2021，Zeng et al.），
  从静态分类搬到 agent 轨迹。
- 接现在 Meta agent safeguards 的工作：失败定位和最小修复正是 oversight 需要的。
- 领域风向已验证：Chaduvula et al. 2026（attribution 定位不了轨迹失败）、
  CHIVE 2026（反事实实验验证解释）、AXIS AAMAS 2026（反事实模拟解释多 agent）。

## 实验计划

### Pilot 0（已跑，2026-12-28）
合成环境，6 步轨迹，植入一个决定成败的临界步和阈值，300 条失败轨迹。
邻域扫描加 replay 验证，定位准确率 1.00，random 0.19，last step 0.15，
most extreme 0.09；边界误差均值 0.026；每条解释平均 132 次 replay。
教训：先粗筛再重复验证，比每个候选都重复 5 次省约 4 倍 replay。
注意：这是管线 sanity check，不是论文结果，植入结构太干净所以满分。

### Pilot 1（进行中，2026-12-28 定 tau-bench）
注意：原 tau-bench 仓库任务已过时，改用 tau2-bench 仓库最新版（tau3，commit 9daa383，
2026-12-18），vendor/tau2-bench，venv 在 .venv（proxy 环境变量要 unset 才能 import）。
- Pilot 1a（无 LLM，已跑四版）：gold 轨迹注入一步参数错误，邻域编辑 replay
  找翻转步，DB hash 判分。代码 experiments/pilot_tau2.py。
  v1 定位 16%（候选只按格式排）；v2 16%（observation 是 pydantic 对象没解析，
  正确值不在池里）；v3 61.5%（解析加轮转截断）；v4 80.8%（候选来源扩到
  observation、用户指令 token、schema 先验、只读 lookup 工具），random 基线 29%，
  平均每条解释 135 次编辑 replay。剩余失败全是正确值在池里但排名太低
  （state/city 来自用户指令、new_item_ids 排名 12 到 51）。
  结果文件 experiments/pilot_tau2_results_v1 到 v3.json 和 pilot_tau2_results.json（v4）。
  注意：注入失败不是自然失败，数字只证明管线和候选生成方向。
- Pilot 1b（待模型）：真实 LLM agent 收自然失败轨迹。机器上无 API key，
  需他定模型和 key，或开源模型本地跑（7GB 内存，只能小模型）。
GitHub：RamboRick 已授权 Muse 连接，repo 选择待他完成，之后代码推 private repo。

### 正式实验
- 指标：失败定位准确率、边界误差、编辑最小性、replay 成本、
  counterfactual simulatability（解释能不能预测 held out 编辑的结果，借 CHIVE 口径）。
- Ablation：编辑算子种类、邻域大小、粗筛策略、模型大小。
- 对比：attribution、trace rubric、LLM judge、AXIS 式模拟解释。

## 待定

- Benchmark 选型和模型选型（开源模型本地跑还是 API）。
- 目标会议和截稿（等 pilot 1 有数再定，不先承诺）。
- 作者名单（新项目默认他一人，co-author 后议）。

## 文件

- paper/main.tex：论文骨架，related work 已写第一版。
- paper/references.bib：8 条已核实引用。
- experiments/pilot_synthetic.py：pilot 0 代码和结果 json。

## Framework API

The method is packaged as the `tnb` framework. Plug in any environment
that can replay a trajectory and label the outcome:

```python
from tnb import Explainer, Step

class MyEnv:
    def replay(self, actions):   # actions: list of (tool, arguments)
        ...                      # return True when the run succeeds
    def lookup(self, identifier):  # optional, read only
        ...

packet = Explainer(MyEnv()).explain(failed_steps, instruction)
print(packet.summary())
```

Modules: `CandidateGenerator`, `EditScheduler`, `ReplayEngine`,
`Explainer`. Runnable example: `examples/quickstart.py`.
