# 研究交接 · 第 34 轮结束

**要解决的问题**　为什么同一 Qwen2.5-1.5B-Instruct 在 GSM8K 上先做 SFT 再做 GRPO，反而输给直接 GRPO？目标是用可证伪的观察找到能覆盖真实错误的简单机制。至今没有证据证明单一根因，也没有验证能追平直接 GRPO 的新训练方案。

本分支保留原始项目和后续研究。冻结基线为 [aad67403](https://github.com/hennyi-yin/llm-reasoning-grpo/commit/aad67403dd34bfbb892f15fac7f03495c880af88)。[课程项目说明](README.md)和[原结果](RESULTS.md)仍适用于该版本。最新判断以本页和第 34 轮为准。旧文档中的待办、预算、机器和路径只描述当时情况。

## 给下一个模型的第一条指令

> 先读本页、第 33 和 34 轮，以及 33 个真实题失败案例。运行 python3 research/verify.py。先用已有轨迹做对称、盲化的错误审查，再决定是否值得新实验。回复使用中文。推理和训练使用 GCP，离线统计可在本地做。没有正在等待续跑的训练。不要把旧预算或临时网络授权当成新的批准。保持原评测协议和已发布历史不变。

## 先看这四个数

|阶段|代码里的常用名|GSM8K test 严格正确 / 1319|
|---|---|---:|
|Instruct 起点|base|910，68.99%|
|SFT 436|sft / archive_sft|787，59.67%|
|直接 GRPO 400|ablation / direct|981，74.37%|
|SFT 436 → GRPO 600|grpo / old / staged|843，63.91%|

直接独对 248，两阶段独对 110，净差 138 题。**差距在 SFT 后已经出现**。两条 GRPO 路线的开发集选步和起点不同，单条训练轨迹不能隔离 SFT 因果效应。补判明确结尾后基座升至 977，另三组不变，见[四阶段复核](research/studies/opening23/synthesis.md)。严格评分保持最后一个 boxed 数值，避免用事后提取规则选择赢家。

## 哪些路线已经试过

|材料|可用于下一步的结论|
|---|---|
|[初筛](research/probe/REPORT.md) · [小试](research/pilot/REPORT.md) · [跨模型组合](research/confirm/REPORT.md) · [第二阶段](research/confirm/PHASE2.md)|独立数据集、生成长度、交叉加载、提示和选择器的历史对照。|
|[19 设计](research/goal/README.md) · [20–21 复评](research/studies/launch19/results-20-21.md)|复述目标后接 GRPO 为 844，对照 826 和 989。仅数字监督为 0，生成长度中位数到 1024 上限。该轮发生中断后独立复评，无从推断算术能力归零。|
|[22 采样覆盖](research/studies/coverage/report.md) · [23 开头掩码](research/studies/opening23/report.md)|有些错题仍能采到正确答案。遮掉开头八个 token 的监督后为 841，对照 847 和 982。开头干预的改善未转成训练收益。|
|[24 对象互换](research/studies/mechanism/report.md) · [25 中间量](research/studies/mechanism/report25.md) · [26 干扰](research/studies/mechanism/report26.md) · [文献](research/studies/mechanism/literature26.md) · [27 目标](research/studies/mechanism/report27.md)|存在干扰和对象错误，补充中间信息或提示目标没有稳定追回原题差距。|
|[28 首错](research/studies/mechanism/report28.md) · [29 总量](research/studies/mechanism/report29.md) · [30 运算](research/studies/mechanism/report30.md)|注意范围、总量和每份量混淆。单步换运算的差距小。第 29 轮部分回传，缺失不能计错。|
|[31 改错](research/studies/mechanism/report31.md) · [官方复核](research/studies/mechanism/official31.md) · [32 回放](research/studies/mechanism/report32.md) · [组合](research/studies/mechanism/results32.md)|248 个直接独对中只有 34 个两阶段文本出现过金标数字。单独做对双段文字题的只有 4/13。第 32 轮基座缺补充题。|
|[33 角色绑定](research/studies/mechanism/results33.md) · [34 同题五问](research/studies/mechanism/results34.md)|第 33 轮单项题多余加减 247 对 45，第 34 轮严格证据为 222 对 230。不能把前者当作通用解释。|

复评列依次为新方案、原两阶段和直接路线。几轮用了相同测试题，不能作为独立数据池。第 21 轮另见[实际数字标签实现](research/cloud/digits21/goal/train_goal.py)，第 23 轮见[实际掩码实现](research/cloud/opening23b/train_opening.py)。训练到 600 步与选择哪个检查点评测是两回事。

## 最值得追踪的观察

把被问对象移到第二句，同样 288 对题中，基座净少答对 6，纯 SFT 净多 87，直接 GRPO 净多 21，两阶段净多 91。后两者相差 24.31 个百分点，按 24 个来源成组重采样的 95% 区间为 [2.43,48.26]。目标所在位置与到问句的距离一起改变，且这批是训练题改写，不能外推到官方总差距。选择单项与合并两项的主判据未通过。

[第 34 轮真实题表](research/studies/mechanism/official34.csv)筛出 213 道最后合并两个参考结果的题。直接独对 33，反向 21。33 题里 32 条两阶段正文没有写齐两个参考数字，但答对也可能省略中间值。[33 条观察](research/studies/mechanism/notes34.csv)里第 801 题漏乘班级数，第 1067 题单位不同，第 843 题列式对却算错。不能混在一起计算机制占比。

## 第 35 轮建议，尚未执行

1. 用 [正向](research/studies/mechanism/view34.py) 和 [反向](research/studies/mechanism/reverse34.py) 的取数逻辑，先打乱两边轨迹、隐藏模型标签。标注第一次错误的操作数、单位、对象、范围，单列等价解法、题意歧义及算术错误。已看过的 213 题只供探索。
2. 在独立真实题上预先标注数量范围，固定数字和运算难度。交叉控制目标在前后、距离、每组与全体、每打与每个、原集合与剩余集合，加入裸算式和等长无信息提示。先检查是否有自然覆盖，再测干预是否能改变输出。
3. 主要看两阶段相对直接路线的配对净改善和两阶段绝对改善。按来源聚类，报告两边独对、损失及救回、原题和改写分层。先锁定排除规则和成功阈值。若差异仅在模板出现，限定结论；不要直接改训练目标。

## 取回材料

[复核和恢复说明](research/README.md) · [原始模型发布包](https://github.com/hennyi-yin/llm-reasoning-grpo/releases/tag/v1.0.0) · [后续模型与证据](https://github.com/hennyi-yin/llm-reasoning-grpo/releases/tag/research-handoff-r34)

第 34 轮 GPU、磁盘和临时网络已删除。第 20、21、23 轮另保留 GCP 存档快照，仍可能产生存储费。迁移没有删除云端原件。仓库不含账号、凭据、审批对话或个人工作日志。
