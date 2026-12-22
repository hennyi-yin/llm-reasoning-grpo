# 后续研究材料与恢复

先读[交接说明](../HANDOFF.md)。这里的文件是实验时的代码和证据快照。各轮脚本有各自的工作目录、版本和数据依赖。不要在本机直接运行历史 GPU 启动脚本。离线核验不需要登录 GCP，也不会创建资源。

## 只看结果

在仓库根目录用 Python 3.10 或更高版本运行。

```bash
python3 research/verify.py
```

这一步检查正式测试的四组汇总、真实题子集及第 33、34 轮场景表。逐题分析见 [studies/mechanism](studies/mechanism)。第 31 轮的官方复核使用 [probe/test.json](probe/test.json) 和冻结基线里的原始 Git 对象。第 34 轮统计只需标准库。

```bash
cd research/studies/mechanism
python3 official34.py
python3 view34.py 0 5
python3 reverse34.py
```

历史脚本会重写一些相对路径的结果文件。建议在单独工作副本中运行。

## 恢复全部证据

从 [research-handoff-r34](https://github.com/hennyi-yin/llm-reasoning-grpo/releases/tag/research-handoff-r34) 下载。下面示例从仓库根目录执行，使用 GitHub CLI。也可手动下载到同一文件夹。为避免覆盖已有研究数据，输出目录必须不存在。全量恢复建议留出 7 GB 空间，使用 Linux 或 WSL 本地文件系统。

```bash
mkdir -p ../grpo-downloads
gh release download research-handoff-r34 -R hennyi-yin/llm-reasoning-grpo -D ../grpo-downloads -p evidence.tar.gz
python3 research/verify.py --restore ../grpo-downloads ../grpo-evidence
```

如果还要恢复全部 LoRA，再下载 13 个分片及模型许可，使用另一个新目录。分片属于同一条 gzip 流，脚本依文件名顺序拼接。它会校验[下载件](assets.sha256)、[证据成员](evidence.sha256)、[适配器](adapters.sha256)和三个训练目录的原始 checksums。每轮省去 14 个空 active.lock 文件。读档后可在工作副本做重判，不必重复生成。

```bash
gh release download research-handoff-r34 -R hennyi-yin/llm-reasoning-grpo -D ../grpo-downloads -p 'adapters.tar.gz.part*' -p UPSTREAM_MODEL_LICENSE
python3 research/verify.py --restore ../grpo-downloads ../grpo-full --weights
```

第 33、34 轮重新打分示例，依赖 NumPy。先在新的恢复目录核验，再重跑，因为部分脚本会写文件。

```bash
for i in 33 34; do
  (cd "../grpo-evidence/probe$i" && python3 audit.py 4 && python3 "stats$i.py" 4 && python3 "proof$i.py" 4) || exit 1
done
(cd ../grpo-evidence/probe34 && python3 position34.py && python3 check34.py 4)
```

## 目录映射

- [pilot](pilot)、[probe](probe)、[confirm](confirm) 保存早期实验代码、原始生成、复核表、方案和报告。[goal](goal) 保存最初的监督目标方案。文档中的旧汇总包名称供溯源使用。
- [studies](studies) 对应旧工作区的研究子目录。[cloud](cloud) 保存云端脚本与关键输出，完整相对路径在恢复目录里。历史文档中的 ~/grpo1219 即恢复目录。第 31 轮是本地离线分析。第 24 轮的 tail.py 是函数内部的拼接片段，浏览版用 .fragment 标出。
- 训练材料路径为下表目录中的 evidence/goal/experiment。logs 内有训练指标，results 有开发集选择，followup 内有最终评测和原始生成，checkpoints 内有适配器配置与 trainer_state。另有早期中断回收目录 evidence 和 opening23。50 个路径对应 38 种不同权重内容，不代表 50 次独立训练。未包含优化器、随机数环境或整盘快照，不能保证逐步无损续训。
- probe24 到 probe34 的 data22 是沿用的文件夹名称。先查看每轮报告再解释分片。第 29 轮基座少 970 条，第 32 轮缺基座额外 192 条。模拟文件 scorestest.json 已排除。旧的绝对路径、项目和预算不能用作当前授权。少量原版参考记录中的个人主目录已替换为 /workspace，历史哈希可能随之变化，迁移版以本页清单为准。

|目录|训练目标|选中 SFT|选中 GRPO|
|---|---|---:|---:|
|[rerun20](cloud/rerun20)|复述目标|436|250|
|[digits21](cloud/digits21)|仅监督数字|436|50|
|[opening23b](cloud/opening23b)|跳过开头八个 token|436|450|

基座固定为 Qwen/Qwen2.5-1.5B-Instruct，revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306。先合并同一轮所选 SFT，再加载该轮 GRPO，不能把适配器配置里的旧绝对路径当作公共模型名。原始基线由 [v1.0.0](https://github.com/hennyi-yin/llm-reasoning-grpo/releases/tag/v1.0.0) 和[原说明](../docs/release_artifacts.md)恢复。训练环境参考[锁定依赖](../requirements-lock.txt)及各轮 run 脚本。部分脚本校验旧 HEAD，重建时用独立的基线检出目录，保留原校验。

## 数据和许可

原项目代码许可见 [LICENSE](../LICENSE)，Qwen 许可见 [licenses](../licenses/README.md)。[GSM8K](https://github.com/openai/grade-school-math) 的[许可](GSM8K-LICENSE)和 [SVAMP](confirm/SVAMP-LICENSE) 分别保留。GSM1k 的 1201 题去重样本见 confirm/fresh.json。第三方题库沿用各自条款。ASDiv 与 MathQA 使用以下已核对哈希的原始下载件重建，不另镜像整套第三方压缩包。仅在需要重新筛题时执行。

```bash
cd research/studies/mechanism
curl -fL https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/master/dataset/ASDiv.xml -o ASDiv.xml
curl -fL https://math-qa.github.io/math-QA/data/MathQA.zip -o MathQA.zip
echo 'ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929  ASDiv.xml' | sha256sum -c -
echo '7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a  MathQA.zip' | sha256sum -c -
```
