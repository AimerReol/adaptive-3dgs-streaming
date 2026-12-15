# 自适应 3DGS 视频流传输

[English](../README.md) · [方法介绍](METHOD.md) · [数据格式](DATA.md) · [训练与评估](#训练与评估)

本项目研究如何根据用户视口、场景运动和可用带宽，为三维高斯视频的每个空间分块选择质量档位和传输方式。

服务器利用空间和时间特征预测显著性，将相邻区域合并为分块，并为每个分块生成五档质量。静态区域直接复用关键帧，运动相似的低动态区域可以共享形变场，高动态区域采用独立形变场。播放时，策略根据网络和缓冲状态决定向客户端传输编码参数还是已重建的高斯帧。

## 快速开始

在工程根目录执行以下命令。建议使用 Python 3.11 或 3.12，CPU 即可运行。

```bash
python -m pip install -e ".[train]"
```

将已有的[高斯帧序列](DATA.md#gaussian-sequences)放入 `data/frames/`，按 `frame_000.npz`、`frame_001.npz` 连续编号。每帧必须包含相同的高斯 ID，且行顺序一致。默认每组 30 帧，可通过 `--frames` 指定组长，输入帧数须为组长的整数倍。

```bash
python -m adaptive_3dgs encode --sequence data/frames --output runs/video
```

这条命令为各网格单元分配相同的优先级。编码结果保存在 `runs/video/`，包括分块清单、两种传输模式的载荷和各档的字节数与质量指标。要启用显著性预测，请按下节加载模型。

## 训练与评估

将配对的空间采样点和视口覆盖标签保存为 [`data/saliency.npz`](DATA.md#saliency-training-pairs)。先训练显著性网络，再用训练好的模型划分视频并拟合形变场。已有模型时可直接执行第二条命令。

```bash
python -m adaptive_3dgs train-saliency --data data/saliency.npz --output runs/saliency.pt
python -m adaptive_3dgs encode --sequence data/frames --saliency-checkpoint runs/saliency.pt --output runs/video
```

码率策略采用 FiLM 和 MAML，在 Std4G、Ext4G、Std5G 和 Ext5G 四种合成网络环境下训练。评估时，`--trace` 可指定自己的[带宽轨迹](DATA.md#bandwidth-traces)，也可使用编码阶段生成的合成轨迹。

```bash
python -m adaptive_3dgs train-meta --catalogs runs/video/catalogs --raw-qoe --output runs/policy.pt
python -m adaptive_3dgs evaluate-meta --catalogs runs/video/catalogs --checkpoint runs/policy.pt --trace runs/video/bandwidth.csv --repeat-trace --output runs/eval.json
```

评估结果保存在 `runs/eval.json`，包含每组帧的分块选择、视口质量和缓冲状态。需要先适应网络环境时，在评估命令中加入 `--adapt-steps 1 --support-trace data/support.csv`，为支持集和评估集分别指定不同的带宽轨迹。

## 理解结果

| 字段 | 含义 |
| --- | --- |
| `q_geo` | 按显著性和可见比例加权的分块渲染 PSNR |
| `q_render` | 联合视口 SSIM 结合显著性、可见比例、透明度和距离后的得分 |
| `qoe` | 视觉质量得分扣除卡顿时长和次数惩罚 |
| `reward` | QoE 再扣除相邻帧组间的质量变化惩罚 |
| `policy_reward` | 使用策略动态生成的权重计算的奖励 |
| `budget_feasible` | 本次选中的载荷是否满足预计字节预算 |

`--raw-qoe` 使用未归一化的质量总分，卡顿阈值为当前缓冲时长加一组帧的播放时长。默认训练配置会归一化质量分数，并在缓冲耗尽时开始计入卡顿。评估自动加载训练时的设置。

## 本机传输

在一个终端启动服务。

```bash
python -m adaptive_3dgs serve --directory runs/video
```

在另一个终端请求第一组视频帧的 L3 编码数据。若要使用策略给出的分块决策，将每个分块的[动作编号](METHOD.md#quality-levels-and-delivery)按顺序用逗号分隔，传给 `--actions`。

```bash
python -m adaptive_3dgs fetch --gof 0 --mode encoded --level 3 --output runs/client
```

客户端会校验每个文件的大小和 SHA-256，保存解码后的 `frame_*.npz` 和首帧预览 `preview.png`。

## 测试

运行 `python -m unittest discover -s tests -v` 执行单元测试。使用以下命令检查指定序列的编码、码率决策和不同传输模式的逐帧解码结果。

```bash
python scripts/validate.py --sequence data/frames --frames 30 --saliency-checkpoint runs/saliency.pt
```

将 `--saliency-checkpoint runs/saliency.pt` 换为 `--saliency-data data/saliency.npz`，可同时验证显著性网络训练。
