# GRU 与 BounceNet 接入评估

本次只做离线试跑，没有覆盖当前正式报告或修改线上默认模型。

## Badminton-hit-detection

来源：https://github.com/kwyoke/Badminton-hit-detection
提交：`7dad97e2da86332158319451ec5c2ab1a1f4a289`。

官方仓库包含 TensorFlow checkpoint `mm_weights/shuttlepose/150`，已在独立环境 `/tmp/baad-gru-env` 读取并试跑。
网络为 Dense(32) + GRU(32) + GRU(32) + Dense(3)，输入 14 帧、70 维：球坐标2维 + 近端17点34维 + 远端17点34维。
所有坐标按视频宽高归一化，缺失坐标为0；顺序和预处理核对了上游 domain_rnn 与 organise_input_features、pose_bbox_detection notebooks。
项目 lower/upper 分别映射 near/far；人体点使用已有 YOLO COCO 17 点，未更换为原作者的 MMPose。
训练目标是窗口最后6帧内发生击球，输出 nohit/hit_near/hit_far。因此输出是接触时间范围，不能把窗口结束帧直接当作精确击球帧。

| 视频任务 | 时长 | 现有 Contact CNN 报告击球数 | GRU 默认 naive 后处理事件数 |
|---|---:|---:|---:|
| 7c8d429d6b3e | 14.2秒 | 14 | 12 |
| 06ded7bd1a6e | 34.6秒 | 27 | 31 |

GRU 采用作者 naive 后处理默认阈值0.95、相邻触发大于0.5秒；不采用其强制双方交替的动态规划解码器。
附带保存0.5阈值的原始正类区域，仅供诊断；它们有重复触发，不应当作正式击球数。
CNN 数量来自现有报告，受原有效回合边界过滤；GRU 试跑覆盖全视频。两列不是同一评估口径，更不是准确率比较。
未有人工逐帧真值，不能据数量判定优劣，也未将候选区间强行细化成接触帧。

复现：

```bash
/tmp/baad-gru-env/bin/python scripts/compare_gru_hits.py \
  --checkpoint weights/hit-gru/150 \
  outputs/webui/7c8d429d6b3e outputs/webui/06ded7bd1a6e
```

输出：`outputs/hit-model-comparison/<job_id>/gru-trial.json`、`gru-probabilities.npy`。
权重保存在本地 gitignore 目录 weights/hit-gru。原仓库未提供明确许可证，不重新分发其代码和权重。

## BadmintonTrackNet

来源：https://github.com/ZSHYC/BadmintonTrackNet
提交：`a1889b10fdbd4d0b8085888c3b93725283bc1a34`。

包含 TrackNetV3 + InpaintNet 球跟踪/修复和 BounceNet 二阶段事件分类。
BounceNet 先生成规则候选，再以轨迹、视觉或融合模型过滤/分类 none、landing、hit。
检查了仓库文件、README 与训练文档，没有找到随仓库提供的训练好 BounceNet checkpoint；README 让用户训练生成 ckpts/bouncenet/best.pt。
TrackNetV3 的公开定位权重不等于 BounceNet 事件权重。
`tracknet/events/detector.py` 在 bouncenet_predictor 为空时直接返回规则候选，不能把这种运行结果称为 BounceNet 模型结果。
因此本次没有伪造随机初始化的 BounceNet 推理或用规则结果替代模型试跑。

## 判断

先推进 GRU 作为可实际验证的替代模型；现有姿态与轨迹能直接喂入，也有官方权重。
BadmintonTrackNet 更适合改善上游球定位和缺失轨迹，再配合 GRU；若拿到可靠 BounceNet 权重，可在同一批逐帧标注片段上评估三者。
正式比较应同一视频、同一回合范围，标注真实接触帧后计算±2/±3帧 Precision、Recall、F1 和时间误差；候选数或高置信度都不能代替这些指标。

## 正式接入

GRU 已接入新任务默认配置。球场确认页可选择 GRU 或 Contact CNN；报告页切换仅重算击球事件。
运行时用 NumPy 实现 Keras 的 reset_after GRU（z/r/h 门顺序），TensorFlow 仅用于离线导出权重。
在当前1039帧视频上与官方 TensorFlow 输出逐窗口核对，最大概率差约2.63e-6。

本机权重：weights/hit-gru/weights.npz，可通过 BAAD_GRU_WEIGHTS 覆盖。
导出命令：`/tmp/baad-gru-env/bin/python scripts/export_gru_weights.py --checkpoint weights/hit-gru/150`。
前端时间展示为最后6帧对应的接触范围；跳转从区间代表时刻前0.3秒播放，不声称是精确接触帧。
GRU 加载失败时会明确报错，不混入 CNN 或规则事件；报告页失败保留上次结果。
正式统计过滤掉原回合范围之外的事件，因此当前视频的31个原始事件保留29个；Contact CNN为27个。
