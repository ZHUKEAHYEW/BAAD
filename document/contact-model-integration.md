# 击球时刻模型接入

默认使用 [MDS06 Contact CNN](https://github.com/bryanlje/mds06-backend) 的公开 checkpoint。
来源提交：`492556b03470c465298837be000d89948be3aec1`。
权重 SHA256：`33d0b8586753b23818382a6f5f493dca17fe6b19a9062f9211760ae0b13f8e3d`。

安装：在运行分析的 Python 环境中执行 `python scripts/setup_contact_model.py`。
依赖 PyTorch、NumPy，沿用项目已有环境。权重不提交 Git，可用 `BAAD_CONTACT_WEIGHTS` 指定替代路径。
本地仅加载 checkpoint 的 tensor state dict（`weights_only=True`），不运行上游应用。

适配器自行实现兼容网络和预处理：原始图像像素坐标、缺失点前向填充、5 帧均值平滑，9 维位置/速度/加速度/方向特征，21 帧居中窗口。
二分类概率阈值 0.6，按概率做 10 帧非极大抑制，批量 CPU 推理。
窗口覆盖少于 60%、中心附近无观测、帧号不连续时不推理，避免把长时间丢球当作接触。
沿用上游按帧差分约定，不擅自做分辨率或帧率归一化；不同视频帧率、画幅和跟踪器会带来分布差异。
首尾各 10 帧没有完整上下文，不输出模型结果。

在视频分析结束后读取已有 detections.jsonl，不重复运行人体和球检测。
沿用原回合边界，仅统计有效回合内的模型事件；模型模式的事件列表、导航与击球总数仅包含模型事件，不混入规则候选。
每个事件保留原始帧号、时间戳、模型概率与来源。前端标记为“模型预测”，点击从事件前 0.3 秒播放。
加载失败时保留规则结果，在 metadata/rallies.json 的 hit_detection 和页面注明回退，不把规则结果称为模型预测。
已有报告可离线重算 rallies.json 和 metadata.json，无须重跑整段视频。

上游 README 披露该接触模型训练数据仅有 32 个回合、585 次击球。当前样例仅验证推理与事件接线，尚无人工标注评估，概率不是准确率。
上游 README 的 License 一节为空；目前仅在本机使用公开权重，未将权重或上游源码重新发布。再分发或商用前需核实授权。
比较过 MonoTrack HitNet、Automated Hit-frame Detection；前者需要额外训练权重和旧 TensorFlow 栈，后者仓库未附主要 Transformer 权重，本次没有把它们当作可直接运行的模型。
