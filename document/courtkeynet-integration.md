# 球场预测方式

前端「素材导入」和「确认球场边界」均可选择：

- **规则预测 · 场线匹配**：沿用原有场线与几何规则，不加载 CourtKeyNet。
- **模型预测 · CourtKeyNet**：用公开微调权重对单帧直接预测四角，不进行聚类、投票或中位数融合。重新检测时更换取帧位置。

素材页的选择同时适用于上传与 Demo。校准页切换方式会重新抽帧预测；失败则保留原边界、代表帧和预测方式。模型加载失败不会静默切回规则。

## 安装与启动

在运行 WebUI 的 Python 环境中执行：

```sh
python -m pip install -r requirements-courtkeynet.txt
python scripts/setup_courtkeynet.py
python -m webui.app
```

当前工作机使用 `/opt/miniconda3/envs/goodminton/bin/python`。依赖和权重已在接入时安装与下载。
下载脚本固定 Hugging Face 修订版并验证 SHA-256，默认保存到 `weights/courtkeynet/`（不提交 Git）。

可选环境变量：

- `BAAD_COURTKEYNET_WEIGHTS`：本地 `.safetensors` 权重路径。同目录下的 `config.yaml` 可用于没有嵌入配置的权重。
- `BAAD_COURTKEYNET_DEVICE`：`auto`（默认）、`cpu`、`cuda`。自动模式在 CUDA 可用时使用 CUDA，其他情况使用 CPU；原模型的复数 FFT 不走 MPS。

API 参数 `court_method` 为 `rules` 或 `courtkeynet`，缺省为 `rules`：

- `POST /api/demo`：JSON。
- `POST /api/uploads`：multipart 表单。
- `POST /api/uploads/<id>/court/retry`：JSON；缺省沿用当前方式。

上传记录返回实际使用的 `court_method`。两种方式的评分不同：规则评分为原有匹配分，模型评分参考官方 GUI 的热图峰值、几何有效性和熵加权评分（0.4/0.4/0.2），默认过滤低于 0.5 的结果；它不是准确率，也不可跨方式比较。

## 模型来源与边界

- 源码：https://github.com/adithyanraj03/CourtKeyNet
- 源码修订：`2dd886a0167d100bc23f20d8fa415fa5be19e5ad`
- 权重：https://huggingface.co/Cracked-ANJ/CourtKeyNet
- 权重修订：`8254e285ed0ed496a96fa4632111c80ffb645998`
- 微调权重 SHA-256：`bcee559a41a54198110120931f7e0aa1d56aa83ab7307e86c4819029346cef57`
- 配置 SHA-256：`d93ec1f0a0eae7c0df3daa0e0c5ea0bf0a319b3ed427dbfddee8ab9527548dd8`

模型架构位于 `badminton_analysis/court/_courtkeynet/`，保留上游 MIT 许可证与来源说明，仅包含推理必需模块。
使用 safetensors 直接加载，不导入上游 GUI 或训练模块。

适配器沿用官方预处理：拉伸到 640×640，BGR 转 RGB，归一化到 [0,1]；输出的 TL、TR、BR、BL 归一化坐标映射回原始视频尺寸，再进行有限值、凸四边形、顺序与面积检查。
模型没有单独的「无球场」类别；单帧预测与几何检查不能保证排除全部特写或非球场画面，仍需在前端确认边界。这里接入的是球场预测，不是回合或击球检测。
