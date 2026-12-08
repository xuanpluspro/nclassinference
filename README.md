# nclassinference

用于 `xuanpluspro/nclassbenchmark` 已训练模型的独立语义分割推理与论文结果可视化。支持二分类和多分类，统一类别颜色、输入图片、结果目录和出图方式，不包含训练代码。

模型按 checkpoint 的 `config` 恢复，严格加载权重；不重新下载 ImageNet 预训练文件，不创建优化器。训练完成的权重放在 `weights/`，也可直接引用其他仓库的 `best.pth`。

## 支持的模型

与源仓库 SMP 0.5.0 的十组配置一致（见 `experiments.json`）：

| 架构 | 编码器 |
| --- | --- |
| UNet、UNet++、MAnet、FPN、PSPNet、DeepLabV3+ | ResNet34 |
| UNet、DeepLabV3+ | MobileNetV2 |
| SegFormer | MiT-B0、MiT-B2 |

`plant-seg-lab` / `plant-seg-ablation` 的自定义结构不是 SMP 模型，不能仅改 `arch` 后加载。本仓库提供 `import_masks.py`，可以把它们输出的预测掩膜接入同一套对比图，见下文。这里不声称已实现这些自定义模型的独立权重加载器。

## 安装（GPUFree）

```bash
cd /root/gpufree-data
git clone https://github.com/xuanpluspro/nclassinference.git
cd nclassinference
```

保留镜像自带的 GPU 版 torch / torchvision。按你习惯逐个安装，其余依赖由 uv 解析：

```bash
uv pip install --python "$(command -v python)" numpy -i https://mirror.sjtu.edu.cn/pypi/web/simple
uv pip install --python "$(command -v python)" Pillow -i https://mirror.sjtu.edu.cn/pypi/web/simple
uv pip install --python "$(command -v python)" segmentation-models-pytorch==0.5.0 -i https://mirror.sjtu.edu.cn/pypi/web/simple
```

如果原训练环境有版本记录，优先使用相同 torch、torchvision、SMP 版本。SMP 安装会解析其依赖，请先留意 uv 的变更清单。推理需要 CUDA；不会自动回退 CPU。拼图、导入掩膜及轻量测试不需要 CUDA，也不导入 torch。

## 先用一张图片检查

以下路径是示例：把权重路径改成你实际训练输出中的 `best.pth`。

```bash
python -u predict.py \
  --weights /root/gpufree-data/nclassbenchmark/outputs/unet_resnet34/best.pth \
  --input /root/gpufree-data/nclassbenchmark/data/GWFSSnclass/JPEGImages \
  --split /root/gpufree-data/nclassbenchmark/data/GWFSSnclass/ImageSets/test.txt \
  --output outputs/gwfss/unet_resnet34 \
  --dataset-config configs/gwfss.json \
  --mode resize --max-images 1 --trust-checkpoint
```

确认输出正常后，去掉 `--max-images 1` 并加上 `--resume`，处理其余图片。

`--trust-checkpoint` 仅用于自己训练、可信来源的文件：原训练 checkpoint 包含 NumPy RNG 等对象，可能需要 pickle 完整反序列化。默认采用 `weights_only=True`，失败时不会自动启用不受限加载。

模型配置完整时无需填写架构、编码器、类别数。若手头只有纯 state_dict，传 `--model-config /path/model.json`，至少包含：

```json
{
  "arch": "Unet",
  "encoder": "resnet34",
  "num_classes": 2,
  "class_names": ["background", "leaf"],
  "size": 512,
  "background_index": 0,
  "ignore_index": 255
}
```

配置不能与已有 checkpoint 的架构、编码器、类别数、类别名称冲突。不猜测自定义结构。

## GWFSS：已确认类别与本地 GT 配色

用户确认未改动类别数据；1096 张 P 模式掩膜的实测配色全部一致，使用 `configs/gwfss.json`：

| ID | 类别 | RGB | HEX |
| --- | --- | --- | --- |
| 0 | background / 背景 | (0, 0, 0) | #000000 |
| 1 | head / 麦穗 | (50, 255, 132) | #32FF84 |
| 2 | stem / 茎 | (50, 132, 255) | #3284FF |
| 3 | leaf / 叶片 | (214, 255, 50) | #D6FF32 |

类别编号依据 [GWFSS 标注说明](https://huggingface.co/datasets/XIANG-Shuai/GWFSS-competition)，颜色使用用户实际读取的 GT 调色板。数据集发布页面的展示颜色可能不同，不能用展示 RGB 替换这里的实测配色。

单模型或批量推理追加：

```bash
--dataset-config configs/gwfss.json
```

兼容旧 `nclassbenchmark` checkpoint 中的完整占位名称列表 `[background, class_1, class_2, class_3]`，按同一编号将显示名称补全为 `[background, head, stem, leaf]`；不改变权重、预测通道或类别索引。已有明确名称但顺序冲突时依然报错，不重排类别。只在显式选择 GWFSS 配置时接受这组旧名称。

## RiceSeg：使用原始 GT 配色

根据用户对 3078 张 P 模式掩膜的审计，实际出现的类别 0..5 在所有相关文件中颜色一致，无异常文件。`configs/riceseg.json` 已记录这些 RGB 值：

| 类别 ID | RGB | 色值 |
| --- | --- | --- |
| 0 | (0, 0, 0) | #000000 |
| 1 | (0, 180, 70) | #00B446 |
| 2 | (255, 255, 0) | #FFFF00 |
| 3 | (255, 0, 0) | #FF0000 |
| 4 | (0, 120, 210) | #0078D2 |
| 5 | (128, 40, 170) | #8028AA |

RiceSeg 单模型或批量推理时，追加：

```bash
--dataset-config configs/riceseg.json
```

这是显式选择，不会把任意六分类任务自动当作 RiceSeg。程序会核对 checkpoint 的类别数、名称顺序、背景及忽略标签，发生冲突直接报错（GWFSS 上文明确列出的旧占位名称除外），不能靠改配色重排模型的类别 ID。类别名称沿用训练配置，不从颜色反推语义。

索引掩膜 `masks/*.png` 现在保存为 **P 模式**：像素仍是原始类别编号 0..5，内嵌上述调色板；不是将 RGB 颜色写成类别值。`colors/*.png` 使用相同颜色。`compare.py` 从结果的 `meta/classes.json` 读取配色，将 GT 和预测按同一规则显示，无需再次传配色参数。叠加图经透明混合及 JPG 压缩，显示颜色自然不等于纯 RGB 色块。

未选择此配置时继续使用 checkpoint 自带的调色板；checkpoint 未保存调色板则采用 VOC 默认配色。原始 GT 不会修改。255 本次未在掩膜像素中出现，仍沿用训练配置的 ignore_index=255，不新增为第七个类别。

旧结果不会自动变色。采用新配色或从旧版 L 模式切换到新版 P 模式后，请用新输出目录，或显式 `--overwrite` 重跑；`--resume` 会拒绝旧的配置/格式版本，防止同一结果目录混用配色。

## 三种推理模式

| 参数 | 行为 | 适用场景 |
| --- | --- | --- |
| `--mode resize`（默认） | PIL 双线性缩放至训练尺寸；预测 logits 双线性映射回原尺寸后分类 | 训练预处理一致的对比展示，显存需求较低 |
| `--mode full` | 保留原尺寸；右侧/底部补到 32 倍数；裁去补边 | 整图跨域推理，较占显存 |
| `--mode tile --tile-size 512 --overlap 128` | 原分辨率切块；重叠区前景/各类 softmax 概率等权平均后 argmax | 大图细节保留；结果可能存在切块边界差异 |

三种模式均输出原图宽高的掩膜。默认每次一张、FP32；可主动加 `--amp` 降低显存。无缩图/切块/CPU 的自动兜底；显存不足会停止并保留已完成结果。归一化与训练一致：RGB、ImageNet mean/std。补边是归一化后的零值；不自动旋转 EXIF 方向。

不同模式改变输入尺度与上下文，不能当作等价的评估协议。`resize` 在原尺寸 logits 上分类，和原训练评估“先把 GT 最近邻缩放至 512、再算指标”的边界处理不同，本仓库指标不应直接覆盖源仓库测试表。

## 输出都在同一目录

以 `outputs/gwfss/unet_resnet34/` 为例：

```text
masks/图片名.png              原尺寸 P 模式索引；0..C-1，附带统一调色板
colors/图片名_color.png       可选 RGB 副本，仅 --save-color 时生成
overlays/图片名_overlay.jpg   可选叠加图，仅 --save-overlay 时生成
per_image.csv                每图时间、显存峰值、各类别像素面积
metrics.json                 仅在提供 --gt 时生成
meta/classes.json            类别名称、索引与配色
meta/run.json                权重哈希、推理配置、完成记录
meta/console.log             日志
```

默认只保存 `masks/` 中的 P 模式彩色索引掩膜，以及日志/配置/统计；不生成叠加图或重复的 RGB 彩色副本。掩膜打开即可显示调色板颜色，像素值仍保留类别编号。需要额外文件时加 `--save-color` 或 `--save-overlay`；导入外部掩膜的 `import_masks.py` 使用相同默认设置。论文拼图直接读取 `masks/`，无需这两种副本。图片名不带重复扩展名；子目录结构保留。相同路径主干的不同扩展名会报错，避免覆盖。

- `--resume`：核对权重 SHA256、配置和输入文件大小/修改时间，跳过输出完整的已完成图片。
- `--overwrite`：重新计算并替换同名输出，重建本次统计；保留其他无关文件。替换不会进回收站。
- 两者不能同时使用，不支持多个进程同时写同一个结果目录。
- `seconds` 是预处理、传输、前向、输出回传和分类耗时；不含图片读取、权重加载、保存图片。不是纯模型 forward FPS。
- `peak_gib` 是 PyTorch 本张峰值 allocated 显存，包含常驻模型，不等于 nvitop 中整个进程的显存。

## 有 GT 时计算指标

给上面的预测命令追加：

```bash
--gt /root/gpufree-data/nclassbenchmark/data/GWFSSnclass/SegmentationClass
```

GT 必须是原图同尺寸、单通道或 P 模式的索引 PNG；不接受 RGB 彩色掩膜，也不会自动推断颜色到类别的映射。忽略标签沿用 checkpoint 的 `ignore_index`，通常为 255。输出全局混淆矩阵、含背景 mIoU、去背景 mIoU、宏平均 Dice、Pixel Accuracy，以及各类 IoU/Dice/Precision/Recall。无并集的类别不参与 mIoU 平均，以 null 保存；无有效 GT 像素时指标为 null。

这里类别面积是图像像素面积，不是物理面积。没有 GT 的黑麦草图片只生成预测与面积统计，不生成准确率。

## 批量推理多个模型

复制 `experiments_inference.example.json`，填写实际权重路径。名称是输出子目录名；相对权重路径以实验 JSON 所在目录为基准。不同数据集/类别体系要分开运行。

```bash
python -u batch_predict.py \
  --experiments experiments_inference.example.json \
  --input /path/to/JPEGImages \
  --split /path/to/ImageSets/test.txt \
  --output outputs/comparison \
  --mode resize --trust-checkpoint
```

各模型依次在独立进程运行，退出后释放显存，不同时加载十个模型。第一次可加 `--max-images 1`；检查后去掉并加 `--resume`。某模型失败时停止，修复后可续跑。`experiments.json` 是源仓库模型清单，`experiments_inference.example.json` 才是带权重路径的批量推理配置。

## 生成论文对比图

```bash
python compare.py \
  --input /path/to/JPEGImages \
  --split /path/to/ImageSets/test.txt \
  --gt /path/to/SegmentationClass \
  --runs UNet=outputs/comparison/unet_resnet34 DeepLabV3Plus=outputs/comparison/deeplabv3plus_resnet34 SegFormer=outputs/comparison/segformer_b0 \
  --output outputs/figures \
  --view color
```

每张图片建立一个同名子目录，分别保存 `original.png`、可选的 `gt.png` 和各模型的 `model_<名称>.png`。输出根目录另存 `legend.png` 和 `comparison.json`。默认保留原尺寸，不在子图中写标题，便于手动排版。可省略 `--gt`，或用 `--view overlay` 导出叠加图。`--panel-size` 可选，用于限制子图最大边长；类别颜色图采用最近邻缩放。默认 PNG，可用 `--format jpg` 输出 JPEG。

`--crop X Y W H` 对所有面板裁同一处原图区域，适合比较细叶、边缘等局部细节。`--max-images 5` 可先看少量图。中文标题可用 `--font /path/to/ChineseFont.ttf`（用于独立图例）。

导出前检查类别名称、顺序、颜色以及掩膜尺寸；缺失预测会直接报错，不拿空白图代替。类别语义不同（如 GWFSS 的穗/茎/叶与 RiceSeg 的六类）不能直接拼成同一分类任务的比较。

## 接入自定义模型或消融结果

先在对应训练/推理仓库恢复正确的模型结构并导出预测掩膜，然后：

```bash
python import_masks.py \
  --input /path/to/JPEGImages \
  --masks /path/to/ablation_predicted_masks \
  --class-config outputs/comparison/unet_resnet34/meta/classes.json \
  --output outputs/comparison/ablation_without_module
```

输出可直接加到 `compare.py --runs WithoutModule=outputs/comparison/ablation_without_module`。导入只规范文件和颜色，不重新运行模型，也不把一个模型的类别语义转换成另一种。

`plant-seg-inference` 可通过 `--save-mask --no-largest-component` 导出未做最大连通域处理的预测。若其二分类掩膜是 0/255，导入时显式加 `--binary-255`；文件主干有 `_mask` 则再加 `--suffix _mask`，以实际文件名为准。多分类索引中的 255 通常代表 ignore，不得启用二分类转换。

公平展示时，请固定输入图片、类别含义、推理尺度、精度及后处理设置，并记录外部模型的设置。默认本仓库不做最大连通域、去小区域或形态学处理。训练集图片可用于展示，但不能替代独立测试集结果。

### BiMSeg + SMP：两个仓库统一出图

选同一批 512×512 测试图放进一个目录，让两边都用该目录。SMP 侧用 `--mode full`，不要加 `--amp`；BiMSeg 侧从 plant-seg-inference 执行：

```bash
python predict.py --weights /path/to/bimseg.pth --input /path/to/selected_images \
  --output /path/to/bimseg_raw --mode full --no-amp --save-mask --no-largest-component
```

在 nclassinference 导入。该预设处理 `_mask.png` 后缀，以及二分类 0/255、多分类索引的差异：

```bash
python import_masks.py --input /path/to/selected_images --masks /path/to/bimseg_raw/masks \
  --class-config outputs/comparison/unet_resnet34/meta/classes.json \
  --source-format plant-seg-inference --output outputs/comparison/bimseg
```

在原来的 `compare.py --runs` 列表追加 `BiMSeg=outputs/comparison/bimseg`。GT 与预测共用配色，各子图独立保存。确保 BiMSeg 与对比模型使用相同类别编号及顺序；导入不重新映射多分类编号。用与 BiMSeg 权重结构匹配的 plant-seg-inference 版本。

## 来源与验证范围

模型/预处理/配置依据：[nclassbenchmark](https://github.com/xuanpluspro/nclassbenchmark) 固定提交 `e9091677da7f5866566110c4dd29bcfd357f778c`。使用安装包 `segmentation-models-pytorch==0.5.0` 构建模型，没有复制其模型源码；相关依赖许可由原项目保留。模型清单沿用源仓库；RiceSeg/GWFSS 配置补入用户审计的本地调色板，GWFSS 类别编号依据上述发布说明，并兼容旧占位名称。

29 项轻量测试覆盖文件名、索引掩膜、配色、GT 指标、切块覆盖、拼图和配置检查，包括 RiceSeg 六类 RGB、P 模式保存后编号不变，以及 GT/预测拼图颜色相同；另覆盖 GWFSS 名称兼容、编号不变与默认仅保存掩膜。未运行 CPU 训练，也未在本环境安装 torch 或进行真实 checkpoint/CUDA 推理；请先按上文跑一张图验证 GPU 环境与权重兼容性。

```bash
python -m unittest discover -s tests -v
```


### 旧输出目录说明

本次默认输出策略已变更，续跑签名也包含 `save_color`、`save_overlay` 和格式版本。旧结果请用新目录或 `--overwrite` 重跑，避免与旧续跑记录混用。`--overwrite` 不会删除已有 `colors/`、`overlays/` 中的旧文件；如果要整理它们，请自行确认后处理。本次修改不删除历史结果，也不改动训练仓库或数据集。
