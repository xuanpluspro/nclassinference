# nclassinference

用于 `xuanpluspro/nclassbenchmark` 训练的 SMP 对比模型推理与论文出图。支持二分类和多分类，按样本独立导出原图、GT 和各对比模型预测。

模型按 checkpoint 的 `config` 恢复，严格加载权重；不重新下载 ImageNet 预训练文件，不创建优化器。训练完成的权重放在 `weights/`，也可直接引用其他仓库的 `best.pth`。

## 支持的模型

与源仓库 SMP 0.5.0 的十组配置一致（见 `experiments.json`）：

| 架构 | 编码器 |
| --- | --- |
| UNet、UNet++、MAnet、FPN、PSPNet、DeepLabV3+ | ResNet34 |
| UNet、DeepLabV3+ | MobileNetV2 |
| SegFormer | MiT-B0、MiT-B2 |

BiMSeg 使用独立的 [plant-seg-inference](https://github.com/xuanpluspro/plant-seg-inference) 推理和导出；两边的子图可直接用于手动排版。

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

如果原训练环境有版本记录，优先使用相同 torch、torchvision、SMP 版本。SMP 安装会解析其依赖，请先留意 uv 的变更清单。推理需要 CUDA；不会自动回退 CPU。对比图导出及轻量测试不需要 CUDA，也不导入 torch。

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

默认只保存 `masks/` 中的 P 模式彩色索引掩膜，以及日志/配置/统计；不生成叠加图或重复的 RGB 彩色副本。掩膜打开即可显示调色板颜色，像素值仍保留类别编号。需要额外文件时加 `--save-color` 或 `--save-overlay`；导入外部掩膜的 `import_masks.py` 使用相同默认设置。论文出图直接读取 `masks/`，无需这两种副本。图片名不带重复扩展名；子目录结构保留。相同路径主干的不同扩展名会报错，避免覆盖。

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

## 来源与验证范围

模型/预处理/配置依据：[nclassbenchmark](https://github.com/xuanpluspro/nclassbenchmark) 固定提交 `e9091677da7f5866566110c4dd29bcfd357f778c`。使用安装包 `segmentation-models-pytorch==0.5.0` 构建模型，没有复制其模型源码；相关依赖许可由原项目保留。模型清单沿用源仓库；RiceSeg/GWFSS 配置补入用户审计的本地调色板，GWFSS 类别编号依据上述发布说明，并兼容旧占位名称。

29 项轻量测试覆盖文件名、索引掩膜、配色、GT 指标、切块覆盖、独立出图和配置检查，包括 RiceSeg 六类 RGB、P 模式保存后编号不变，以及 GT/预测导出颜色相同；另覆盖 GWFSS 名称兼容、编号不变与默认仅保存掩膜。未运行 CPU 训练，也未在本环境安装 torch 或进行真实 checkpoint/CUDA 推理；请先按上文跑一张图验证 GPU 环境与权重兼容性。

```bash
python -m unittest discover -s tests -v
```


### 旧输出目录说明

本次默认输出策略已变更，续跑签名也包含 `save_color`、`save_overlay` 和格式版本。旧结果请用新目录或 `--overwrite` 重跑，避免与旧续跑记录混用。`--overwrite` 不会删除已有 `colors/`、`overlays/` 中的旧文件；如果要整理它们，请自行确认后处理。本次修改不删除历史结果，也不改动训练仓库或数据集。

## 自动筛选差异明显的对比样本

给原有 compare.py 命令加 `--rank-by-gap --min-gap 0.10 --max-images 8`，并提供测试清单 `--split`、原始索引 GT `--gt` 和至少两组 `--runs`。程序先扫描整个清单，再按每张图的最高减最低前景 mIoU 降序排列。差距至少 10 个百分点的图最多导出 8 张；两种结果相同的图不会入选。背景和 GT 忽略区不参与前景分数，未标注前景的样本跳过。根目录额外保存 ranking.csv 和 selected.txt，子图仍逐张独立保存。该功能不需要 BiMSeg，排名只用于定性展示，不代表统计显著性。

### 优先展示 BiMSeg 优势

在绘图命令追加 `--rank-by-gap --bimseg-masks /path/to/bimseg/masks --min-gap 0.10 --max-images 8`。按「BiMSeg 单图前景 mIoU − 该图最高的对比模型前景 mIoU」排名。直接读 plant-seg-inference 的 `*_mask.png`，二分类按 0/255 读取，多分类沿用类别索引。请用同一测试集，并关闭 BiMSeg 的最大连通域筛选。排名表含 BiMSeg 和各对比模型的分数。仍只导出对比模型、原图和 GT；按 selected.txt 从 plant-seg-inference 的输出取同名 BiMSeg 图，独立排版。无需导入 BiMSeg。

## 双仓库论文出图（GWFSS 示例）

两个仓库可放在服务器同一个父目录。原图、GT、测试清单只需放一份。以下命令里的数据、权重及输出路径按实际位置填写。

先按 [plant-seg-inference](https://github.com/xuanpluspro/plant-seg-inference) 的 README 输出 BiMSeg 掩膜，再填写对比模型的实验 JSON，运行：

```bash
DATA=/path/to/GWFSSnclass
SPLIT="$DATA/ImageSets/test.txt"
python batch_predict.py --experiments experiments_inference.example.json \
  --input "$DATA/JPEGImages" --split "$SPLIT" --mode full \
  --dataset-config configs/gwfss.json --output outputs/gwfss_baselines

python compare.py --input "$DATA/JPEGImages" --split "$SPLIT" --gt "$DATA/SegmentationClass" \
  --runs UNet=outputs/gwfss_baselines/unet_resnet34 SegFormer=outputs/gwfss_baselines/segformer_b0 \
  --bimseg-masks ../plant-seg-inference/outputs/gwfss_bimseg/masks \
  --rank-by-gap --min-gap 0.10 --max-images 8 --output outputs/gwfss_paper
```

--split 和 --dataset-config 由批量入口传给 predict.py。将其余对比模型的输出都加到 --runs；已有预测可直接执行 compare.py。两边用同一批原图、整图 FP32、同一类别编号，不做额外连通域过滤。RiceSEG 要换用对应数据、权重、输出目录以及 configs/riceseg.json。BiMSeg 掩膜只用于排名，两个仓库仍各自保存独立子图。

## 低磁盘用量：先评分再出图

第一轮给批量推理加 `--metrics-only --gt "$DATA/SegmentationClass"`，使用同一测试清单、FP32 和整图模式。每个模型只保存指标及日志，无掩膜或叠图。用两个仓库的 CSV 筛图：

```bash
python rank_paper_scores.py --bimseg ../plant-seg-inference/outputs/gwfss_bimseg_scores/meta/per_image.csv \
  --baselines UNet=outputs/gwfss_scores/unet_resnet34/per_image.csv SegFormer=outputs/gwfss_scores/segformer_b0/per_image.csv \
  --output outputs/gwfss_selection --top 8 --worst 3
```

按 BiMSeg 前景 mIoU 减去该图上最低分的至多三个对比模型的平均值排序。默认没有固定差值门槛，按正差值从大到小最多取 8 张；如需门槛，可加 --min-gap 0.02（2 个百分点）。第二轮，BiMSeg 用 selected.txt；各对比模型用终端列明的 model_XX_selected.txt 分别跑 predict.py，空名单跳过。去掉 --metrics-only，换新输出目录，可加 --save-overlay。各模型依旧单独出图。优势样例用于定性展示，整体精度仍以完整测试集为准。
