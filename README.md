# ConvertGS · J6 + R69

把训练好的有序 3D Gaussian Splatting 模型转换为紧凑的免排序 WSR 模型。输入是原版 3DGS PLY、同一坐标系的相机和训练照片。输出是可供 [sort-free-gs](https://github.com/LiYukeee/sort-free-gs) 使用的 79 字段 PLY。

[快速运行](#快速运行) · [Stage 1 原理](convertgs/j6/) · [Stage 2 原理](convertgs/r69/) · [重新训练](training/) · [完整指标](results/) · [下载 CSV](results/classic15.csv)

## 经典 15 景结果

**R69 在 15 个场景的 PSNR 均高于 J6，平均提高 0.7366 dB。** 两阶段的输出都保持 100 万个高斯。Playground、Playroom、DrJohnson 和 Treehill 的最终 PSNR 高于有序 3DGS，15 景均值比原版低 0.2220 dB。

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | 平均高斯数 | 本阶段用时 (秒/景) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 3DGS · 30,000 步 | 26.7674 | 0.8332 | 0.2664 | 2,926,101 | — |
| Stage 1 · J6 | 25.8088 | 0.8022 | 0.3066 | 1,000,000 | 8.61 |
| **Stage 2 · R69** | 26.5454 | 0.8129 | 0.2969 | 1,000,000 | 23.78 |

下表采用 RTX 5080 上最终版的原始实验记录。共 481 张留出图，先按场景内视角平均，再对场景等权平均。按原版高斯数从少到多排列。R69 的时间为 J6 之后的额外计算时间，未计加载模型、从磁盘读取照片和写回 PLY。

| 场景 | 数据集 | 3DGS 30k PSNR | J6 PSNR | R69 PSNR ↑ | 相对 J6 (dB) | R69 SSIM ↑ | R69 LPIPS ↓ | R69 (秒) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Tanks and Temples | 21.8396 | 20.7315 | **21.6526** | +0.9212 | 0.7897 | 0.2806 | 23.31 |
| Counter | Mip-NeRF 360 | 28.9901 | 27.9848 | **28.7830** | +0.7982 | 0.8966 | 0.2790 | 27.78 |
| Bonsai | Mip-NeRF 360 | 32.2634 | 30.1915 | **31.2782** | +1.0867 | 0.9282 | 0.2795 | 27.89 |
| Room | Mip-NeRF 360 | 31.4272 | 30.5582 | **31.0958** | +0.5376 | 0.9143 | 0.3012 | 31.76 |
| Kitchen | Mip-NeRF 360 | 31.4487 | 29.7372 | **30.8164** | +1.0792 | 0.9186 | 0.1704 | 35.10 |
| Playground | Tanks and Temples | 25.2170 | 24.3765 | **25.4182** | +1.0418 | 0.8172 | 0.3079 | 28.45 |
| Playroom | Deep Blending | 29.9960 | 30.1324 | **30.5245** | +0.3920 | 0.9108 | 0.3152 | 17.06 |
| Church | Tanks and Temples | 22.5059 | 20.7707 | **22.0680** | +1.2974 | 0.7853 | 0.3383 | 58.62 |
| Truck | Tanks and Temples | 25.4021 | 24.2142 | **24.9224** | +0.7083 | 0.8672 | 0.2032 | 18.39 |
| DrJohnson | Deep Blending | 29.0666 | 28.6831 | **29.3789** | +0.6958 | 0.9021 | 0.3283 | 17.40 |
| Flowers | Mip-NeRF 360 | 21.5735 | 21.1595 | **21.5066** | +0.3471 | 0.5749 | 0.3984 | 15.63 |
| Treehill | Mip-NeRF 360 | 22.5899 | 22.3672 | **22.7932** | +0.4260 | 0.6019 | 0.4549 | 12.42 |
| Stump | Mip-NeRF 360 | 26.6376 | 25.7965 | **26.2131** | +0.4166 | 0.7469 | 0.2937 | 11.73 |
| Garden | Mip-NeRF 360 | 27.3336 | 26.2398 | **26.9825** | +0.7427 | 0.8304 | 0.1794 | 16.78 |
| Bicycle | Mip-NeRF 360 | 25.2193 | 24.1890 | **24.7468** | +0.5578 | 0.7097 | 0.3228 | 14.37 |
| **均值** | — | 26.7674 | 25.8088 | **26.5454** | +0.7366 | 0.8129 | 0.2969 | 23.78 |

![逐景 PSNR 增益，起点为每景的 Stage 1，绿色圆点为 R69，深色竖线为原版 3DGS](results/classic15.svg)

[逐景 SSIM、LPIPS、高斯数量、时间和评分设置](results/README.md) · [未取整的原始指标](results/classic15.csv)

## 两个阶段怎样工作

1. **J6 转换与压缩**　从训练相机中选择至多 60 个机位，利用有序遮挡贡献为每个高斯拟合 16 个方向球谐系数。在至多 36 个机位上估计移除单点对 WSR 归一化颜色的影响，按分数保留预算内的高斯。随后校准权重和不透明度，利用至多 36 张有序渲染图和 108 张训练照片做四轮解析校准。详见 [J6 代码](convertgs/j6/pipeline.py)。
2. **R69 冻结网络**　执行五轮修正。G 从训练照片与空间邻域估计整体修正，L 结合空间近邻和共同可见关系提出四个局部子步，H 对每个高斯的 12 组属性分别融合两路结果。推理中保持高斯数量、背景权重、深度参数和网络权重不变，无需逐场景 Adam 微调。详见 [网络](convertgs/r69/network.py) 和 [五轮推理](convertgs/r69/pipeline.py)。

仓库附带 [G、L、H 权重](weights/)，共 293,124 个参数。共享网络使用 1,122 景训练，另有 12 景开发、37 景验证。经典 15 景与共享权重训练集分开。原始训练照片、相机文件和训练场景模型需自行准备。

## 快速运行

### 1. 环境与编译

推荐 Linux、Python 3.11、NVIDIA GPU、CUDA Toolkit 12.8（含 nvcc）、兼容的 C++ 编译器及 GLM 头文件。已在 RTX 5080 上用 PyTorch 2.7.1 + cu128、Triton 3.3.1 编译验证。Mac 可以查看代码、运行 PLY 格式检查和常量初始化，完整转换需要 CUDA。

```bash
git clone https://github.com/Schordinger-Ronin/ConvertGS-J6-R69.git
cd ConvertGS-J6-R69
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

# Debian / Ubuntu 如尚未安装 GLM，可执行 sudo apt-get install libglm-dev
# 自备头文件时设置 GLM_INCLUDE_DIR，指向含 glm/glm.hpp 的目录
nvcc --version
python -m convertgs.j6.build
python -m convertgs.r69.build
```

构建时选择当前可见的 GPU 架构。更换 PyTorch、CUDA 或显卡架构后，重新执行两条构建命令。初次转换还会触发 Triton 编译。

### 2. 准备任意场景

```text
data/my_scene/
├── source.ply
├── images/
│   ├── frame001.jpg
│   └── ...
├── sparse/0/
│   ├── cameras.bin
│   └── images.bin
└── split.json       # 可选，推荐使用原 3DGS 的精确划分
```

- **PLY**　支持 Graphdeco 风格的高斯 PLY，0 至 3 阶 RGB SH 均可读取，缺少的高阶系数补零。已有 79 字段 WSR 可直接进入 Stage 2。普通 XYZ/RGB 点云缺少几何协方差、透明度等属性，不能直接转换。
- **相机**　支持 COLMAP 的 `PINHOLE` 和 `SIMPLE_PINHOLE` 去畸变相机，支持成对的二进制或文本文件，路径可以是 `sparse/0` 或 `sparse`。采集时使用的坐标系、尺度、图像方向须与 PLY 一致。默认居中投影、黑背景、宽度上限 1,600 像素。
- **划分**　先使用 `--split` 指定的 JSON，再查找场景下的 `split.json`。两者都没有时，按文件名排序，从第 1 张开始每隔 8 张留出 1 张。若原模型采用其他划分，应传入准确名单。只有 `train` 中的图像参与转换，测试照片无需放进输入目录。

```json
{
  "train": ["frame002.jpg", "frame003.jpg", "frame004.jpg"],
  "test": ["frame001.jpg"]
}
```

### 3. 执行转换

```bash
python main.py --input data/my_scene/source.ply --scene data/my_scene \
  --budget 1000000 --save-j6 outputs/my_scene_j6.ply \
  --output outputs/my_scene_r69.ply
```

入口会按字段识别模型，也可以分开运行。输出路径应为新文件，已有文件会受到保护。

```bash
# 只做 Stage 1
python main.py --stage j6 --input data/my_scene/source.ply \
  --scene data/my_scene --output outputs/compact.ply

# 已有 Stage 1 模型，单独做 Stage 2
python main.py --stage r69 --input outputs/compact.ply \
  --scene data/my_scene --output outputs/refined.ply
```

`--budget` 是 J6 的上限。源模型不足预算时全部保留，不会补点。R69 的八邻域至少需要 9 个高斯。百万点以外的预算可以运行，但不保证取得相同增益。显存不足时可以减少反馈相机、下调 `--max-width` 或减少 J6 输出点数，这会改变评测条件。

输出中的 `f_do_0` 和 `f_ro_0…14` 为方向 SH，`info` 的前两项依次保存背景权重和深度参数。请使用支持 WSR 的渲染器，开启深度校正并设置黑背景。常规有序 3DGS 查看器会忽略这些新增属性。

<details>
<summary>只有 PLY 时如何检查格式</summary>

没有照片和相机时可以在 CPU 上生成方向权重恒为 1 的未校准模型。该模式只补属性，不做剪枝、遮挡拟合或网络修正。下例的 100 是场景深度上限示例，需要按实际坐标单位指定。

```bash
python main.py --stage init --input data/my_scene/source.ply \
  --sigma 100 --background-weight 0.02 --output outputs/init.ply
```

</details>

## 训练与验证

- [训练入口和数据清单](training/README.md) 介绍如何在自己的场景上训练 G、L、H。便携版提取了最终选中的三个网络，训练 H 时只展开其自身轨迹，省去原研究中的候选分支。直接运行发布权重即可使用表中对应的模型。
- `python -m unittest discover -v` 检查 PLY、照片隔离、权重、训练计划及梯度。完成 CUDA 编译后，`python -m tests.gpu_smoke` 用小型合成场景检查转换、五轮推理和训练反向传播，不更新发布权重。
- 发布前使用 Truck 的 219 张训练图和 32 张留出图完成端到端核验。表格沿用原实验逐景数据。GPU 并行累加会引入微小数值波动。命令行 `total_wall_s` 包含读入、处理和写盘，和表中分阶段计时口径不同。

## 参考实现与使用限制

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 提供有序合成和原始高斯参数约定。
- [Sort-Free Gaussian Splatting via Weighted Sum Rendering](https://github.com/LiYukeee/sort-free-gs) 提供免排序渲染和扩展 PLY 格式的参考实现。
- [有序贡献渲染器](convertgs/j6/alpha_score/) 包含基于 Graphdeco 的修改，保留其[非商业研究许可](convertgs/j6/alpha_score/LICENSE.md)与署名。请遵守所用代码和数据各自适用的许可。
