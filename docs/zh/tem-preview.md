# 模拟 TEM 图像：快速预览

[English](../en/tem-preview.md) · [使用指南](README.md) · [算法说明](development.md)

TEM 预览根据当前晶体结构计算相干相位衬度图像。网页版和 Python 使用同一套 NumPy
计算，无需额外安装电镜模拟库。首版优先满足网页交互，采用**投影相位物体近似**；它不是
多片层（multislice）计算，也不能作为实验 HRTEM 图像的定量预测。

## 打开与更新预览

网页版展开 **SIMULATED TEM**，点击 **TEM preview…**；桌面版点击
**Simulated TEM preview…**。选择样品及实际元素，填写显微镜参数，再按
**Simulate current view** 生成图像。只打开参数面板不会开始计算。

每次运行都会记录当前视野与结构快照。修改主图或成像参数后，已显示的图像保持不变，
需要再次模拟才会更新。Cancel 丢弃待完成的预览，不改变主图。PNG 和原始数据导出始终
使用结果中记录的那次参数。

## 选择样品

双色图中叠加的两个完整晶格是几何构造工具。直接把它们都作为样品通常会重复放入物质，
因此模拟需要明确指定材料来源：

- **Grain 1** 或 **Grain 2**：只使用对应的完整晶粒。
- **Grain boundary**：使用 `Pick GB` 选出的两个点划分视野。Arrangement 1 在有向直线
  B1 → B2 的左侧放 G1、右侧放 G2；Arrangement 2 交换两侧。正好位于分界线上的原子只归
  G1，避免重复计算。使用此来源前，需要先选择两个不同的晶界点。

计算包含所有轴向层，即使某层的标记在双色图中被隐藏。颜色、标记大小、标记形状和图中的
层显示开关不会改变样品。TEM 的材料来源和两侧排列也独立于双色图的 GB 可见性复选框。
当前观察轴、取向差、G2 独立晶格／轴／晶格常数、均匀变形、平移以及整体或局部 Shift
均予保留；Display rotation 决定输出图像的方向。

每个晶粒需要选择一种元素。**Ni 是可以修改的初始选项**，不是根据 FCC、BCC 或 SC 推断
出的化学成分。模型为每个布拉菲点阵指定一种元素，不包含多元素原胞基组，也不会自动弛豫晶界。

## 成像参数

| 参数 | 初始值 | 含义 |
| --- | --- | --- |
| 电子能量 | 200 keV | 决定相对论波长和电子与电势的相互作用强度 |
| 样品厚度 | 50 Å，即 5 nm | 沿电子束方向、从 z = 0 开始的有限材料区间 |
| 离焦 Δf | −100 Å，即 −10 nm | 负值为欠焦，正值为过焦 |
| 球差 Cs | 0 mm | 理想的球差校正物镜 |
| 物镜光阑半角 | 20 mrad | 限制透过的空间频率 |
| 图像像素 | 长边 256 | 可选 128、256、512，保留视野宽高比 |
| 样品／元素 | G1／Ni、Ni | 明确指定结构来源与原子序数 |

晶格常数和厚度使用物理长度；双色图的视野宽、高、中心仍以 G1 的 a₀ 为单位，计算时转换为 Å。
提高像素数能够改善采样，但不会把近似散射模型变成定量模型。改变光阑、视野或像差参数时，
请查看结果中的像素尺寸和采样提示。

## 计算方法与约定

每个投影原子柱的权重是一个整数：该轴向相位在半开区间 **0 ≤ z < 厚度** 内的实际晶格
位置数。两晶粒分别使用各自的轴向周期和物理晶格常数。因此厚度对应实际原子计数，不是
标记的透明度或分数权重。随后进行投影，沿 z 的先后顺序不再保留，也不计算各切片之间的传播。

对原子序数 Z，使用单指数屏蔽库仑势：

```text
V(r) = K Z exp(−r / a) / r
K = 14.3996454784 V Å
a = 0.8853 aB / Z^(1/3)，    aB ≈ 0.529177 Å
```

屏蔽长度采用 Thomas–Fermi 标度。这里的单指数 Yukawa 势不是完整的 Thomas–Fermi 解，
也不是经过拟合的 Lobato 或 Kirkland 原子散射参数化；它用于实现无需额外依赖的解析预览。
令 q 为空间频率、单位为 cycles/Å，其投影傅里叶核为：

```text
Ṽprojected(q) = 4π K Z / [(2π q)² + a⁻²]。
```

原子柱按亚像素位置插值沉积到网格，经 FFT 卷积并按像素面积归一化，得到单位为 V Å 的
投影电势。出射波与图像为：

```text
ψexit = exp(i σ Vprojected)
χ(q) = π λ Δf q² + (π/2) Cs λ³ q⁴
H(q) = aperture(q) exp(−i χ(q))
I = |inverse_FFT(FFT(ψexit) H)|²。
```

λ 的单位为 Å，σ 的单位为 radians/(V Å)；计算 χ 前，把 Δf 和 Cs 都转换为 Å。
例如，200 keV 时 λ ≈ 0.02507934 Å，σ ≈ 0.0007288401 radians/(V Å)。光阑使用
α ≈ λq，并把 mrad 转换为弧度。本项目的离焦约定对应像差系数 **C10 = Δf**；
abTEM 中名为 `defocus` 的参数采用相反符号，即 `defocus = −C10`。

计算会生成带外围余量的样品，在有限 FFT 网格上处理投影波，再裁出请求的视野。
外围余量可减轻人工边缘效应，但不能把有限视野变成无限样品，也不能保证在大离焦或大球差时
完全消除周期回绕伪影。亚像素沉积和有限网格还会引入随采样变化的平滑效果。

## 导出与 Python 使用

PNG 保存经过自动衬度拉伸的灰度图，并包含模拟元数据，适合预览和分享；其中的 8 位灰度
不是原始电子强度。NPZ 保存浮点 `intensity` 数组和 JSON `metadata`，包括成像参数、
像素／视野尺寸、样品信息、显示灰度范围、模型标识、方向和提示。

数组形状为 **(ny, nx)**，列号增大指向 +x；**第 0 行对应图像上方的 +y 一侧**，与显示
图像一致。将图像坐标对应回未旋转的晶体模型时，应使用导出文件中的旋转和视野信息。

```python
from pathlib import Path
from dichromatic_map.tem import simulate_tem_preview

structure = {
    "lattice": "FCC",
    "axis": "110",
    "scale": 1.0,               # G2 / G1 晶格常数比
    "lattice_constant": 3.52,   # G1 的 a0，单位 Å
    "angle_deg": 38.94244126898139,
    "width": 12.0,             # 视野尺寸，以 G1 的 a0 为单位
    "height": 9.0,
    "center": [0.0, 0.0],
    "display_rotation_deg": 0.0,
}
parameters = {
    "source": "grain1",
    "elements": ["Ni", "Ni"],
    "energy_kev": 200.0,
    "thickness_angstrom": 50.0,
    "defocus_angstrom": -100.0,
    "cs_mm": 0.0,
    "aperture_mrad": 20.0,
    "pixels": 256,
}
result = simulate_tem_preview(structure, parameters)
Path("tem-preview.png").write_bytes(result.to_png_bytes())
Path("tem-preview.npz").write_bytes(result.to_npz_bytes())
```

异相结构可为 `lattice` 和 `axis` 分别提供两个条目，并用 `scale` 指定 a₀(G2)/a₀(G1)。
`structure` 还接受已有数值核心约定的 `deformations`、`translations` 和
`grain_displacements`。使用 `source="boundary"` 时，在 `structure["boundary"]`
中提供两个模型坐标点，并将 `parameters["arrangement"]` 设为 1 或 2。不需要传入图层显示掩码。

读取数值结果时无需启用 Python 对象反序列化：

```python
import json
import numpy as np

with np.load("tem-preview.npz", allow_pickle=False) as archive:
    intensity = archive["intensity"]
    metadata = json.loads(archive["metadata"].item())
```

## 如何理解结果与后续后端

此预览适合观察投影晶体、位移、离焦和光阑怎样影响相位衬度。它不包含样品内部传播、
动态多重散射、标定原子散射因子、热漫散射、部分相干、探测器传递函数和剂量噪声。
厚样品、重元素、强畸变或局部原子重叠时尤其不能直接与实验定量对比。模型也不验证未经弛豫
的界面是否稳定。自动拉伸可能把很弱的数值衬度显示得很明显，比较图像前请同时检查原始强度
和保存的显示范围。

已调研下列开源项目，作为后续定量模拟后端的候选；当前预览不安装或捆绑这些库。

| 库 | 相关能力 | 接入判断 |
| --- | --- | --- |
| [abTEM](https://github.com/abTEM/abTEM/tree/v1.0.11) | ASE 原子模型、独立原子势、多片层出射波与物镜 CTF | 后续本地后端的首选。1.0.11 要求 Python ≥ 3.11、NumPy ≥ 2.0，并依赖 Numba、SciPy、FFTW、Dask 和 ASE；现有轻量网页运行时不具备这些依赖。许可证为 GPL-3.0-or-later。 |
| [Prismatic](https://github.com/prism-em/prismatic) | 编译型 CPU/GPU 多片层及 HRTEM 工作流 | 适合更大的本地计算，需要较重的 C++／FFTW／HDF5 构建与分发配置，采用 GPL v3。其旧 PyPI 包不能代表现代仓库的全部能力。 |
| [PyQSTEM](https://github.com/jacobjma/PyQSTEM) | QSTEM／ASE 的 TEM、STEM、CBED 接口 | README 明确说明该接口已停止维护，并推荐 abTEM，不作为新集成的选择。采用 GPL v3。 |

本次 NumPy 预览独立实现解析方程，没有复制 GPL 库的代码或原子参数表。后续分发 abTEM
后端时需单独处理依赖、署名和再分发要求；当前项目许可证和基础安装方式不变。

## 参考来源

- J. Madsen、T. Susi：[The abTEM code: transmission electron microscopy from first principles](https://doi.org/10.12688/openreseurope.13015.2)，Open Research Europe 1:24（2021）。
- abTEM 1.0.11：[相对论波长与相互作用参数](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/core/energy.py)、[CTF 与像差符号约定](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/transfer.py)、[独立原子势](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/potentials/iam.py)、[屏蔽势的投影傅里叶表达式](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/parametrizations/functions/kirkland.py)。
- [abTEM 发行元数据](https://pypi.org/project/abtem/1.0.11/)与[许可证](https://github.com/abTEM/abTEM/blob/v1.0.11/LICENSE)。
- [Prismatic 的 HRTEM 源文件与构建依赖](https://github.com/prism-em/prismatic/blob/master/CMakeLists.txt)、[PyQSTEM 的维护状态说明](https://github.com/jacobjma/PyQSTEM/blob/master/README.md)。
