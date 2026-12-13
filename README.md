# 随机等高线地形图生成器 · Terrain Base-Map Studio

一个用纯 Python（NumPy + Matplotlib，零额外前端依赖）构建的随机地形生成与**高美学创作底图工坊**。

核心架构遵循**高度场生成、地形/水文分析、地图渲染分离**：所有画面均源自可复现的 `0.0 ~ 1.0` 二维 `float32` 高度场（`heightmap.npy`），既可以实时交互调参，也可以一键导出分层素材与矢量 SVG 用于二次创作。

---

## 核心功能

### 1. 可复现地形高度场生成
- 纯 NumPy 实现任意尺寸二维梯度噪声与多 octave 分形噪声（支持 `seed`、分辨率、`base_frequency`、`octaves`、`persistence`、`lacunarity`）。
- 原始高度场以 `float32` 保存为 `output/<seed>/heightmap.npy`，后续切换任何视觉风格都不会修改原始地形数据。

### 2. 双美学路线（共 5 套创作底图主题）
- **路线 A · 柔光光滑线稿（`--with-soft-relief`）**
  - 分辨率无关的多尺度柔光山影 + 瑞士制图冷暖光影着色 + 连续高程色带 + Chaikin 平滑等高线与碎环过滤。
  - 内置主题：`swiss_sage`（瑞士灰绿）、`arch_paper`（建筑白模纸面，极适合二次手绘叠加）、`mist_slate`（清冷雾蓝）。
- **路线 B · 硬朗手绘水粉（`--with-hand-drawn`）**
  - 水粉/版画色阶边界与加粗主墨线 100% 对齐，叠加两阶干脆墨影、陡坡斜线钢笔排线、纸面纤维肌理与手绘笔触抖动。
  - 内置主题：`ink_gouache`（复古水粉地质图）、`woodblock_indigo`（版画靛蓝赭石）。
- 同时保留早期基础黑白等高线、连续 Hillshade 与选择性三角分面阴影模式。

### 3. 自然水系选项（海平面 + 顺坡自然河网）
- 支持通过 `sea_level` 开启海平面水域与海岸线（水域自动屏蔽陆地等高线，自动匹配当前柔光或手绘水粉质感）。
- 支持通过 `river_density` 基于 D8 汇流累积 + 连续亚像素梯度流线生成自然弯曲、越往下游越宽的自然河道。

### 4. 二次创作分层与矢量导出（无多余构图元素）
- 支持一键导出面向 Photoshop / Procreate / Figma / Illustrator 的纯素材包（无边框、无指北针、无比例尺）：
  - **高清合图 PNG**（`*_soft_<palette>.png` / `*_hand_drawn_<palette>.png`）
  - **纯底色山影底图 PNG**（`*_base.png`，不含等高线与河道线）
  - **独立透明线稿 PNG**（`*_linework.png`，透明背景，仅含等高线、海岸线与河道）
  - **像素 1:1 对齐的可编辑矢量 SVG**（`*_vectors.svg`，按 `minor-contours` / `major-contours` / `rivers` / `shoreline` 分组）
  - **完整风格参数 JSON**（`*.style.json`，便于随时复现）

### 5. 本地交互式调参工坊（`studio.py`）
- 纯标准库本地 Web 服务，浏览器打开即可使用，支持滚轮缩放、画布拖拽、快速预览/高清原寸切换、载入已有 `.npy` 或随机换图，以及端口被 Windows 保留时自动回退可用端口。

---

## 快速开始

在项目根目录的 PowerShell 中准备虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy matplotlib
```

### 启动交互式调参工坊（推荐）

```powershell
.\.venv\Scripts\python.exe studio.py
```

启动后会自动打开本地浏览器页面，即可实时切换全部 5 套风格、调节水系与光影参数，并一键导出高清合图或分层 + SVG 创作素材。

### 常用命令行

```powershell
# 1. 生成可复现高度场
.\.venv\Scripts\python.exe main.py --seed 20260811 --width 1280 --height 960

# 2. 渲染路线 A（柔光 + 光滑等高线 + 可选水系）
.\.venv\Scripts\python.exe render_terrain_map.py output/20260811/heightmap.npy --with-soft-relief --palette swiss_sage --sea-level 0.28 --river-density 0.50

# 3. 渲染路线 B（硬朗手绘水粉 + 粗粝墨线 + 可选水系）
.\.venv\Scripts\python.exe render_terrain_map.py output/20260811/heightmap.npy --with-hand-drawn --palette ink_gouache --sea-level 0.28 --river-density 0.50

# 4. 运行全量单元测试
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 项目结构

```text
new_start/
├── config.py                  # 地形生成配置对象与参数校验
├── main.py                    # 高度场生成命令行入口
├── studio.py                  # 本地 Web 交互工坊服务（含缓存与分层/SVG 导出）
├── studio/
│   └── index.html             # 双栏交互调参前端页面（零外部依赖）
├── terrain/
│   ├── noise.py               # 二维梯度与分形噪声
│   ├── hydrology.py           # 海平面与自然汇流河网提取
│   ├── analysis.py            # 三角网格与坡面分析
│   └── shaping.py             # 地貌塑形扩展占位模块
├── render/
│   ├── hillshade.py           # 单/多方向山影、O(1) 积分图模糊与多尺度柔光浮雕
│   └── map_renderer.py        # 双美学路线渲染、透明分层 PNG 与矢量 SVG 导出
├── render_contours.py         # 独立等高线渲染脚本
├── render_hillshade.py        # 独立山影渲染脚本
├── render_terrain_map.py      # 独立综合地形图渲染脚本
├── tests/                     # 单元测试套件（56 项）
└── output/                    # 本地生成与导出产物（已由 .gitignore 忽略）
```
