English | [简体中文](#简体中文)

# facegrep

A single-binary, CPU-only Rust CLI tool for indexing local image collections and searching where a face appears.

## Usage

First, fetch the default open-licensed ONNX models (YuNet + SFace):

```bash
facegrep models fetch
```

Index a directory of images into a local SQLite database (incremental on re-runs):

```bash
facegrep index ./photos --db faces.db --store-thumbs
```

Search for a face and optionally output a side-by-side comparison grid (or `--json` for scripts):

```bash
facegrep search ./query.jpg --db faces.db --top 10 --out matches.jpg
```

Inspect index metadata, model profile, and face counts:

```bash
facegrep info --db faces.db
```

Run `facegrep --help` or `facegrep <subcommand> --help` for full options.

## Models & Licensing

Models are pluggable via TOML profiles (`--profile <name|path>`). facegrep does not bundle any model weights or real face data in this repository.

**sface** (default) — YuNet (MIT) + SFace (Apache-2.0, 128-d) from OpenCV Zoo. Clean licensing for open-source and commercial use; downloaded on demand via `facegrep models fetch`.

**buffalo_l** (high accuracy) — SCRFD (`det_10g.onnx`) + ArcFace (`w600k_r50.onnx`, 512-d) from InsightFace. Weights are restricted to non-commercial research use only; this repository does not distribute or auto-download them. Obtain the files yourself, place them in your models directory (or pass `--models-dir`), and run with `--profile buffalo_l`.

## Roadmap

v0.2: Video indexing (via external ffmpeg) with temporal burst deduplication.

## Runtime library

facegrep loads ONNX Runtime dynamically at runtime. Release tarballs ship
`libonnxruntime.so` next to the `facegrep` binary, and the binary finds it
there automatically; set `ORT_DYLIB_PATH` to use a different library. When
building from source, provide an ONNX Runtime 1.31.x `libonnxruntime.so` the
same way (next to the built binary, on the loader path, or via
`ORT_DYLIB_PATH`).

## License

Dual-licensed under MIT or Apache-2.0, at your option.

Author: Donglu Huang (donglua)

---

## 简体中文

一个单二进制、仅使用 CPU 的 Rust 命令行工具，用于为本地图片集合建立索引，并搜索某张人脸出现的位置。

### 使用方法

首先，获取默认的开放许可 ONNX 模型（YuNet + SFace）：

```bash
facegrep models fetch
```

将一个图片目录索引到本地 SQLite 数据库中（重复运行时为增量索引）：

```bash
facegrep index ./photos --db faces.db --store-thumbs
```

搜索一张人脸，并可选择输出并排对比图（或使用 `--json` 供脚本调用）：

```bash
facegrep search ./query.jpg --db faces.db --top 10 --out matches.jpg
```

查看索引元数据、模型配置和人脸数量：

```bash
facegrep info --db faces.db
```

运行 `facegrep --help` 或 `facegrep <subcommand> --help` 查看完整选项。

### 模型与许可

模型可通过 TOML 配置文件插拔（`--profile <name|path>`）。facegrep 不在本仓库中打包任何模型权重或真实人脸数据。

**sface**（默认）— YuNet (MIT) + SFace (Apache-2.0, 128-d)，来自 OpenCV Zoo。许可证清晰，可用于开源和商业用途；通过 `facegrep models fetch` 按需下载。

**buffalo_l**（高精度）— SCRFD (`det_10g.onnx`) + ArcFace (`w600k_r50.onnx`, 512-d)，来自 InsightFace。其权重仅限非商业研究使用；本仓库不分发、也不自动下载这些权重。请自行获取文件，将其放入你的模型目录（或传入 `--models-dir`），并使用 `--profile buffalo_l` 运行。

### 路线图

v0.2：视频索引（通过外部 ffmpeg 实现），并进行时序连拍去重。

### 运行时库

facegrep 在运行时动态加载 ONNX Runtime。发布压缩包会将
`libonnxruntime.so` 与 `facegrep` 二进制文件放在一起，二进制文件会自动在该位置找到它；如需使用其他库，可设置 `ORT_DYLIB_PATH`。从源码构建时，请以同样方式提供 ONNX Runtime 1.31.x 的 `libonnxruntime.so`（放在构建出的二进制文件旁边、位于加载器路径中，或通过
`ORT_DYLIB_PATH` 指定）。

### 许可证

双许可：MIT 或 Apache-2.0，任选其一。

作者：Donglu Huang (donglua)
