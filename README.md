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
