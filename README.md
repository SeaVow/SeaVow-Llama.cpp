# SeaVowLLama.cpp

基于 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/518320e0f0eaa90701a88be585473e096d24e3b7) 的研究分支，重点是 **低显存 KV Cache、CUDA 注意力和 MoE 推理**。此目录包含完整引擎和研发工具，直接从仓库根目录构建。模型文件需自行提供。

**[源码导航与来源](docs/seavow-source-map.md) · [6 份 AP-Pro 配方](profiles/README.md) · [研发手册](docs/kv-cache-quantization-rd-handbook.md) · [评测与探针](_ppl/README.md) · [公开实验结果](research/results/)**

### Windows CUDA 快速开始

**双击根目录的 [SeaVow-CUDA.cmd](SeaVow-CUDA.cmd) 即可编译。** 脚本自动加载 Visual Studio x64 环境、读取第 0 张 NVIDIA 显卡的计算能力，生成本机 Release 版本。完成后打开 `build\bin`。保留其中的 DLL；重复双击会增量编译。

首次使用需安装：

- Visual Studio 或 Build Tools，选择「使用 C++ 的桌面开发」，包含 MSVC x64、Windows SDK、C++ CMake 工具（提供 Ninja）。也可将独立安装的 CMake、Ninja 加入 `PATH`。
- NVIDIA 驱动和与显卡、MSVC 兼容的 CUDA Toolkit（包含 `nvcc` 和 cuBLAS）。本机验证环境：RTX 5060 Laptop、CUDA 13.3、MSVC 19.51、CMake 4.4。

安装好工具链后，保留整个源码目录即可离线编译，无需 Git 历史、其他 llama.cpp 仓库、模型、Python、Node.js 或预编译 DLL。默认关闭 Web UI、OpenSSL 和 ccache。源码 ZIP 没有 `.git` 时，版本可能显示 `unknown`。

**默认输出**：`llama-cli`、`llama-server`、`llama-bench`、`llama-perplexity`、`llama-quantize`、`llama-imatrix`、`llama-gguf-split`、`llama-tokenize` 及配套 DLL。普通 PowerShell 也可直接调用：

```powershell
.\SeaVow-CUDA.cmd -Jobs 4                  # 编译 8 个程序，不暂停等待按键
.\SeaVow-CUDA.cmd -Jobs 4 -Probes          # 同时编译 5 个研发探针
.\SeaVow-CUDA.cmd -Arch 120 -Build build-120  # 指定目标 GPU（12.0）和独立输出目录
.\build\bin\llama-cli.exe --help
```

显卡型号、CPU 或工具链改变时，使用新的 `-Build` 目录。默认 4 路并行，内存紧张时改用 `-Jobs 2`。若 VS 安装在自定义位置且未识别，可设置 `$env:SEAVOW_VCVARS` 为 `vcvars64.bat` 的完整路径。运行时需要 VC++ x64 运行库、NVIDIA 驱动和匹配版本的 cuBLAS；CUDA 13 的 DLL 通常位于 `%CUDA_PATH%\bin\x64`。详见[构建脚本](scripts/seavow-cuda.ps1)。

<details>
<summary>手动构建四个核心程序（可选）</summary>

在已加载 Visual Studio x64 开发环境的 PowerShell 中运行。以下为 RTX 5060 Laptop（CC 12.0）示例；其他 GPU 应更改 `CMAKE_CUDA_ARCHITECTURES`。关闭 ccache 可避免部分 Windows 环境中 NVCC 无法识别 `@...tmp` 参数文件。

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CCACHE=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build build -j 12 --target llama-cli llama-server llama-bench llama-perplexity
.\build\bin\llama-cli.exe --help
```

</details>

### 运行示例

使用原生 28 层 MiniCPM5 NanoPlus V2.1 和对应的 RAT 配方示例：

```powershell
$model = '.\models\MiniCPM5-15B-A2.5B-APEX-I-NanoPlus-V2.1.gguf'
$env:GGML_CUDA_FA_WHOLE_TILES = '1'
.\build\bin\llama-server.exe -m $model -ngl 99 -fa on --device CUDA0 -fit off -ot 'token_embd.weight=CUDA0' -c 8192 -b 512 -ub 512 -np 1 --host 127.0.0.1 --port 8080 --no-webui --ap-profile .\profiles\minicpm5-rat.json
```

普通 HRS 可改用 `-ctk hrs_rat -ctv hrs_rat`。文件配方与旧 `-ap` 预设互斥。可选实验开关需在启动进程前设置：`GGML_CUDA_HRS_GQA=1` 尝试长上下文共享解包，`GGML_CUDA_MOE_SCHEDULE=adaptive` 启用符合条件的专家调度；默认分别为关闭和 `stock`。

### MiniCPM5 单卡实测范围

RTX 5060 Laptop，单槽 c32768。PPL 是三份文本各末尾 384 个真实 token 的合并困惑度；解码为 32640 输入、生成 32 个 token 的服务中位数。量化项使用实验 GQA 路径。显存只计算 KV 实配，不是整卡峰值。三档均节省 KV 显存，但当前 32K 解码仍慢于 f16。

| KV | 实配 MiB | 后缀 PPL ↓ | KLD ↓ | 解码 token/s ↑ |
|---|---:|---:|---:|---:|
| f16 | 896.00 | 4.6823 | 0 | 47.55 |
| AP-ORI-Pro | 363.01 | 4.7112 | 0.00785 | 41.13 |
| AP-RAT-Pro S10 | 251.01 | 4.7852 | 0.03791 | 36.79 |
| AP-VEM-Pro | 189.01 | 5.0981 | 0.15681 | 37.23 |

详见[分篇质量](research/results/moe_gpu/tail-lut/by-text.csv)与[配对测速](research/results/moe_gpu/gqa-lut/matched.csv)。保留上游 [MIT 许可](LICENSE)、[作者信息](AUTHORS)与各依赖授权。下文是上游项目说明，其中的版本徽章、下载地址和发布流程属于上游。

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
