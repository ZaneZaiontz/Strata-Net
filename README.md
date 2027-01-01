<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-net-lockup-dark.svg">
    <img src="app/host/public/brand/strata-net-lockup-light.svg" alt="Strata-Net" width="418">
  </picture>
</p>

<h1 align="center">Strata-Net</h1>

<p align="center"><sub>Strata-Net's mark uses a cyan middle bar so it is not mistaken for upstream Strata's.</sub></p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#one-model-on-two-or-more-pcs">Two or more PCs</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Strata-Net** is a fork of [Strata](https://github.com/Niko1221/Strata) that brings the work of two other forks into
one project: lask3802's [Strata-Link](https://github.com/lask3802/Strata-Link), which splits one model across PCs on a
LAN, and fragtion's [StrataPool](https://github.com/fragtion/StrataPool), whose parts are being added one at a time.
The goal is to run a model on hardware people already have by pooling their PCs, including PCs that are not on the
same network. It is mainly a feasibility project: the first question is whether a split model is usable over home
internet. Today the split runs on a LAN or through a VPN such as Tailscale. A run between two homes has not happened
yet ([what works today](#one-model-on-two-or-more-pcs)). Upstream Strata releases keep being merged in.

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | Compact (11.49 GB · 12 GiB card), Balanced (22.64 GB · 24 GiB card), Ultra (28.08 GB · 32 GiB card) |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB), plus IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5 (and v2)** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL (dual v3.5 + v2), plus extended UD/Q8 catalog |

Built-in companions: **MTP / DFlash-2 drafter** (on by default), **Vision** (dynamic elastic GPU vision across all VRAM sizes), and optional **Loop (2 steps)** adapter.

Every pack starts on a 6 GiB graphics card or a 16 GiB Mac, supports automatic 2-GPU Tensor Parallelism (`TP=2`) on matched NVIDIA cards, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Model guide](docs/QWEN4_35B.md)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · full 4.25-bit MXFP4), Compact (35.53 GiB), plus Kujirachan CHiPS-Abliterated Ultra & Compact |
| **Community GGUF / Safetensors** | Unsloth UD-Q4\_K\_XL (49.72 GiB native MXFP4, streams on 24 GB Macs), Q4\_K\_M, MXFP4\_MOE, Q8\_0, official BF16 + MXFP4 |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB, on by default on supported GPUs) and **Pixtral Vision** (1.62 GiB, native GPU on NVIDIA, AMD, and Apple Silicon).

Starts on an 8 GiB graphics card with RAM or SSD overflow, supports automatic 2-GPU Tensor Parallelism (`TP=2`), continuous text batching (`--parallel 1..4` on CUDA), and up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + shared BF16 (118.0 GiB) or compact IQ4\_NL (33.19 GiB) Engram |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + shared FP8 Engram (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + shared IQ4\_NL Engram (33.19 GiB) |
| **Legacy Hy4.0 `.strata`** | Local SQ-64, SQ-96, SQ-128 packs remain supported |

Built-in companions: **DFly2.1 drafter** (`Q8_0`, on by default) and **Vision** (`mmproj-Q8_0`, 748 MiB). Runs across NVIDIA, AMD, Intel Arc, and Apple Silicon with up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc (Windows), and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [Model guide](docs/DEEPSEEK41.md)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB), plus extended UD catalog |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | CHiPS-Abliterated GSQ-RCO & Unsloth variants |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (`mmproj-Q8_0`, 1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

Built-in sidecars: **DFlash-2 drafter** (0.55 GB) and **Vision** (0.64 GB).

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

<a id="strata-link-one-model-on-two-or-more-pcs"></a>

## One model on two or more PCs

Strata-Net can run one model across your PCs as a pool. The main PC holds the first layers and answers the requests,
and each other PC holds a later range of layers. Each PC loads only its own layers' experts into RAM, and every card
adds room for the expert cache, so a model that does not fit one PC well can fit two. The split is lask3802's remote
stage from Strata-Link: TLS 1.3, with each end checking the other's certificate. The split runs only when you start
a pool. The full guide is [docs/POOLS.md](docs/POOLS.md).

### Start a pool

1. **Serve a model on the main PC.** Install Strata-Net from a clone ([Install](#install)) and serve a model of the
   Qwen3.8-Flash-Next family as you would on one PC.
2. **Open the Pools tab** on the main PC's page and press **Start a pool**.
3. **Add a PC.** Press **+ Add PCs** and send the join line privately to the other PC's owner. That PC needs nothing
   set up first. Either clone the repo and join from its top folder:

   ```sh
   git clone https://github.com/ZaneZaiontz/Strata-Net
   cd Strata-Net
   .\stratanet.cmd join strata-net:...    # Windows
   ./stratanet join strata-net:...        # Linux
   ```

   Or download `stratanet-install.ps1` (Windows) or `stratanet-install.sh` (Linux) from the
   [releases page](https://github.com/ZaneZaiontz/Strata-Net/releases) and run it with the `strata-net:...` part of
   the line:

   ```sh
   powershell -ExecutionPolicy Bypass -File stratanet-install.ps1 strata-net:...    # Windows
   sh stratanet-install.sh strata-net:...                                            # Linux
   ```

   The join installs what a member needs (Python if it is missing, the engine and NVIDIA's CUDA libraries, no model)
   and starts the PC's agent now and at each login. On Linux it may ask for your password once, to install Python. On
   Windows it prints one firewall rule to run as administrator. A Mac cannot join yet.
4. **Approve it.** The new PC shows a short code such as `otter-maple-42`, and the Map shows the same code beside it.
   Press **Approve** when they match.
5. **Pick the layout.** **Test and find the fastest setup** measures the PCs and loads the fastest layout it finds.
   Or set it by hand on the Map: give a PC more or fewer layers, or drag a border on the strip, then press **Apply**.
   Layers a PC lacks are copied to it from the main PC, with nothing to press.

![The Map on the Pools tab](docs/img/pools/map.png)
The Map, with made-up PCs: the **+ Add PCs** box is open, two PCs serve and two wait on standby.

**A pool of one PC** is the main PC alone. When the model is larger than its RAM, it reads the rest from its drive,
which is slower.

Measured on two Linux PCs on a wired LAN, with a 10 GB card and a 12 GB card and a Qwen3.8-Flash-Next model split at
layer 30 of 48: **63 to 71 tok/s** on the two PCs, and **34 tok/s** on the main PC alone with part of the model read
from its drive. A slow worker or link can make a pool slower than one PC: in lask3802's runs a 3080 with a 3070 under
WSL2 decoded short prompts at 36.2 tok/s, against 39.9 for the 3080 alone
([measurements](docs/remote-stage/ENGINEERING.md#three-pcs-rvn-iq3_s-2026-10-09)).

### Commands on a member PC

| Command | What it does |
| --- | --- |
| `stratanet join strata-net:...` | Join a pool and start the agent now and at each login |
| `stratanet status` | Show this PC's pool, agent, limits, data folder and engine |
| `stratanet limit --max-vram GB --max-ram GB` | Cap what this PC lends the pool (0 takes a cap away) |
| `stratanet pause` | Stop the agent, and its start at login |
| `stratanet resume` | Start it again, now and at login |
| `stratanet leave` | Pause, and stop taking orders from the pool's main PC |
| `stratanet update` | Get the newest engine, and the newest code in a git checkout |
| `stratanet model FILE.gguf` | On the main PC: write the run config that serves a NemoChonk GGUF file |

In a clone, use `./stratanet` (Linux) or `.\stratanet.cmd` (Windows) until the first join puts `stratanet` on your
PATH. On Windows, open a new terminal after that join.

### On a LAN or through a VPN

On a LAN the steps above are all there is. The pool is managed on the main PC, or from a PC on its LAN once the main
PC's server listens there ([how](docs/POOLS.md#who-manages-the-pool)).

Over the internet each PC needs an address the others can reach: a VPN such as Tailscale, or ports you forward
yourself. Strata-Net opens no port on a router. Put the main PC's VPN address in **Other address** before you press
**+ Add PCs**. Off the LAN the PCs pass data at half precision, which halves the bytes. A link that Tailscale relays works, but it is
slow. A run between two homes has not happened yet.

What has been run, and what has not:

| | |
| --- | --- |
| **Run by Strata-Link** (lask3802) | NVIDIA cards only (RTX 2080 Ti, 3080, 3070) on two and three PCs; a Linux main PC; Linux, Windows 11 and WSL2 workers; 1 GbE and 10 GbE links |
| **Run by Strata-Net** | Two Linux PCs with NVIDIA cards on a wired LAN; a Linux PC with an AMD card and an engine built for it; a Windows PC as a member; a link slowed to 15 ms and 20 Mbit/s each way; a link relayed by Tailscale; Qwen4-35B-A3B on the two NVIDIA PCs |
| **Reported by a user** | An RTX 5070 main PC with a Radeon 8060S worker, both on Windows, over USB4, on 0.1.45.3-link.1 ([report](https://github.com/Niko1221/Strata/pull/1748#issuecomment-6332714185)). A Windows AMD engine has no TLS now, so it cannot take part |
| **Not run** | A pool between two homes, an AMD main PC, a Windows main PC, models other than Qwen3.8-Flash-Next and Qwen4-35B-A3B |
| **Not supported** | Intel cards (the SYCL engine has no remote stage) and a Mac (the Metal engine refuses it) |

A pool serves one model, one request at a time, and its model cannot be changed from the page. A PC that drops in the
middle of an answer is waited for, and the answer carries on once it is back
([details](docs/REMOTE_STAGE.md#a-pc-drops-in-the-middle-of-an-answer)). One Link change applies on one PC too: on
NVIDIA, a layer's CPU experts join one layer later (+15.2% decode on an RTX 3080, the answers differ slightly;
`STRATA_VERIFY_DEFER_CPU=0` turns it off, [details](docs/DETAILS.md)).

Setting up a split by hand, the measurements and the limits: [docs/REMOTE_STAGE.md](docs/REMOTE_STAGE.md). This
fork's releases: [ZaneZaiontz/Strata-Net](https://github.com/ZaneZaiontz/Strata-Net/releases).

## Install

The app and the commands below install upstream Strata, which has no pools. For Strata-Net, clone this repository and
run `START-HERE.bat` on Windows or `./setup.sh` on Linux ([steps](docs/SOURCE_INSTALL.md)). Setup downloads the engine
from this fork's releases. To lend a PC to someone's pool, the join is all you need ([step 3](#start-a-pool)).

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Files: `Strata-0.2.48-windows-x64-setup.exe` · `Strata-0.2.48-linux-x86_64.AppImage` · `Strata-0.2.48-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

Two or three cards of the same make in one PC can share a model ([multi-GPU](docs/MULTI_GPU.md)); across PCs, see
[two or more PCs](#one-model-on-two-or-more-pcs).

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

## Credits

- **Strata** is by [Niko1221](https://github.com/Niko1221) and the Strata contributors:
  [Niko1221/Strata](https://github.com/Niko1221/Strata). Strata-Net is built on it. Model and library credits:
  [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits).
- **The remote stage** is by [lask3802](https://github.com/lask3802): the split across PCs and everything built on it,
  including its TLS, the node agent, `stage_ship`, the tuner, checkpoints, parking and session files. It was proposed
  upstream as [PR #1748](https://github.com/Niko1221/Strata/pull/1748), and this fork comes from
  [lask3802/Strata-Link](https://github.com/lask3802/Strata-Link).
- **Later from Strata-Link**, also by lask3802: the opt-in RTX 3080 / 2080 Ti tables for MTP checks
  (`STRATA_MMVQ_IL_EXT=1`), the drafter wait fix in `--pipeline-windows 2`, `after_unload` after a crashed engine,
  and the PCIe check on a worker without layer 0.
- **From [StrataPool](https://github.com/fragtion/StrataPool)**, by [fragtion](https://github.com/fragtion): the
  layer-major prompt-reading fix for 256-expert models; the split planner (`engine/src/net/stage_split.cpp`), which
  picks where to cut the model from each PC's free memory and GPU speed; and the Windows build fixes (`/bigobj` for
  MSVC, and the compiler probe without debug records for the engine and the image generator). A row format for each
  stream on the link is StrataPool's idea too; Strata-Net built its own on Link's protocol. More of StrataPool is
  being added one part at a time, and each part is credited here when it lands.
- **The NemoChonk GGUF engine** is by [Ruben Torney](https://github.com/RubenTorney) and contributors, from upstream
  [PR #10138](https://github.com/Niko1221/Strata/pull/10138) (MIT). Its split across PCs is Strata-Net's, built on
  lask3802's remote stage.
- **A pool PC on several graphics cards** builds on upstream Strata's layer split (Niko1221 and the Strata contributors,
  MIT) and lask3802's remote stage (Strata-Link). The ideas of local cards plus a network stage in one program, and of
  cutting only a PC's own layers, come from [Project Maya](https://github.com/mw00/project-maya) (MIT, Peasant Smith
  and the Project Maya contributors). No Project Maya code is used for this.
- **The Qwen 4 engine in this fork's releases** is this fork's engine, upstream Strata's with the remote stage added,
  compiled for Qwen4-35B-A3B's shape; the model is by Qwen, the recipe of the GGUF quants is Unsloth's, and no model
  file is shipped.
- **The real events while a long prompt is read** are by [suifei](https://github.com/suifei), from upstream
  [PR #4340](https://github.com/Niko1221/Strata/pull/4340) (closed unmerged), ported by way of StrataPool.
- [YukihiroHemmi](https://github.com/YukihiroHemmi) (Arinko) read the link's code while building a SYCL worker, and
  [their report](https://github.com/Niko1221/Strata/pull/1748#issuecomment-6138154786) led to the frame-size hardening
  ([details](docs/remote-stage/ENGINEERING.md#a-readers-report-what-a-peer-can-make-a-process-do-2026-10-13)).
- [edowadolui-lab](https://github.com/edowadolui-lab) ran a Radeon 8060S worker with an RTX 5070 main PC and
  [reported it](https://github.com/Niko1221/Strata/pull/1748#issuecomment-6332714185).
- [ZaneZaiontz](https://github.com/ZaneZaiontz) maintains this fork and merges upstream releases into it, and wrote
  the slow-link and recovery changes and the planner's link costs.

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<a href="https://github.com/wengzhiwen"><img src="https://images.weserv.nl/?url=github.com/wengzhiwen.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="wengzhiwen" title="wengzhiwen"></a>
<a href="https://github.com/philosopherkk"><img src="https://images.weserv.nl/?url=github.com/philosopherkk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="philosopherkk" title="philosopherkk"></a>
<a href="https://github.com/hassanhabib"><img src="https://images.weserv.nl/?url=github.com/hassanhabib.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hassanhabib" title="hassanhabib"></a>
<a href="https://github.com/tori3ama"><img src="https://images.weserv.nl/?url=github.com/tori3ama.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tori3ama" title="tori3ama"></a>
<a href="https://github.com/ChihweiLHBird"><img src="https://images.weserv.nl/?url=github.com/ChihweiLHBird.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ChihweiLHBird" title="ChihweiLHBird"></a>
<a href="https://github.com/tinokahnefend"><img src="https://images.weserv.nl/?url=github.com/tinokahnefend.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tinokahnefend" title="tinokahnefend"></a>
<a href="https://github.com/Sabatha781"><img src="https://images.weserv.nl/?url=github.com/Sabatha781.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Sabatha781" title="Sabatha781"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

