# VLM on Edge — Market Research & Engineering Guide (December 2026)

> **Snapshot date:** December 2026  
> **Scope:** Full-market engineering research on running **Vision-Language Models (VLMs)** directly on edge hardware — spanning models, silicon/accelerators, inference runtimes, compression techniques, benchmarks, and production architecture patterns.

---

## Executive Summary

By late 2026, on-device multimodal AI has crossed a practical inflection point: **256M–4B parameter VLMs** now execute reliably inside **2 GB–8 GB memory budgets** across single-board computers, NPU add-in cards, smartphones, industrial gateways, and autonomous robots.

Four structural shifts define the December 2026 market:

1. **Sub-5B Edge Models Match Prior-Generation 70B+ Baselines on Targeted Tasks:** Open-weight releases such as **Gemma 4 (E2B / E4B)**, **Qwen3-VL (2B / 4B / 8B)**, **Liquid LFM2.5-VL (450M / 3B)**, **SmolVLM2 (256M–2.2B)**, **Ministral 3 (3B / 8B / 14B)**, **InternVL3.5**, **Moondream**, and **MiniCPM-V / MiniCPM-o 4.5–4.7** have shifted the edge question from *"can a small model see?"* to *"how fast can it execute OCR, spatial grounding, tool calling, or live video reasoning offline?"*
2. **Dedicated On-Accelerator RAM Solved the SBC Wall:** Hardware like the **Raspberry Pi AI HAT+ 2 (Hailo-10H, 40 INT4 TOPS, 8 GB dedicated LPDDR4X, \$130 MSRP)**, **Rockchip RK182X coprocessors** (stacked on-chip DRAM), and **Axelera Metis M.2 Max** (up to 16 GB RAM) decouple VLM inference from host SBC memory.
3. **Memory Bandwidth & Visual Token Count Dominate Real Latency:** Peak TOPS rarely predicts edge VLM speed. Decode throughput scales primarily with **memory bandwidth (GB/s)**, while **Time-to-First-Token (TTFT)** is governed by vision-encoder resolution and the number of visual tokens injected into prefill.
4. **Hybrid & Dual-System Architectures Rule Production:** Real-time edge systems (robotics, drones, industrial inspection, smart cameras) rarely run a VLM on every frame at 30+ FPS. Production deployments pair a high-FPS detector (**YOLO / traditional CV** at 30–100+ Hz) with an event-triggered **Edge VLM** (1–5 Hz) or a **System 1 / System 2 VLA** loop (**SmolVLA**, **NVIDIA Isaac GR00T N1**).

---

## Repository Map

| Document | Focus | Key Takeaways |
| :--- | :--- | :--- |
| [01 — Edge VLM Models](research/01-edge-vlm-models.md) | Model families (256M–14B + compact MoE) | Sizes, licenses, modalities (image/video/audio), strengths, and ideal edge tiers |
| [02 — Edge Hardware Platforms](research/02-edge-hardware-platforms.md) | SBCs, NPUs, Jetson, Industrial, Client/Mobile | Specs, TOPS, memory bandwidth, TDP, pricing, and VLM suitability |
| [03 — Runtimes & Optimization](research/03-runtimes-and-optimization.md) | Inference engines & compression | `llama.cpp`, Ollama, TensorRT Edge-LLM, Hailo, RKLLM, OpenVINO, MLX, LiteRT, quantization (INT4/FP4/AWQ), token pruning, KV cache |
| [04 — Architectures & Selection Guide](research/04-architectures-and-selection-guide.md) | Decision matrices & system design | Use-case-to-stack mapping, memory sizing rules, YOLO+VLM cascade, robotics VLA patterns |
| [05 — Benchmarks & Sources](research/05-benchmarks-and-sources.md) | Verified numbers & source index | Published throughput (tok/s), latency observations, benchmarking methodology, and primary references |

---

## At-a-Glance Edge VLM Stack (December 2026)

```mermaid
flowchart LR
    subgraph Input["Edge Sensor Input"]
        CAM["Camera / Video Stream"]
        AUD["Audio / Prompt"]
    end

    subgraph FastPath["Fast Path (30-100+ Hz, Optional)"]
        DET["Detector / Tracker\n(YOLO, Motion, ROI Crop)"]
    end

    subgraph Runtime["Edge VLM Runtime"]
        VE["Vision Encoder +\nToken Compression"]
        LLM["Quantized LLM Decoder\n(INT4 / FP4 / AWQ)"]
        KV["KV Cache Manager"]
    end

    subgraph Silicon["Edge Silicon Tiers"]
        SBC["SBC + NPU\n(RPi 5 + Hailo-10H, RK3588+RK182X)"]
        EMB["Embedded GPU / Industrial\n(Jetson Orin/Thor, Dragonwing, Metis)"]
        DEV["Client & Mobile\n(Apple Silicon, Core Ultra, Ryzen AI, Phones)"]
    end

    CAM --> DET
    DET -->|"Event / Keyframe + BBox"| VE
    CAM -->|"Direct Frame"| VE
    AUD --> LLM
    VE --> LLM
    LLM <--> KV
    Runtime --> Silicon
```

---

## Quick Decision Matrix

| Scenario | Top Model Picks | Recommended Hardware | Primary Runtime |
| :--- | :--- | :--- | :--- |
| **Ultra-low-cost SBC / Smart Camera (under \$250)** | Qwen2-VL-2B, SmolVLM2 (500M–2.2B), Moondream 0.5B, LFM2.5-VL-450M | Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H) or Jetson Orin Nano Super | Hailo-Ollama / HEF, `llama.cpp`, TensorRT Edge-LLM |
| **Documents, OCR & Multilingual Extraction** | Qwen3-VL (2B / 4B / 8B), Granite Vision / Docling, NVIDIA Nemotron Parse | Jetson Orin NX Super (16 GB), Intel Core Ultra, Apple Silicon | `llama.cpp` / Ollama, OpenVINO GenAI, MLX-VLM, vLLM |
| **Mobile Apps (iOS / Android) & Audio-Visual** | Gemma 4 (E2B / E4B), Gemma 3n, FastVLM (0.5B / 1.5B), LFM2.5-VL | Snapdragon 8 Elite / Gen 5, Dimensity 9500, Apple A18/A19 | LiteRT-LM, ExecuTorch, MLC-LLM, CoreML / MLX |
| **Zero-Install Browser / Client-Side** | SmolVLM2 (256M / 500M), FastVLM-0.5B, Moondream | Any WebGPU-capable laptop / mobile browser | Transformers.js (WebGPU) |
| **Industrial Multi-Camera / High-Throughput Edge** | Qwen3-VL-8B, InternVL3.5 (4B–8B), Ministral 3 (8B / 14B) | Jetson AGX Thor (128 GB), Qualcomm Dragonwing IQ-9075, Axelera Metis M.2 Max | TensorRT Edge-LLM / vLLM, Qualcomm QAIRT / Genie, Axelera Voyager SDK |
| **Live Full-Duplex Video + Voice Assistant** | MiniCPM-o 4.5 (~9B), Gemma 4 E4B | Apple M4/M5, Jetson Orin NX 16GB / AGX Thor, Ryzen AI Max | MLX-VLM, `llama.cpp`, TensorRT Edge-LLM |
| **Robotics & Embodied Control (VLA)** | SmolVLA (450M), NVIDIA Isaac GR00T N1, YOLO + Edge VLM cascade | Jetson Orin NX / AGX Thor, Dragonwing IQ-9075 | TensorRT Edge-LLM, ROS 2 + async policy server |

---

## Methodology & Maintenance Notes

- **Verification discipline:** Specifications, releases, pricing, and benchmark figures in this repository are grounded in vendor documentation, published papers, and verified community benchmarks as of **December 2026**.
- **Comparing numbers fairly:** Always check **precision** (FP16 vs INT8 vs INT4/FP4), **input image resolution / token count**, **concurrency**, and **power mode (W)** before comparing throughput across platforms.
- **License notice:** Model licensing varies across families (e.g., Apache 2.0 for Gemma 4, SmolVLM2, and Ministral 3 vs. custom or research-weighted licenses on certain checkpoints). Always verify the exact model card on Hugging Face before commercial deployment.

---

## Author

Curated by **Claudiu Șpan** ([Mr-Span](https://github.com/Mr-Span)) — Applied AI, Computer Vision, Automation & Autonomous Systems.
