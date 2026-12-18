# 05 — Verified Benchmarks & Reference Index (December 2026)

This document aggregates **published, verifiable performance figures** from vendor benchmarks and documented community tests as of December 2026, along with a benchmarking rubric and curated primary sources.

> **Benchmark hygiene warning:** Edge VLM speed varies dramatically with **input image resolution**, **number of visual tokens**, **quantization format** (FP16 vs. INT4 vs. FP4), **runtime engine** (Hugging Face Transformers vs. `llama.cpp` vs. TensorRT Edge-LLM / vLLM), **prompt length**, and **power mode (TDP)**. Always treat cross-vendor numbers as directional ranges until profiled on your exact workload.

---

## 1. Consolidated Edge VLM Throughput Reference

### A. NVIDIA Jetson AGX Thor (T5000, 128 GB, JetPack 7.0, TensorRT / vLLM)
*Source: Official NVIDIA Jetson AGX Thor multimodal benchmarks.*

| Model | Concurrency 1 (Single Stream) | Concurrency 8 (Aggregate Throughput) |
| :--- | :--- | :--- |
| **Qwen2.5-VL 3B** | **~71.7 tok/s** | **~356.9 tok/s** |
| **Qwen2.5-VL 7B** | **~45.0 tok/s** | **~252.0 tok/s** |
| **Llama 3.2 11B Vision** | **~26.3 tok/s** | **~69.6 tok/s** |

### B. NVIDIA Jetson Orin Nano Super (8 GB Shared, 102 GB/s, 25 W Mode, JetPack 6.2)
*Source: NVIDIA Jetson AI Lab / community FP4 & INT4 baselines.*

| Model | Precision / Stack | Observed Decode Throughput | Notes |
| :--- | :--- | :--- | :--- |
| **PaliGemma 2 (3B)** | FP4 (HF Transformers) | **~21.6 tok/s** | Fits comfortably inside 8 GB budget |
| **SmolVLM (2B)** | FP4 | **~12.9 tok/s** | Strong efficiency for video/multi-frame tasks |
| **InternVL2.5 (4B)** | FP4 | **~5.1 tok/s** | Tight VRAM margin on 8 GB shared |
| **Qwen2-VL (2B)** | Standard baseline | **~4.4 tok/s** | Higher speeds achievable via optimized TensorRT Edge-LLM / `llama.cpp` |
| **VILA 1.5 (8B) / LLaVA 1.6 (7B)** | INT4 MLC/Transformers | **~0.6 – 1.1 tok/s** | Memory-ceiling bound on 8 GB; use 16 GB Orin NX for 7B+ |

### C. Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H, 40 INT4 TOPS, 8 GB Dedicated RAM)
*Source: Raspberry Pi / Hailo documentation and community benchmarks (Jan–Dec 2026).*

| Workload | Runtime / Format | Observed Performance | Notes |
| :--- | :--- | :--- | :--- |
| **1.5B–2B SLMs** (Llama 3.2 / Qwen) | `hailo-ollama` / compiled HEF | **~8 – 60 tok/s** (varies by quant, context length, PCIe gen) | Zero host RAM pressure on Raspberry Pi 5 |
| **Qwen2-VL-2B** | Hailo GenAI Model Zoo (HEF) | **Seconds per visual query** (practical local streaming cadence) | Massive speedup vs. bare Pi 5 CPU (which stalls into minutes) |

### D. Apple Silicon (M3 / M4 Series, Unified Memory)
*Source: `llama.cpp` Metal & MLX-VLM community benchmarks.*

| Workload | Precision / Engine | Vision Encoding (TTFT) | Decode Speed |
| :--- | :--- | :--- | :--- |
| **2B–4B VLMs** (Qwen2.5-VL-3B, MiniCPM-V) | Q4_K_M (`llama.cpp` / Ollama / MLX) | **~200 – 600 ms** (image-size dependent) | **~35 – 60 tok/s** |

### E. Robotics VLA Control Frequencies (Reference)
*Source: NVIDIA Isaac GR00T & Hugging Face SmolVLA publications.*

| System | Target Hardware | Action Output Frequency |
| :--- | :--- | :--- |
| **NVIDIA Isaac GR00T N1 Series** | Jetson AGX Thor / RTX edge servers | **28 – 40 Hz** (System 1 action head) |
| **SmolVLA (450M)** | Consumer GPU / edge robotics compute | Real-time async control decoupling System 2 VLM from high-rate motor execution |

---

## 2. How to Benchmark Your Own Edge VLM Pipeline

When evaluating candidate models and hardware internally, log these **seven metrics** together:

1. **TTFT (Time-to-First-Token, ms):** Broken down into *image preprocessing + vision encoder* vs. *LLM prompt prefill*.
2. **Decode Rate (tokens/sec):** Measured at realistic output lengths (e.g., 64–256 tokens for JSON inspection payloads).
3. **End-to-End Frame-to-Action Latency (ms):** Total wall-clock time from camera frame capture to parsed application result.
4. **Peak & Sustained RAM / VRAM (GB):** Including OS, camera pipeline, KV cache at max context, and vision projector.
5. **Sustained Power (W) & Thermal Throttling:** Measured after **15+ minutes** of continuous inference, not just the first 5 prompts.
6. **Task Accuracy Under Quantization:** Evaluate *after* INT4/FP4 conversion on your domain dataset (OCR character error rate, bounding-box IoU, JSON schema validity rate).
7. **Cold-Start Load Time (s):** Critical for battery-powered robots, drones, and serverless edge containers.

---

## 3. Primary Sources & Ecosystem References (As of December 2026)

### Model Families & Research Papers
- **Google Gemma 4 & Gemma 3n:** Google DeepMind Blog & Hugging Face model cards (Apache 2.0 E2B/E4B/12B/26B-MoE/31B)
- **Alibaba Qwen3-VL / Qwen3.5 / Qwen2.5-VL:** Qwen official releases, Hugging Face, arXiv technical reports
- **Hugging Face SmolVLM2 & SmolVLA:** Hugging Face Blog, LeRobot ecosystem, arXiv (`SmolVLA`)
- **Apple FastVLM:** Apple Machine Learning Research (CVPR, `FastViTHD` hybrid vision encoder)
- **OpenGVLab InternVL3.5 & InternVL-U:** OpenGVLab GitHub & arXiv (Cascade RL, Visual Resolution Router, DvD)
- **Liquid AI LFM2-VL & LFM2.5-VL:** Liquid AI official announcements & arXiv papers
- **M87 Labs Moondream (0.5B / 2 / 3 Preview):** `moondream.ai` & Hugging Face
- **OpenBMB MiniCPM-V 4.5/4.7 & MiniCPM-o 4.5:** OpenBMB GitHub, Hugging Face & arXiv (*Omni-Flow*)
- **Mistral AI Ministral 3 (3B / 8B / 14B):** Mistral AI official release notes (Apache 2.0)
- **Microsoft Phi-4-multimodal:** Microsoft Research & NVIDIA NIM/model cards
- **DeepSeek-VL2:** DeepSeek-AI GitHub & arXiv
- **IBM Granite Vision & Granite-Docling:** IBM Research & Hugging Face
- **NVIDIA Nemotron Nano V2 VL, Nemotron Parse & Isaac GR00T N1:** NVIDIA Developer & GitHub

### Hardware & Inference Runtimes
- **NVIDIA Jetson AGX Thor, Orin Nano Super, Orin NX Super & DGX Spark (GB10):** NVIDIA Developer Docs, Jetson AI Lab, TensorRT Edge-LLM GitHub
- **Raspberry Pi AI HAT+ 2 (Hailo-10H):** Raspberry Pi official documentation, Hailo Developer Zone & GenAI Model Zoo
- **Rockchip RK3588 & RK1820/RK1828:** Rockchip RKLLM-Toolkit & RKNN documentation
- **Qualcomm Dragonwing IQ-9075 & Snapdragon:** Qualcomm AI Hub, QAIRT & Genie documentation
- **Axelera Metis & Metis M.2 Max:** Axelera AI product specifications & Voyager SDK
- **Cross-Platform Runtimes:** `llama.cpp` (`llama-mtmd`), Ollama, OpenVINO GenAI, Apple MLX / `mlx-vlm`, Google LiteRT-LM / MediaPipe, Meta ExecuTorch, MLC-LLM, Hugging Face `Transformers.js` (WebGPU), vLLM, SGLang
- **Compression & Pruning Research:** AWQ, Modality-Aware PTQ (CVPR), VisionTrim, VisCache (ACL), JSQKV
