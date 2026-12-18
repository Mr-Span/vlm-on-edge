# 03 — Edge VLM Inference Runtimes & Optimization Techniques (December 2026)

Hardware capabilities mean little without a runtime that efficiently coordinates the **two halves of a VLM**:
1. **Vision Encoder + Projector** (ViT / hybrid CNN-ViT + MLP/resampler producing visual embeddings)
2. **Autoregressive Language Decoder** (transformer or hybrid linear-attention LLM with KV cache)

---

## 1. Edge Inference Runtimes Landscape

| Runtime / Engine | Primary Target Hardware | Model Format | Multimodal / VLM Maturity | Best Fit |
| :--- | :--- | :--- | :--- | :--- |
| **`llama.cpp` (`llama-mtmd`)** | CPU (x86/ARM), Metal, CUDA, Vulkan, SYCL | GGUF + mmproj | **High** — supports Qwen2.5/3-VL, Gemma 3/4, SmolVLM2, MiniCPM-V, LFM2-VL, InternVL, Ministral | Universal cross-platform C++ engine; minimal dependencies; ideal for Linux SBCs, laptops, custom C++ apps |
| **Ollama** | macOS, Linux, Windows (CPU/GPU/Jetson) | GGUF (via `llama.cpp` / native) | **High** — zero-config pulls & OpenAI-compatible `/v1/chat/completions` with images | Rapid local prototyping, REST microservices, Open WebUI integration |
| **TensorRT Edge-LLM** | NVIDIA Jetson (Orin, Thor), DRIVE | TensorRT Engine (FP16/INT8/INT4/FP4) | **High** — native C++ multimodal runtime tuned for NVIDIA embedded silicon | Production robotics, drones, smart cameras on Jetson requiring lowest latency & max throughput |
| **vLLM / SGLang** | NVIDIA Jetson AGX Thor, DGX Spark, Edge GPUs | Safetensors / AWQ / FP8 / FP4 | **Very High** — PagedAttention, continuous batching, prefix caching (SGLang RadixAttention) | Multi-camera / multi-user concurrent edge servers (Note: HF TGI is archived; industry standardized on vLLM & SGLang) |
| **Hailo-Ollama / HailoRT** | Raspberry Pi AI HAT+ 2 (Hailo-10H) | Compiled **HEF** | **Targeted** — pre-compiled GenAI Model Zoo (e.g., Qwen2-VL-2B) + Ollama-compatible API | Ultra-low-power Raspberry Pi 5 edge deployments without starving Pi host RAM |
| **RKLLM (RKLLM-Toolkit)** | Rockchip NPUs (RK3588, RK3576, RK182X) | `.rkllm` + vision RKNN | **Targeted** — Qwen-VL, InternVL3-1B, MiniCPM-V subsets (W4A16 / W8A8) | Cost-sensitive ARM Linux gateways and smart NVR appliances |
| **OpenVINO GenAI** | Intel CPUs, Arc/Xe iGPUs, Intel Core Ultra NPUs | OpenVINO IR | **High** — native VLM pipelines (Qwen-VL, MiniCPM-V, InternVL, vision LoRA) | Industrial x86 edge PCs and Intel AI PCs splitting vision/LLM across iGPU + NPU |
| **Qualcomm QAIRT / Genie** | Qualcomm Dragonwing & Snapdragon NPUs | Context binaries (Hexagon) | **High** — supports up to 7B VLMs on Dragonwing IQ-9075 & flagship phones | Rugged industrial Qualcomm boxes and flagship Android NPU acceleration |
| **MLX / MLX-VLM** | Apple Silicon (M-series, iOS Metal) | MLX quantized weights (4-bit/8-bit) | **Very High** — zero-copy unified memory, fast adoption of new releases (FastVLM, Gemma 4, Qwen3-VL, SmolVLM2) | macOS prototyping, local Apple edge appliances, rapid fine-tuning |
| **LiteRT-LM (ex-TFLite) / MediaPipe** | Android, iOS, IoT | `.task` / LiteRT | **High** — first-class Google target for Gemma 3n & Gemma 4 E2B/E4B | Production Android & cross-platform mobile apps with NPU delegation |
| **ExecuTorch** | iOS, Android, Embedded ARM/MCU | `.pte` (PyTorch native) | **Growing** — direct PyTorch export with Qualcomm, Apple CoreML, XNNPACK, Vulkan backends | Teams standardizing end-to-end on PyTorch from training to mobile deployment |
| **MLC-LLM** | iOS, Android, WebGPU, Desktop GPUs | TVM compiled native libs | **Mature** — deep tensor-level compilation minimizing mobile memory footprint | Custom mobile apps needing tight Metal/Vulkan memory control |
| **Transformers.js (WebGPU)** | Web Browsers & Node.js | ONNX (INT4/FP16) | **High for micro-VLMs** — SmolVLM2, FastVLM-0.5B, Florence-2 | Zero-install client-side web applications with complete user privacy |
| **Nexa SDK / Cactus** | Cross-platform Edge & Mobile | GGUF / MLX / NPU adapters | **Developer-friendly** — unified SDK abstraction across OS and mobile targets | Teams shipping one VLM product across macOS, Windows, Linux, iOS, Android |

---

## 2. Core Optimization Pillars for Edge VLMs

Running a raw FP16 VLM on edge hardware is rarely viable. Production edge deployments stack four optimization techniques in sequence:

```mermaid
flowchart LR
    A["1. Vision Input\nDynamic Res / ROI Crop"] --> B["2. Visual Token Reduction\nPruning / Merging / ViR"]
    B --> C["3. Modality-Aware Quantization\nINT4 / FP4 / AWQ"]
    C --> D["4. KV Cache Compression\nVisual KV Pruning + Quant"]
```

### 2.1 Visual Token Compression & Token Pruning
A single high-resolution image can emit **500 to 2,500+ visual tokens**, creating a quadratic attention spike during prefill and bloating the KV cache.
- **Architecture-level compression:** Hybrid vision encoders (**Apple FastViTHD**), pixel-unshuffling/2D-3D resamplers (**MiniCPM-V 3D-resampler**, **Qwen-VL**), and learned **Visual Resolution Routers** (**InternVL3.5 ViR**) cut visual token counts by 2×–8× before the LLM ever sees them.
- **Training-free dynamic pruning:** Methods like **VisionTrim** (Dominant Vision Token Selection + Text-Guided Vision Complements) and **VisCache** discard redundant background patches conditioned on the text prompt, allocating tighter token budgets in deeper layers without retraining.
- **Application-level ROI cropping:** In industrial inspection or drone monitoring, cropping the image around a fast detector's bounding box before calling the VLM routinely cuts TTFT by **3×–10×** while *improving* OCR/recognition accuracy.

### 2.2 Quantization (INT4, FP4, AWQ, & Modality-Aware PTQ)
- **Weight-only 4-bit (W4A16 / Q4_K_M / AWQ):** The universal edge baseline. **AWQ** preserves the small fraction of salient weights with large activation magnitudes, maintaining OCR and grounding accuracy far better than naive uniform INT4.
- **Native FP4 / NVFP4:** Supported natively on next-gen silicon (e.g., **Blackwell / Jetson AGX Thor / DGX Spark**). Micro-scaling FP4 preserves higher dynamic range than fixed-point INT4, improving stability on dense multimodal outputs while halving memory footprint vs. FP8.
- **Modality-Aware PTQ (Keep the Vision Encoder Higher Precision!):** A classic edge pitfall is quantizing the vision encoder aggressively alongside the LLM. Because the vision encoder is typically small (100M–400M parameters) and sensitive to spatial/OCR precision, best practice is **FP16 or INT8 for the vision encoder + projector (`mmproj`)** and **INT4 / FP4 / Q4_K_M for the LLM decoder**.

### 2.3 Multimodal KV Cache Optimization
For multi-frame video, multi-page documents, or multi-turn visual chat, the KV cache can exceed model weights in RAM.
- **KV Cache Quantization (`Q8_0` / `FP8` / `Q4_0`):** Cuts KV memory by 2×–4× with minimal accuracy loss on Q8/FP8.
- **Visual KV Pruning & Fusion:** Frameworks like **VisCache** and **Joint Sparsification & Quantization (JSQKV)** retain only ~20–30% of visual KV entries across layers by pruning redundant spatial keys and fusing values, enabling continuous video-stream reasoning inside 8 GB devices.
- **Prefix / System Prompt Caching:** Engines like **SGLang (RadixAttention)**, **vLLM**, and `llama.cpp` prompt caching reuse KV states across repetitive inspection prompts (e.g., identical JSON schema + defect rubric across 1,000 camera frames).

### 2.4 Asynchronous & Decoupled Execution
- **Pipeline Parallelism / Heterogeneous Offload:** Run the vision encoder on an iGPU or dedicated NPU while the decoder streams on another engine (OpenVINO, InternVL3.5 DvD).
- **Double-Buffered Camera Pipelines:** Capture and preprocess frame $N+1$ while decoding response for frame $N$, keeping accelerator queues saturated without dropping real-time telemetry loops.
