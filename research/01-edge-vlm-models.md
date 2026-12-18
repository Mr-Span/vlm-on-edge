# 01 — Edge Vision-Language Models (Market Survey, December 2026)

This report surveys the active **edge-deployable Vision-Language Model (VLM)** families as of **December 2026**, focusing on compact dense models (**256M–14B**) and sparse Mixture-of-Experts (**MoE**) architectures designed to fit within **1 GB–16 GB** of device memory.

---

## 1. Key Architectural Trends (2025–2026)

1. **Native Dynamic Resolution & Token Budgeting:** Modern edge VLMs avoid resizing every image into a rigid low-res square. Approaches such as dynamic patch tiling (Qwen-VL), *Pan & Scan* (Gemma), and Visual Resolution Routing (*ViR* in InternVL3.5) preserve small text and fine spatial detail while bounding visual token count.
2. **True Multi-Modality at the Edge:** Models like **Gemma 3n / Gemma 4 (E2B, E4B)**, **Phi-4-multimodal**, and **MiniCPM-o 4.5** unify text, images, video frames, and native audio/speech in a single compact checkpoint.
3. **Hybrid Non-Transformer & Sparse MoE Backbones:** Linear/hybrid architectures (**Liquid LFM2 / LFM2.5-VL**) and small active-parameter MoE models (**Moondream 3 Preview 9B/2B-active**, **DeepSeek-VL2 Tiny 1B-active**, **MiniCPM-V 4.7 35B-A3B**) slash memory bandwidth requirements during token generation.
4. **Agentic Grounding & Structured Output Built In:** Bounding-box / point grounding (RefCOCO), GUI navigation (ScreenSpot), structured JSON output, tool calling, and toggleable fast/deep "thinking" modes are now standard features even in sub-4B models.

---

## 2. Master Comparison Table (December 2026)

| Model Family | Developer | Edge-Relevant Sizes | Modalities | Context Window | License (Typical) | Standout Edge Strengths |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 4** | Google (Spring 2026) | **E2B, E4B** (+ 12B, 26B-MoE, 31B) | Text, Image, Video (up to 60s @ 1fps), Audio (E2B/E4B) | 128K (edge tiers) | **Apache 2.0** | Frontier reasoning-per-MB, native audio+video, agentic tool use, tight LiteRT/MediaPipe integration |
| **Gemma 3n** | Google (2025) | **E2B, E4B** | Text, Image, Audio | 32K | Gemma License | MatFormer + per-layer embeddings engineered specifically for phone NPUs and tight RAM budgets |
| **Qwen3-VL / Qwen3.5** | Alibaba Cloud (Late 2025–2026) | **2B, 4B, 8B** dense (+ 27B/30B/32B/MoE) | Text, Image, Video | **256K** | Apache 2.0 (most dense tiers) | Best-in-class multilingual OCR, document/chart parsing, hybrid thinking modes, GUI agents, dynamic resolution |
| **Qwen2.5-VL / Qwen2-VL** | Alibaba Cloud (2024–2025) | **2B, 3B, 7B** | Text, Image, Video | 32K–128K | Apache 2.0 (2B/3B/7B) | Broadest pre-compiled hardware ecosystem (Hailo-10H HEF, TensorRT, RKLLM, Qualcomm AI Hub) |
| **SmolVLM2** | Hugging Face (2025) | **256M, 500M, 2.2B** | Text, Image, Video | 8K–16K | **Apache 2.0** | Ultra-low RAM (<1 GB for 256M/500M), native video understanding, WebGPU/Transformers.js & MLX ready |
| **Apple FastVLM** | Apple ML Research (2025) | **0.5B, 1.5B, 7B** | Text, Image | Standard | Apple / Open Research | Hybrid `FastViTHD` vision encoder delivering drastically lower TTFT on high-res images; CoreML, MLX, WebGPU |
| **Liquid LFM2-VL / LFM2.5-VL** | Liquid AI (Late 2025–Mid 2026) | **450M, 1.6B, 3B** | Text, Image | Edge-tuned | Liquid Open / Commercial | Hybrid architecture with up to ~2× faster CPU/GPU inference vs. small transformers; native GGUF/ONNX, RefCOCO, ScreenSpot, tool calling |
| **Moondream (0.5B / 2 / 3 Preview)** | M87 Labs (2025–2026) | **0.5B, ~2B, 9B/2B-active MoE** | Text, Image | Edge-tuned | Apache 2.0 (check tier) | Production-hardened sub-1 GB edge VLM; structured output, point/bbox detection, gaze detection, `Photon` runtime |
| **InternVL3.5 / InternVL-U** | OpenGVLab / Shanghai AI Lab (2025–2026) | **1B, 2B, 4B, 8B** (+ larger & 4B InternVL-U) | Text, Image, Video (+ gen/edit in `-U`) | Long context | MIT / Apache 2.0 (verify model card) | Industrial vision, spatial/3D perception, GUI navigation, Cascade RL reasoning, Visual Resolution Router (ViR) |
| **MiniCPM-V 4.5 / 4.7 & MiniCPM-o 4.5** | OpenBMB (2025–2026) | **1B, ~8B–9B**, 35B-A3B MoE | Text, Image, Video (**+ Audio/Speech full-duplex** in `-o`) | Up to 256K (4.7) | Apache 2.0 | High-FPS video via 3D-resampler, fast/deep thinking modes; **MiniCPM-o 4.5** supports real-time full-duplex see+hear+speak |
| **Ministral 3** | Mistral AI (2025–2026) | **3B, 8B, 14B** (Base, Instruct, Reasoning) | Text, Image (native across all sizes) | **256K** | **Apache 2.0** | Strong multilingual & reasoning performance across every edge tier; FP8 14B fits single local workstation GPU |
| **Phi-4-multimodal** | Microsoft (2025–2026) | **~5.6B** (compact SLM tier) | Text, Image, Audio/Speech | 128K | **MIT** | Dense logical, math, code, and structured document reasoning across text, vision, and speech |
| **DeepSeek-VL2** | DeepSeek-AI (Late 2024–2025) | **Tiny (1.0B active), Small (2.8B active), Base (4.5B active)** | Text, Image | Multi-image | DeepSeek Model License | Sparse MoE compute efficiency; strong VQA, table/chart understanding, and visual grounding |
| **Granite Vision & Granite-Docling** | IBM (2025–2026) | **~2B–4B** (4.x / 5.x family) | Text, Image (Documents) | Document-tuned | **Apache 2.0** | Enterprise-grade sovereign document intelligence (multi-page PDFs, tables, engineering diagrams, infographics) |
| **NVIDIA Nemotron Nano V2 VL / Parse** | NVIDIA (2025–2026) | **Compact Nano / Parse tiers** | Text, Image, Video | Enterprise | NVIDIA Open Model | Industrial agentic workflows and high-precision document/table parsing to HTML/LaTeX |
| **Llama 4 (Scout / Maverick)** | Meta AI (2025) | **17B active MoE** (109B / 400B total) | Text, Image (native early fusion) | Ultra-long | Llama 4 Community | Not for SBCs; relevant only for high-RAM edge servers / workstation boxes (e.g., 128 GB+ unified memory) |

---

## 3. Deep Dive by Edge Tier

### Tier A — Ultra-Light / Sub-2B (RAM Footprint: ~0.4 GB – 2 GB INT4)
*Target hardware: Raspberry Pi 5 (CPU or Hailo-10H), smartphones, WebGPU browsers, low-power ARM/Rockchip SBCs.*

- **SmolVLM2 (256M / 500M):** The benchmark for extreme compactness with video-frame reasoning and permissive Apache 2.0 weights. Ideal for browser WebGPU (`Transformers.js`) and sub-1 GB mobile embeds.
- **Liquid LFM2.5-VL (450M):** Stands out for CPU/NPU-friendly latency (~2× faster throughput than comparable small transformers) while still supporting object grounding (RefCOCO) and UI parsing (ScreenSpot).
- **Apple FastVLM (0.5B / 1.5B):** Specifically engineered to solve the vision-encoder TTFT bottleneck on high-resolution inputs via its hybrid `FastViTHD` encoder. Top pick on Apple Silicon and browser WebGPU.
- **Moondream 0.5B:** Purpose-built for narrow, reliable production edge tasks (captioning, object pointing, counting, gaze estimation, structured outputs) with minimal operational overhead.
- **InternVL3 / 3.5 (1B):** Frequently compiled for low-cost NPU boards such as Rockchip RK3588 + RK182X due to clean quantization behavior.

### Tier B — Balanced Edge Workhorses / 2B–4B (RAM Footprint: ~2 GB – 4.5 GB INT4)
*Target hardware: Jetson Orin Nano Super (8 GB), Raspberry Pi 5 + AI HAT+ 2 (8 GB NPU RAM), mid-to-flagship smartphones, Intel Core Ultra / AMD Ryzen AI laptops.*

- **Gemma 4 (E2B / E4B):** Arguably the strongest general-purpose multimodal edge release of 2026. Apache 2.0 licensing, 128K context, native audio + image + video on E2B/E4B, and first-class mobile runtime support (LiteRT / MediaPipe).
- **Qwen3-VL (2B / 4B):** Default recommendation for **OCR, receipts/invoices, charts, multilingual text, and GUI agent localization**. Dynamic resolution avoids wasted tokens on small crops while reading fine text cleanly.
- **Qwen2-VL-2B / Qwen2.5-VL-3B:** Still critically important in late 2026 because hardware vendors (Hailo-10H GenAI Model Zoo, NVIDIA Jetson AI Lab, Qualcomm AI Hub, RKLLM) ship pre-compiled, battle-tested binaries for these exact architectures.
- **Ministral 3 (3B):** Brings Apache 2.0 native vision + 256K context + dedicated Reasoning checkpoints to 3B edge targets.
- **Liquid LFM2.5-VL (3B):** Strong alternative where low latency, function calling, and ONNX/GGUF portability matter most.
- **IBM Granite Vision / Granite-Docling (~3B–4B):** Purpose-built for regulated enterprise document pipelines (PDFs, technical schematics, tables) on local/sovereign edge nodes.

### Tier C — High-Capability Edge & Workstation / 7B–14B+ (RAM Footprint: ~5 GB – 16 GB INT4/FP8)
*Target hardware: Jetson Orin NX 16 GB Super, Jetson AGX Orin / AGX Thor, Qualcomm Dragonwing IQ-9075, Axelera Metis M.2 Max (16 GB), Apple M4/M5 (16–64+ GB), AMD Ryzen AI Max, NVIDIA DGX Spark.*

- **Qwen3-VL-8B & InternVL3.5-8B:** Heavy-duty industrial inspection, multi-camera semantic search, complex spatial/3D visual reasoning, and multi-step visual agents.
- **Ministral 3 (8B / 14B):** Excellent multilingual and reasoning accuracy; the 14B FP8 variant fits comfortably inside 16 GB–24 GB edge GPUs/workstations.
- **MiniCPM-o 4.5 (~9B):** Unique **full-duplex omnimodal** streaming capability (*Omni-Flow*) — watches live video, listens to audio, and speaks back concurrently without turn-taking stalls.
- **Moondream 3 Preview (9B total / 2B active MoE):** Pairs larger model knowledge with 2B-class active compute per token, though total RAM must still hold all 9B quantized weights.
- **Phi-4-multimodal:** High density for technical/STEM, math, and code-grounded vision+speech tasks.

---

## 4. Practical Selection Shortcuts

- **Need maximum hardware compatibility today (NPU SDKs)?** Start with **Qwen2-VL-2B / Qwen2.5-VL-3B** or **InternVL3/3.5-1B–4B**.
- **Need best overall quality-per-GB with Apache 2.0 + audio/video?** Pick **Gemma 4 E2B / E4B**.
- **Need best OCR, chart reading, or GUI grounding?** Pick **Qwen3-VL (2B / 4B / 8B)**.
- **Need lowest possible latency / TTFT on high-res frames?** Pick **Apple FastVLM** or **Liquid LFM2.5-VL**.
- **Need sub-1 GB footprint or browser WebGPU?** Pick **SmolVLM2 (256M / 500M)** or **Moondream 0.5B**.
- **Need real-time see + hear + speak streaming?** Pick **MiniCPM-o 4.5**.
