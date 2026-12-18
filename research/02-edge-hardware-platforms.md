# 02 — Edge AI Hardware Platforms for VLMs (December 2026)

Deploying a Vision-Language Model on edge silicon is fundamentally different from running a CNN detector like YOLO. While object detectors are **compute-bound (TOPS)**, autoregressive VLM token decoding is overwhelmingly **memory-bandwidth-bound (GB/s)** and **memory-capacity-bound (GB)**.

This report maps the December 2026 edge hardware market across five tiers:
1. Low-Cost SBCs & Add-On NPU Accelerators
2. NVIDIA Jetson Embedded & Physical AI Platforms
3. Industrial Edge SoCs & Plug-In AIPU Cards
4. Client Edge / AI PCs & Local Workstations
5. Mobile Flagship Silicon (Smartphones & Tablets)

---

## 1. Why Memory Bandwidth Matters More Than Peak TOPS

During VLM execution, two distinct bottlenecks appear:

- **Prefill (Vision Encoding + Prompt Processing):** Compute-heavy. Peak **TOPS / TFLOPS** (INT4, FP4, FP8, FP16) governs **Time-to-First-Token (TTFT)**.
- **Decode (Autoregressive Token Generation):** Memory-bandwidth-bound. Every generated token streams nearly all active model weights from DRAM.

A practical upper-bound estimate for decode speed (at batch size 1) is:

$$\text{Max Decode Speed (tok/s)} \approx \frac{\text{Effective Memory Bandwidth (GB/s)}}{\text{Active Model Footprint (GB)}}$$

> **Example:** A 3B model quantized to 4-bit occupies ~1.8–2.2 GB of active weights (plus KV cache and runtime overhead). On a board with **102 GB/s** peak bandwidth (e.g., Jetson Orin Nano Super), realistic sustained decode speed after kernel and memory-controller efficiency (~40–65%) lands around **15–30 tok/s** for well-optimized engines, whereas a 40 TOPS NPU bottlenecked by narrow LPDDR4X bandwidth will see lower decode speeds despite high TOPS.

---

## 2. Master Hardware Comparison Matrix

| Platform | Category | AI Compute (Peak) | Memory Capacity | Memory Bandwidth | Typical TDP | Approx. Price (MSRP / Street) | Realistic VLM Class (INT4/FP4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H)** | SBC + NPU HAT | 40 TOPS (INT4) | **8 GB dedicated LPDDR4X** on HAT + Pi host RAM | On-HAT LPDDR4X (PCIe Gen3 host link) | ~10–20 W total system | **\$130** (HAT+ 2 MSRP) + Pi 5 (~\$80–120) | 1B–2B (e.g., Qwen2-VL-2B via HEF / Hailo-Ollama) |
| **Rockchip RK3588 + RK1820 / RK1828** | SBC + NPU Coprocessor | 6 TOPS (RK3588) + RK182X coprocessor | 8–16 GB host + **2.5–5 GB stacked on-chip DRAM** (RK182X) | High on-chip stacked DRAM bandwidth | ~8–18 W | ~\$100–250 (dev kits) | 1B–3B (InternVL3-1B, Qwen-VL quantized W4A16/W8A8) |
| **NVIDIA Jetson Orin Nano Super** | Embedded GPU Kit | 67 TOPS (Sparse INT8) | 8 GB LPDDR5 (shared) | **102 GB/s** | 7–25 W | **\$249** (Dev Kit MSRP) | 2B–4B (PaliGemma 2 3B, SmolVLM2 2.2B, Qwen2.5/3-VL 2B–4B) |
| **NVIDIA Jetson Orin NX 8GB / 16GB Super** | Embedded GPU Module | **117 / 157 TOPS** (Sparse INT8) | 8 GB / **16 GB** LPDDR5 | **102.4 GB/s** | 10–40 W | ~\$450–750 (module + carrier) | 3B–8B (16 GB model comfortably runs 7B–8B INT4 + CV) |
| **NVIDIA Jetson AGX Thor (T5000)** | Enterprise Robotics / Physical AI | **2,070 FP4 TFLOPS** (Blackwell) / ~517 FP8 dense | **128 GB LPDDR5X** | **273 GB/s** | 40–130 W | **\$3,499** (Dev Kit MSRP) | 7B–32B+ dense, concurrent multi-stream VLMs, Isaac GR00T VLA |
| **Qualcomm Dragonwing IQ-9075** | Industrial Edge SoC | **100+ TOPS** (Dual Hexagon NPU) | Industrial LPDDR5 configurations (up to 32–64 GB in appliances) | High multi-channel LPDDR5 | ~15–45 W (box dependent) | Industrial OEM / Dev Kits | Up to **7B-class VLMs** (e.g., Qwen2.5-VL-7B) + multi-camera analytics |
| **Axelera Metis / Metis M.2 Max** | Plug-in AIPU (M.2 / PCIe) | **Up to 214 TOPS** (digital in-memory dataflow) | **Up to 16 GB** (M.2 Max) | 2× bandwidth on M.2 Max | **6–15 W** | Industrial / OEM pricing | Multi-stream 8K CV + compact/mid-size VLMs on x86/ARM hosts |
| **NVIDIA DGX Spark (GB10)** | Desktop AI Edge Box | **1,000 TOPS (1 PFLOP) NVFP4** | **64 GB / 128 GB** LPDDR5X unified | **273 GB/s** | 140 W SoC (240 W PSU) | \$4,999 (64 GB OEM) – \$6,950 (128 GB FE) | 14B–70B+ VLMs, local fine-tuning, multi-unit clustering (ConnectX-7) |
| **Apple Silicon (M4 / M5 Series)** | Client / Stationary Edge | Metal GPU + Neural Engine | 16 GB – 128+ GB unified | **120 – 546+ GB/s** (base to Max/Ultra) | 15–100 W | \$599 (Mac mini) – \$4,000+ | 2B–32B+ via MLX-VLM / `llama.cpp`; gold standard for local prototyping |
| **Intel Core Ultra (Lunar / Panther Lake)** | AI PC / Industrial x86 | CPU + Xe2/Xe3 iGPU + NPU | 16–64 GB shared | ~100–136+ GB/s | 15–45 W | Laptop / Mini-PC market | 2B–8B via OpenVINO GenAI (iGPU + NPU pipeline offload) |
| **AMD Ryzen AI Max ("Strix Halo")** | High-Mem x86 Edge / Workstation | Large RDNA iGPU + XDNA NPU | Up to **128 GB unified** | ~256 GB/s | 45–120 W | Mini-PC / Mobile Workstation | 7B–32B+ VLMs locally without discrete GPU |
| **Flagship Mobile SoCs (Snapdragon 8 Elite / Gen 5, Dimensity 9500, Apple A18/A19)** | Smartphone / Handheld Edge | High-TOPS Mobile NPU + GPU | 8–16 GB LPDDR5X | ~60–90+ GB/s | 3–10 W sustained | Consumer smartphones | 450M–4B (Gemma 4 E2B/E4B, FastVLM, LFM2.5-VL, SmolVLM2) |

---

## 3. Platform-by-Platform Breakdown

### 3.1 Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H)
- **Released:** January 15, 2026 at **\$130 MSRP** (regional retail often €190–215).
- **Key Upgrade over Hailo-8/8L (AI HAT+ 1):** Moves from vision-only CNN acceleration to **40 INT4 TOPS** plus **8 GB of dedicated on-board LPDDR4X RAM** over PCIe Gen3.
- **Why it matters:** Running a 2B VLM on bare Raspberry Pi 5 CPU starves system RAM and takes tens of seconds to minutes per query. Offloading to the Hailo-10H preserves host CPU/RAM for cameras (`libcamera`/`Picamera2`), ROS 2, or networking while exposing an OpenAI/Ollama-compatible local API (`hailo-ollama`).
- **Tradeoff:** Models must be compiled to **Hailo Executable Format (HEF)**; you are largely bounded by the Hailo GenAI Model Zoo (e.g., `Qwen2-VL-2B`, Llama/Qwen SLMs) unless investing effort in the Hailo Dataflow Compiler.

### 3.2 NVIDIA Jetson Lineup (Orin Super & AGX Thor)
- **Jetson Orin Nano Super (\$249):** The default entry-level developer board for open VLM experimentation. JetPack 6.2 unlocked 25 W mode, **67 INT8 TOPS**, and **102 GB/s** bandwidth. Its **8 GB shared RAM** is the primary ceiling — leaving ~5–6 GB usable after OS/CUDA overhead, which fits 2B–4B quantized VLMs cleanly.
- **Jetson Orin NX 16GB Super (157 TOPS):** The sweet spot for drones, AMRs, and compact industrial boxes needing both real-time CV (YOLO/depth/SLAM) and a 4B–8B VLM in a 15–40 W envelope.
- **Jetson AGX Thor (T5000, \$3,499):** Built on **Blackwell** with **128 GB LPDDR5X (273 GB/s)**, **2,070 FP4 TFLOPS**, 14-core Arm Neoverse-V3AE, and up to 4× 25 GbE networking. Runs JetPack 7.0 + TensorRT/vLLM at ~45–72 tok/s single-stream (and 250–356+ tok/s batched) on Qwen2.5-VL 3B/7B, plus real-time robotics foundation models like **Isaac GR00T N1**.

### 3.3 Rockchip RK3588 + RK1820 / RK1828 Coprocessors
- **RK3588** remains a mainstay for cost-sensitive Linux edge gateways and smart NVRs thanks to 8K hardware video decode and a 6 TOPS built-in NPU, though its native NPU is tight for multimodal transformers.
- Adding the **RK1820 / RK1828** PCIe AI coprocessor introduces **stacked on-chip DRAM (2.5 GB / 5 GB variants)** specifically designed to break the LPDDR bandwidth wall for 1B–3B edge VLMs (`InternVL3-1B`, `Qwen-VL` subsets via RKLLM).

### 3.4 Qualcomm Dragonwing (IQ-9075) & Mobile Snapdragon
- **Industrial (Dragonwing IQ-9075):** Dual Hexagon NPUs delivering **100+ TOPS** for ruggedized factory, retail, and robotics appliances (Advantech, Innodisk, etc.). Runs multi-camera analytics plus **7B-class VLMs** (`Qwen2.5-VL-7B`) through **Qualcomm AI Hub**, **QAIRT**, and **Genie**.
- **Mobile (Snapdragon 8 Elite / Gen 5 & MediaTek Dimensity 9500):** 3nm flagship SoCs with high-efficiency NPUs capable of running **Gemma 4 E2B/E4B**, **LFM2.5-VL**, and **SmolVLM2** completely offline for live camera assistants and on-device UI automation.

### 3.5 Axelera Metis & Metis M.2 Max
- Uses a proprietary **digital in-memory computing dataflow AIPU** with RISC-V orchestration, delivering up to **214 TOPS in 6–15 W** inside standard M.2 / PCIe cards.
- **Metis M.2 Max** doubles bandwidth and expands memory to **16 GB**, explicitly targeting transformer/LLM/VLM workloads alongside multi-stream 8K CV on existing x86 or ARM industrial hosts.

### 3.6 Stationary Edge & Client AI PCs (Apple Silicon, Intel, AMD, DGX Spark)
- **Apple Silicon (M4 / M5):** Unified memory + high bandwidth (especially Pro/Max/Ultra) + **MLX-VLM** makes Macs the fastest path from prototype to stationary local VLM appliance.
- **Intel Core Ultra (Lunar Lake / Panther Lake):** Combines CPU, Xe2/Xe3 iGPU, and NPU under **OpenVINO GenAI**, splitting vision encoders and decoders across silicon blocks efficiently.
- **AMD Ryzen AI Max ("Strix Halo") & NVIDIA DGX Spark (GB10):** Bridge the gap between edge and data center with **64–128 GB unified memory** and ~256–273 GB/s bandwidth — ideal for on-premise enterprise VLM servers, multi-camera NVR reasoning, and local fine-tuning.
