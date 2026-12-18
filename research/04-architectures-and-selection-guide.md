# 04 — Edge VLM Architectures & Practical Selection Guide (December 2026)

Choosing an edge VLM is an engineering systems problem across **latency budget**, **memory ceiling**, **power/thermal envelope**, **offline requirements**, and **task precision**. This guide provides production-proven architecture patterns, memory sizing rules, and decision workflows.

---

## 1. Memory & Compute Sizing Cheat Sheet

Before selecting a checkpoint, calculate total **runtime memory** — never compare weight size alone against device RAM:

$$\text{Total RAM Required} \approx \text{LLM Weights} + \text{Vision Encoder (FP16/INT8)} + \text{KV Cache} + \text{Activations \& OS Overhead}$$

| Model Size | Weight Footprint (INT4 / Q4_K_M) | Vision Encoder + Projector (FP16) | Typical KV + Runtime + OS Overhead | Minimum Total Device RAM (Safe) |
| :--- | :--- | :--- | :--- | :--- |
| **0.5B** (SmolVLM2 / FastVLM / Moondream / LFM2.5) | ~0.35–0.45 GB | ~0.15–0.35 GB | ~0.5–1.0 GB | **2 GB** (comfortable on 4 GB) |
| **2B** (Gemma 4 E2B / Qwen3-VL-2B / SmolVLM2-2.2B) | ~1.3–1.6 GB | ~0.4–0.8 GB | ~1.5–2.5 GB | **4–6 GB** (ideal on 8 GB) |
| **3B–4B** (Gemma 4 E4B / Qwen3-VL-4B / Ministral 3 3B / LFM2.5-3B) | ~2.0–2.8 GB | ~0.6–1.0 GB | ~2.0–3.0 GB | **8 GB** (comfortable on 12–16 GB) |
| **7B–9B** (Qwen3-VL-8B / InternVL3.5-8B / MiniCPM-o 4.5 / Ministral 3 8B) | ~4.5–5.8 GB | ~0.8–1.2 GB | ~3.0–5.0 GB | **16 GB** |
| **14B** (Ministral 3 14B) | ~8.5–10 GB (INT4) / ~15 GB (FP8) | ~1.0–1.5 GB | ~4.0–8.0 GB | **24–32 GB** |

> **Important for shared-memory boards (Jetson Orin Nano 8 GB, laptops, phones):** Linux/Android/iOS + camera buffers + desktop/ROS services typically consume **1.5–3.0 GB** before your model loads. On an 8 GB Jetson Orin Nano Super, budget **~5 GB max** for the entire VLM stack unless running headless with swap carefully managed.

---

## 2. Four Proven Production Architectures

### Pattern 1 — Detector + VLM Cascade ("Fast Tripwire + Slow Semantic Brain")
*Best for: Smart security cameras, industrial QA, retail analytics, UAV/drone perception.*

Running a VLM continuously on 30 FPS video wastes power and generates redundant tokens. Instead, run a lightweight detector (**YOLO26 / YOLO27** or motion/anomaly detector) at 30–100+ FPS, and invoke the VLM only on triggered keyframes or cropped regions of interest (ROIs).

```mermaid
flowchart LR
    CAM["Camera Stream\n(30-60 FPS)"] --> YOLO["Fast Detector / Tracker\n(YOLO @ 30-100+ Hz)"]
    YOLO -->|"Normal / No Trigger"| LOG["Telemetry / Skip"]
    YOLO -->|"Anomaly / New Object\n+ BBox Crop"| VLM["Edge VLM (1-5 Hz)\nSemantic Analysis + JSON"]
    VLM --> ACT["Alert / Database / Operator UI"]
```

- **Why it works:** Cuts average power by 5×–20×, eliminates false alarms via semantic verification (e.g., *"is the worker actually missing a helmet, or holding it?"*), and feeds exact spatial bounding boxes into the VLM prompt for grounded reasoning.

### Pattern 2 — Dual-System Robotics / VLA ("Thinking Fast and Slow")
*Best for: Autonomous mobile robots, manipulators, humanoids, autonomous drones.*

Inspired by Kahneman's System 1 / System 2 split — and directly embodied in **NVIDIA Isaac GR00T N1** and asynchronous **SmolVLA (450M)**:

| Loop | Role | Typical Model / Tech | Target Frequency |
| :--- | :--- | :--- | :--- |
| **System 2 (Deliberative)** | Scene understanding, language instruction parsing, sub-goal planning | Edge VLM (Qwen3-VL, Gemma 4, GR00T VLM backbone) | **1 – 5 Hz** (async) |
| **System 1 (Reactive Action)** | Continuous motor chunk generation from visual + proprioceptive state | Flow-Matching / Diffusion Action Expert (**SmolVLA**, **GR00T N1**) | **20 – 40 Hz** |
| **Safety & Control Layer** | Obstacle avoidance, depth/SLAM, PID/MPC joint torque or flight controller | ROS 2 / ArduPilot / real-time firmware | **100 – 1,000 Hz** |

### Pattern 3 — On-Device Privacy-First Assistant (Mobile / WebGPU)
*Best for: Field technicians, healthcare, offline document scanning, consumer mobile apps.*

- **Stack:** **Gemma 4 E2B/E4B** (via LiteRT-LM / MediaPipe) or **FastVLM / SmolVLM2** (via CoreML / MLX / Transformers.js WebGPU).
- **Key rule:** Cap image resolution dynamically (e.g., 512–896 px for general scenes; higher resolution or tiling only when OCR mode is toggled) and enforce structured JSON grammars (`llama.cpp` GBNF / constrained decoding) so mobile UI logic never breaks on free-form prose.

### Pattern 4 — Hybrid Edge-to-Cloud Escalation
*Best for: Fleet monitoring, multi-site retail, constrained connectivity (LTE/5G/radio).*

1. **Edge VLM (2B–4B)** handles 90–95% of routine frames locally with zero bandwidth cost.
2. When confidence is low, an unfamiliar defect appears, or complex multi-document reasoning is needed, the edge node sends **only the cropped keyframe + structured edge summary** to a regional edge server (**Jetson AGX Thor / DGX Spark**) or frontier cloud VLM.
3. Hard edge cases are logged for periodic LoRA fine-tuning of the edge model.

---

## 3. Step-by-Step Selection Workflow

1. **Define your hard constraint first:**
   - **Under \$250 BOM / <20 W?** → Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H) or Jetson Orin Nano Super + 0.5B–3B VLM.
   - **Mobile app (iOS/Android)?** → Gemma 4 E2B/E4B (LiteRT-LM) or FastVLM / LFM2.5-VL (CoreML / ExecuTorch / MLC-LLM).
   - **Multi-camera industrial or 7B+ VLM?** → Jetson Orin NX 16 GB Super, Qualcomm Dragonwing IQ-9075, Axelera Metis M.2 Max, or Jetson AGX Thor.
   - **Zero-install web app?** → SmolVLM2 (256M/500M) or FastVLM-0.5B on Transformers.js WebGPU.
2. **Match model family to primary task:**
   - **OCR / Tables / Documents / UI Grounding** → Qwen3-VL (2B/4B/8B) or Granite Vision / Docling.
   - **General multimodal + Audio + Apache 2.0** → Gemma 4 (E2B/E4B).
   - **Live video + low TTFT** → FastVLM, SmolVLM2, or MiniCPM-V / MiniCPM-o 4.5.
   - **Ultra-low latency CPU/NPU + Tool Calling** → Liquid LFM2.5-VL (450M/3B).
3. **Lock down the deployment checklist:**
   - Keep **vision encoder in FP16/INT8**, quantize **LLM decoder to INT4/FP4/AWQ**.
   - Measure **both TTFT (ms)** and **decode speed (tok/s)** at your *actual* camera resolution and thermal steady state (after 10+ minutes of sustained load, not just cold-start burst).
   - Enforce **structured output (JSON schema)** and **max output tokens** to guarantee bounded end-to-end latency.
   - Verify **model weights license** and **vendor SDK redistribution terms** before production rollout.
