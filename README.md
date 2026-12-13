# ReelForge

**Automated end-to-end AI pipeline on Kaggle (`GPU T4 x2`) for generating full-bleed `1080x1920` animated 2D vector motion-graphics Instagram Reels in Hindi, English, or Hinglish.**

ReelForge takes a directed script from a **Google Doc** or a **Kaggle Dataset JSON**, synthesizes emotion-directed voiceover audio, aligns word-level timestamps back onto your exact original script (zero Whisper subtitle typos), generates per-scene animated SVG + deterministic JavaScript scenes via a local GGUF LLM (`llama.cpp` with Multi-Token Prediction) or OpenAI-compatible API, renders frames across parallel GPU-accelerated Chromium workers with `h264_nvenc`, and optionally publishes directly to Instagram Reels via Meta's Resumable Upload API.

---

## Key Features

- **Universal Theme Engine:** Built-in visual direction, gradients, particle palettes, and accent colors for `horror`, `mystery`, `devotional`, `scifi`, `history`, `motivation`, `facts`, and `tech` — plus support for **any custom theme string** (e.g., `"cyberpunk noir"`, `"ancient mythology"`, `"finance explainer"`).
- **Swappable Directed TTS (3 Backends):**
  - `chatterbox` *(default)*: 100% free GPU synthesis via `ChatterboxMultilingualTTS` with optional 10s voice cloning (`voice_reference_wav`), emotion parameters (`[whispering]`, `[dramatic]`, `[scared]`, etc.), Hindi/Hinglish phonetic cleanup, and Faster-Whisper surgical trimming to strip tail gibberish.
  - `elevenlabs`: Supports 2–3 rotating API keys (from raw keys or Kaggle Secrets) with automatic failover and persisted rotation state.
  - `edge_tts`: Free CPU fallback via Microsoft Edge TTS (e.g., `hi-IN-MadhurNeural`).
- **Typo-Free Exact-Script Subtitles:** Uses Faster-Whisper (`medium`, CPU `int8`) to extract spoken word timestamps, then aligns timings back onto your original script tokens using `difflib.SequenceMatcher` (`align_words_to_script`) so subtitles keep your exact spelling, Devanagari script, and `@handle` highlights.
- **Snapped Storyboard & Per-Scene Animated SVG + JS:** Splits scripts on scene markers (`[HOOK]`, `[SCENE N]`, `[PART N]`, `[BEAT N]`, `[ENDING CTA]`, etc.) snapped to exact word pause midpoints, and prompts the LLM one scene at a time for clean full-bleed `1080x1920` vector art + deterministic JS choreography.
- **Fast Local LLM (`llama-server`) or API:**
  - Automatically fetches the latest pre-built Ubuntu x64 CUDA `llama-server` + `cudart` from `ggml-org/llama.cpp` releases and persists it in `/kaggle/working/bin/`.
  - Auto-resolves single or sharded GGUF files by quantization tag (default: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`), downloads to `/tmp/gguf`, and deletes them after scene generation.
  - Supports **Multi-Token Prediction** (`--spec-type draft-mtp`), **thinking budget cap** (`--reasoning-budget 7000`), MoE CPU offload (`--n-cpu-moe`), and dual-T4 tensor split (`60,40`).
  - Also supports any `"openai_compatible"` endpoint (OpenAI, OpenRouter, Groq, Gemini, or self-hosted).
- **Parallel GPU Rendering:** Renders frames across 4 parallel headless Chromium workers (`1080x1920`) and encodes with NVIDIA `h264_nvenc` (automatically falling back to `libx264` if NVENC is unavailable).
- **Optional Instagram Auto-Publishing:** Streams finished `.mp4` Reels to Meta Graph API `v21.0` using Resumable Upload and tracks published IDs in `posted_ids.json` to prevent duplicates.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Input Source\n(Google Doc / Dataset JSON)"] --> B["Audio Engine (Subprocess)\nTTS + Whisper Alignment"]
    B --> C["Storyboard Splitter\nWord-Snapped Scene Cuts"]
    C --> D["LLM Engine\nllama-server (GGUF) or API\nPer-Scene SVG + JS"]
    D --> E["GPU Renderer\n4x Headless Chromium + NVENC"]
    B --> E
    E --> F["1080x1920 MP4 Output"]
    F -. "Optional (upload_to_instagram: True)" .-> G["Meta Graph API v21.0\nInstagram Reels"]
```

---

## Repository Structure

```text
.
├── src/
│   └── reelforge_pipeline.ipynb     # Self-contained Kaggle notebook (writes & runs all pipeline modules)
├── examples/
│   ├── google_doc_template.txt      # Ready-to-copy Google Doc script format (single & multi-video)
│   └── scripts.example.json         # Sample Kaggle Dataset scripts.json schema
├── requirements.txt                 # Reference list of Python packages installed in Cell 2
├── LICENSE                          # MIT License
└── .gitignore
```

> **Note:** [`src/reelforge_pipeline.ipynb`](src/reelforge_pipeline.ipynb) is completely self-contained. Running its cells writes `config.py`, `input_loader.py`, `audio_engine.py`, `llm_engine.py`, `template.html`, `renderer.py`, `instagram_uploader.py`, and `main.py` directly into `/kaggle/working/` and executes the pipeline.

---

## Quick Start (Kaggle)

### 1. Import & Configure the Kaggle Notebook
1. Download [`src/reelforge_pipeline.ipynb`](src/reelforge_pipeline.ipynb) and import it into a new **Kaggle Notebook**.
2. In the **Right Sidebar -> Notebook Options**, set:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `ON`
   - **Persistence:** `Files only` *(keeps your pre-built `llama-server` binary & CUDA runtime in `/kaggle/working/bin/` across sessions)*
3. *(Optional)* Add **Kaggle Secrets** (`Add-ons -> Secrets`) depending on which optional services you enable:
   - `IG_ACCOUNT_ID` & `IG_ACCESS_TOKEN` — required only if `upload_to_instagram: True`
   - `ELEVENLABS_KEY_1`, `ELEVENLABS_KEY_2`, `ELEVENLABS_KEY_3` — required only if `tts_provider: "elevenlabs"`
   - `LLM_API_KEY` — required only if `llm_provider: "openai_compatible"`

### 2. Prepare Your Script Input
Choose either **Google Doc** mode or **Kaggle Dataset JSON** mode:

- **Option A — Google Doc (`"input_mode": "google_doc"`):**
  1. Create a Google Doc and set **Share -> General Access -> Anyone with the link (Viewer)**.
  2. Format your script following [`examples/google_doc_template.txt`](examples/google_doc_template.txt). Separate multiple videos with `---VIDEO---`.
  3. Paste the Doc URL into `CONFIG["google_doc_url"]` in **Cell 4 (`config.py`)**.

- **Option B — Kaggle Dataset (`"input_mode": "dataset"`):**
  1. Create a `scripts.json` file following [`examples/scripts.example.json`](examples/scripts.example.json).
  2. Upload it as a Kaggle Dataset, attach it via **Add Input**, and set `CONFIG["dataset_json_path"]` to its path (e.g., `/kaggle/input/my-reel-scripts/scripts.json`).

### 3. Configure & Run
1. Run **Cell 2** (`Environment Setup`) to install Python dependencies and Playwright Chromium into `/tmp/pw-browsers`.
2. Edit **Cell 4 (`config.py`)** to set your input source, `default_theme`, `tts_provider`, `tts_language`, and LLM settings. Keep `"upload_to_instagram": False` for your first test run.
3. Run Cells **6, 8, 10, 12, 13, 15, 16** to write the pipeline modules, then run **Cell 18 (`!python main.py`)**.
4. Inspect your rendered video in `/kaggle/working/outputs/<video_id>/<video_id>.mp4`.

---

## Script Formatting & Directed Tags

### Metadata Headers (Google Doc)
| Field | Required | Description |
|---|---|---|
| `TITLE:` | Optional | Display title used in logs and fallback caption |
| `LANG:` | Optional | Overrides `CONFIG["tts_language"]` (`"hi"` or `"en"`) |
| `THEME:` | Optional | Overrides `CONFIG["default_theme"]` (preset or custom string) |
| `CAPTION:` | Optional | Instagram Reel caption & hashtags |
| `SCRIPT:` | Required | Directed narration script body |

### Storyboard, Pause & Emotion Tags
| Tag | Behavior |
|---|---|
| `[HOOK ...]`, `[SCENE N ...]`, `[PART N ...]`, `[BEAT N ...]`, `[MID-REEL PROMOTION ...]`, `[ENDING CTA ...]`, `[INTRO]`, `[OUTRO]` | **Never spoken aloud.** Splits the video into separate animated SVG scenes snapped to exact word timestamps. |
| `[pause]` / `[long pause]` | Inserts `0.65s` / `1.2s` of silence into the voiceover. |
| `[whispering]`, `[soft whisper]`, `[scary whisper]` | Lowers exaggeration and vocal gain for hushed delivery. |
| `[serious]`, `[calm]`, `[suspense]`, `[suspenseful]` | Balanced, grounded storytelling cadence. |
| `[scared]`, `[dramatic]`, `[energetic]` | Higher vocal intensity and expressiveness. |
| `@handle` | Expanded into spaced words for natural TTS pronunciation and highlighted with the theme's accent color in subtitles. |

---

## Built-In Visual Themes

| Theme Key | Aesthetic & Palette |
|---|---|
| `horror` | Deep midnight navy/indigo, eerie moonlight, flickering amber, crimson accents |
| `mystery` | Noir slate blues, warm tungsten desk-lamp amber, muted teal shadows |
| `devotional` | Sacred temple maroon/crimson, warm golds, saffron accents, rotating SVG mandala |
| `scifi` | Deep space obsidian, neon cyan/electric blue, magenta/violet plasma |
| `history` | Warm parchment & sepia, burnished bronze, antique gold, royal crimson/indigo |
| `motivation` | Twilight indigo to sunrise amber/gold, upward geometric light rays |
| `facts` | Kurzgesagt-inspired deep navy/indigo, vibrant coral, electric teal, warm amber |
| `tech` | Dark carbon/slate, glowing emerald/cyan circuits, isometric hardware/UI motifs |
| *Any custom string* | Dynamically directs the LLM to derive a cohesive 4-color palette and mood-matched choreography |

---

## Configuration Reference (`config.py`)

<details>
<summary>Expand key configuration options in Cell 4</summary>

### Input & Theme
- `input_mode`: `"google_doc"` or `"dataset"`
- `google_doc_url`: Shareable Google Doc URL
- `dataset_json_path`: Path to `scripts.json` in `/kaggle/input/...`
- `max_videos_per_run`: Maximum pending videos to process per execution (default `1`)
- `default_theme`: Fallback theme when `THEME:` is omitted

### TTS Audio
- `tts_provider`: `"chatterbox"`, `"elevenlabs"`, or `"edge_tts"`
- `tts_language`: `"hi"` (Hindi/Hinglish) or `"en"` (English)
- `force_regen_audio`: `False` reuses cached `voiceover.wav` and `timestamps.json` if present
- `voice_reference_wav`: Optional 10-second reference WAV path for Chatterbox voice cloning
- `elevenlabs_api_keys`: List of raw `sk_...` keys or Kaggle Secret names for rotation
- `edge_tts_voice`: Edge TTS voice ID (default `"hi-IN-MadhurNeural"`)

### LLM Scene Generator
- `llm_provider`: `"llama_cpp"` (local GGUF on T4 x2) or `"openai_compatible"`
- `llama_server_bin`: Persisted binary path (`"/kaggle/working/bin/llama-server"`)
- `force_rebuild_llama`: Set `True` for one run to pull the latest `ggml-org/llama.cpp` CUDA release
- `hf_repo_id`, `hf_filename`, `hf_quant`: Hugging Face GGUF source (leave `hf_filename` as `""` to auto-match `hf_quant`, e.g., `"UD-Q4_K_XL"`)
- `local_gguf_override`: Optional local/mounted Kaggle Input `.gguf` path
- `cleanup_gguf_after_run`: Deletes `/tmp/gguf` right after scene generation finishes
- `llama_ctx_size`: Context window (default `50000`)
- `llama_cpu_moe`: MoE layers offloaded to CPU (`4` balances T4 x2 VRAM; set `0` for `<=24GB` quants)
- `llama_tensor_split`: Dual-GPU VRAM split (default `"60,40"`)
- `llama_enable_thinking`, `llama_reasoning_effort`, `llama_reasoning_budget`: Chain-of-thought controls (default cap: `7000` tokens/scene)
- `llama_enable_mtp`, `llama_mtp_draft_max`: Multi-Token Prediction acceleration (`draft-mtp`, max `2`)
- `api_base_url`, `api_model_name`, `api_key_env`: Settings when using `"openai_compatible"`

### Video Render & Instagram
- `fps`: `30` (set `24` for ~20% faster test renders)
- `render_workers`: Parallel Playwright Chromium workers (default `4`)
- `width`, `height`: `1080` x `1920`
- `upload_to_instagram`: `False` for dry-run local MP4 output; `True` to publish via Meta Graph API `v21.0`
- `output_dir`: `"/kaggle/working/outputs"`
- `history_file`: `"/kaggle/working/posted_ids.json"`

</details>

---

## Tips & Troubleshooting

- **First Test Run:** Always keep `"upload_to_instagram": False` and `"fps": 24` for your initial test so you can inspect `/kaggle/working/outputs/<id>/<id>.mp4` before publishing.
- **Fast Iteration on Visuals:** Leave `"force_regen_audio": False` after generating audio once. ReelForge reuses `voiceover.wav` and `timestamps.json` (and automatically upgrades older `timestamps.json` caches to exact-script aligned captions without re-running TTS).
- **Updating `llama.cpp`:** Flip `"force_rebuild_llama": True` for a single run to fetch the newest CUDA release from GitHub, then switch it back to `False`.
- **Inspecting `llama-server` Logs:** If local LLM startup fails, inspect `/tmp/llama_server.log` in a Kaggle cell (`!tail -n 50 /tmp/llama_server.log`).

---

## License

This project is licensed under the [MIT License](LICENSE).
