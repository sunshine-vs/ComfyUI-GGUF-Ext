# ComfyUI-GGUF
GGUF Quantization support for native ComfyUI models

This is currently very much WIP. These custom nodes provide support for model files stored in the GGUF format popularized by [llama.cpp](https://github.com/ggerganov/llama.cpp).

While quantization wasn't feasible for regular UNET models (conv2d), transformer/DiT models such as flux seem less affected by quantization. This allows running it in much lower bits per weight variable bitrate quants on low-end GPUs. For further VRAM savings, a node to load a quantized version of the T5 text encoder is also included.

![Comfy_Flux1_dev_Q4_0_GGUF_1024](https://github.com/user-attachments/assets/70d16d97-c522-4ef4-9435-633f128644c8)

Note: The "Force/Set CLIP Device" is **NOT** part of this node pack. Do not install it if you only have one GPU. Do not set it to cuda:0 then complain about OOM errors if you do not undestand what it is for. There is not need to copy the workflow above, just use your own workflow and replace the stock "Load Diffusion Model" with the "Unet Loader (GGUF)" node.

## Installation

> [!IMPORTANT]  
> Make sure your ComfyUI is on a recent-enough version to support custom ops when loading the UNET-only.

To install the custom node normally, git clone this repository into your custom nodes folder (`ComfyUI/custom_nodes`) and install the only dependency for inference (`pip install --upgrade gguf`)

```
git clone https://github.com/city96/ComfyUI-GGUF
```

To install the custom node on a standalone ComfyUI release, open a CMD inside the "ComfyUI_windows_portable" folder (where your `run_nvidia_gpu.bat` file is) and use the following commands:

```
git clone https://github.com/city96/ComfyUI-GGUF ComfyUI/custom_nodes/ComfyUI-GGUF
.\python_embeded\python.exe -s -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt
```

On MacOS sequoia, torch 2.4.1 seems to be required, as 2.6.X nightly versions cause a "M1 buffer is not large enough" error. See [this issue](https://github.com/city96/ComfyUI-GGUF/issues/107) for more information/workarounds.

## Usage

Simply use the GGUF Unet loader found under the `bootleg` category. Place the .gguf model files in your `ComfyUI/models/unet` folder.

LoRA loading is experimental but it should work with just the built-in LoRA loader node(s).

Pre-quantized models:

- [flux1-dev GGUF](https://huggingface.co/city96/FLUX.1-dev-gguf)
- [flux1-schnell GGUF](https://huggingface.co/city96/FLUX.1-schnell-gguf)
- [stable-diffusion-3.5-large GGUF](https://huggingface.co/city96/stable-diffusion-3.5-large-gguf)
- [stable-diffusion-3.5-large-turbo GGUF](https://huggingface.co/city96/stable-diffusion-3.5-large-turbo-gguf)

Initial support for quantizing T5 has also been added recently, these can be used using the various `*CLIPLoader (gguf)` nodes which can be used inplace of the regular ones. For the CLIP model, use whatever model you were using before for CLIP. The loader can handle both types of files - `gguf` and regular `safetensors`/`bin`.

This extension provides `CLIPLoader (GGUF)` while preserving its `CLIP` output for conditioning workflows. It scans `models/text_encoders`, `models/clip`, and `models/LLM` for GGUF encoders. Select the matching optional `mmproj` GGUF to enable image input; leave it set to `None` for text-only use. Safetensors and `.bin` encoders continue to use ComfyUI's regular loader, and any selected `mmproj` is ignored for those formats.

Use `Generate Text (Advanced)` for text generation or image descriptions. It lists the same encoder files as `CLIPLoader (GGUF)`, including GGUF, safetensors, and other supported formats. GGUF text generation uses CUDA-enabled `llama-cpp-python`; other formats use ComfyUI's native text encoder and MTP support. The image and matching `mmproj` are optional, and `mmproj` is ignored for non-GGUF models. Text generation requires a checkpoint with an LM head; encoder-only checkpoints such as Flux.2 Qwen3.8 can encode prompts but cannot generate text. In GGUF thinking mode, reasoning is limited to half the output and context budgets so tokens remain available for the final response. Qwen4 uses its embedded GGUF chat template, and special-token boundaries are preserved to separate reasoning from the final response. The live preview streams both reasoning and final text. The console progress bar counts generated tokens against the configured token limit. The node has separate final-text and reasoning outputs, an optional system prompt, Chinese/English prompt instructions, and an option to unload ComfyUI-managed models after generation. Its UI labels follow the ComfyUI language setting. It does not change ComfyUI's native `Generate Text` node or the `CLIPLoader (GGUF)` output. The node ID is now `AdvancedTextGenerator`; replace prior Qwen35 image-caption nodes in existing workflows.

- [t5_v1.1-xxl GGUF](https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf)

See the instructions in the [tools](https://github.com/city96/ComfyUI-GGUF/tree/main/tools) folder for how to create your own quants.
