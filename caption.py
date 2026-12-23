import base64
import gc
import io
from time import monotonic

import numpy as np
from PIL import Image

import comfy.model_management
from comfy.text_encoders.token_stream import stream_generated_tokens
import folder_paths
from server import PromptServer

from .nodes import CLIPLoaderGGUF

try:
    from llama_cpp import Llama, llama_cpp
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter, Qwen35ChatHandler as QwenVisionChatHandler
    from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
except ImportError as e:
    Llama = None
    llama_cpp = None
    Jinja2ChatFormatter = None
    QwenVisionChatHandler = None
    SpecConfig = None
    SpeculativeType = None
    LLAMA_CPP_IMPORT_ERROR = e
else:
    LLAMA_CPP_IMPORT_ERROR = None


def _text_chat_handler(enable_thinking):
    class TextChatFormatter(Jinja2ChatFormatter):
        def __init__(self):
            super().__init__(
                template=QwenVisionChatHandler.CHAT_FORMAT,
                eos_token="<|im_end|>",
                bos_token="<|im_start|>",
            )

        def __call__(self, **kwargs):
            kwargs.update(
                enable_thinking=enable_thinking,
                add_vision_id=True,
                preserve_thinking=False,
            )
            return super().__call__(**kwargs)

    return TextChatFormatter().to_chat_handler()


def _split_response(text, reasoning, thinking):
    text = text.strip()
    for stop_token in ("<|im_end|>", "<|endoftext|>"):
        if text.endswith(stop_token):
            text = text[:-len(stop_token)].rstrip()
    if thinking:
        if "</think>" in text:
            tagged_reasoning, _, text = text.partition("</think>")
            if not reasoning:
                reasoning = tagged_reasoning
        elif not reasoning:
            reasoning, text = text, ""
        reasoning = reasoning.replace("<think>", "", 1).strip()
    else:
        reasoning = ""
    return text.strip(), reasoning


def _show_thinking(text, unique_id, last_text, last_update, force=False):
    server = getattr(PromptServer, "instance", None)
    if server is None or unique_id is None:
        return last_text, last_update
    now = monotonic()
    _, thinking = _split_response(text, "", True)
    if thinking and thinking != last_text and (force or now - last_update >= 0.1):
        client_id = server.client_id
        server.send_progress_text(thinking, unique_id, client_id)
        return thinking, now
    return last_text, last_update


def _llama_mtp_config(mode):
    if mode == "off":
        return None
    draft_n_max = 3 if mode == "auto" else int(mode)
    return SpecConfig(
        spec_type=SpeculativeType.DRAFT_MTP,
        draft_n_max=draft_n_max,
    )


def _gguf_has_mtp(model_path):
    from gguf import GGUFReader

    reader = GGUFReader(model_path)
    return any(".nextn." in tensor.name.lower() for tensor in reader.tensors)


def _clear_memory():
    gc.collect()
    comfy.model_management.soft_empty_cache()


def _generate_native(clip, prompt, image, system_prompt, thinking, max_tokens,
                     temperature, seed, mtp, unique_id):
    tokens = clip.tokenize(
        prompt,
        image=image,
        thinking=thinking,
        system_prompt=system_prompt,
        min_length=1,
    )
    sampling = {
        "do_sample": True,
        "max_length": max_tokens,
        "temperature": temperature,
        "top_k": 40,
        "top_p": 0.9,
        "min_p": 0.05,
        "repetition_penalty": 1.05,
        "seed": seed,
        "mtp": {"off": False, "auto": True}.get(mtp, mtp),
    }

    if thinking:
        last_text = None
        last_update = 0.0

        def update_preview(ids):
            nonlocal last_text, last_update
            generated = clip.decode(ids).rstrip("\ufffd")
            last_text, last_update = _show_thinking(
                generated, unique_id, last_text, last_update
            )

        with stream_generated_tokens(update_preview):
            generated_ids = clip.generate(tokens, **sampling)
        generated_text = clip.decode(generated_ids)
        _show_thinking(generated_text, unique_id, last_text, last_update, force=True)
    else:
        generated_ids = clip.generate(tokens, **sampling)
        generated_text = clip.decode(generated_ids)

    return _split_response(generated_text, "", thinking)


def _validate_generation_head(clip, model_name):
    qwen3_8b = getattr(clip.cond_stage_model, "qwen3_8b", None)
    if qwen3_8b is None:
        return

    model = qwen3_8b.transformer.model
    if model.config.lm_head and model.lm_head.weight is None:
        raise RuntimeError(
            f"{model_name} is an encoder-only Qwen3.8 checkpoint without "
            "model.lm_head.weight. It can encode prompts but cannot generate "
            "text; select a generative checkpoint that includes an LM head."
        )


class AdvancedTextGenerator:
    @classmethod
    def INPUT_TYPES(cls):
        base = CLIPLoaderGGUF.INPUT_TYPES()
        mmproj_names = [
            name for name in folder_paths.get_filename_list("clip_gguf")
            if "mmproj" in name.lower()
        ]
        return {
            "required": {
                "model_name": (CLIPLoaderGGUF.get_filename_list(), {
                    "tooltip": "Select a text encoder from the same folders as CLIPLoader (GGUF).",
                }),
                "type": base["required"]["type"],
                "prompt": ("STRING", {
                    "default": "Describe the image or answer the prompt concisely.",
                    "multiline": True,
                    "tooltip": "User request. Connect an image optionally for vision models.",
                }),
                "thinking": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable model reasoning. The thinking output is empty when disabled.",
                }),
                "add_language_prompt": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Append an instruction asking both reasoning and final text to use the selected language.",
                }),
                "output_language": (["Chinese", "English"], {
                    "default": "Chinese",
                    "tooltip": "Language requirement added when the language prompt switch is enabled.",
                }),
                "mtp": (["auto", "off", "2", "3", "4", "5"], {
                    "default": "auto",
                    "tooltip": "Auto uses MTP when present; numeric values set the speculative draft depth.",
                }),
                "max_size": ("INT", {
                    "default": 384, "min": 128, "max": 4096, "step": 32,
                    "tooltip": "Maximum image side in pixels. Images are resized before vision inference.",
                }),
                "max_tokens": ("INT", {
                    "default": 256, "min": 1, "max": 4096, "step": 1,
                    "tooltip": "Maximum combined reasoning and answer tokens. GGUF thinking reserves up to half for reasoning.",
                }),
                "n_ctx": ("INT", {
                    "default": 2048, "min": 1024, "max": 32768, "step": 128,
                    "tooltip": "Context window size in tokens.",
                }),
                "n_gpu_layers": ("INT", {
                    "default": 32,
                    "min": 0,
                    "max": 128,
                    "step": 1,
                    "tooltip": "Set to 0 for CPU-only, or lower it if other models share VRAM.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": "Sampling temperature.",
                }),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0x7fffffffffffffff, "step": 1,
                    "tooltip": "Generation seed.",
                }),
                "unload_model": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Unload ComfyUI-managed text encoders and clear cached memory after generation. llama.cpp models are always closed after use.",
                }),
            },
            "optional": {
                "mmproj_name": (["None"] + mmproj_names, {
                    "default": "None",
                    "tooltip": "For GGUF vision models, select the matching mmproj when an image is connected.",
                }),
                "image": ("IMAGE", {
                    "tooltip": "Optional image input. GGUF models require a matching mmproj selection.",
                }),
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Optional system message sent before the user prompt.",
                }),
                "device": (["default", "cpu"], {
                    "default": "default",
                    "advanced": True,
                    "tooltip": "Device placement for non-GGUF encoders.",
                }),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "thinking")
    OUTPUT_TOOLTIPS = (
        "Final response text. GGUF thinking reserves up to half the token limit for reasoning.",
        "Reasoning text, streamed to the node during generation. Empty when thinking mode is disabled.",
    )
    FUNCTION = "generate_text"
    CATEGORY = "bootleg"
    TITLE = "Generate Text (Advanced)"
    DESCRIPTION = (
        "Generate text with supported ComfyUI text encoders. Supports GGUF, "
        "safetensors and other formats found by CLIPLoader (GGUF). Optionally "
        "connect an image; GGUF vision models also require their matching mmproj. "
        "Text generation requires a checkpoint with an LM head. When GGUF "
        "thinking is enabled, up to half the token limit is reserved for reasoning "
        "so tokens remain for the final text. Reasoning streams to the node and is "
        "returned separately. Optionally unload ComfyUI-managed models and clear "
        "cached memory after generation."
    )

    def generate_text(
        self, model_name, type, prompt, thinking, add_language_prompt,
        output_language, mtp, max_size, max_tokens, n_ctx, n_gpu_layers,
        temperature, seed, mmproj_name="None", image=None, system_prompt="",
        device="default", unload_model=True, unique_id=None,
    ):
        if add_language_prompt:
            language_instructions = {
                "Chinese": "请在思考过程和最终回答中都只使用简体中文，不要使用英语。",
                "English": "Use English only in both your reasoning and final answer. Do not use Chinese.",
            }
            if output_language not in language_instructions:
                raise ValueError(f"Unsupported output language: {output_language}")
            language_instruction = language_instructions[output_language]
            system_prompt = "\n\n".join(
                part for part in (system_prompt.strip(), language_instruction) if part
            )

        if not model_name.lower().endswith(".gguf"):
            clip = CLIPLoaderGGUF().load_clip(
                model_name,
                type=type,
                device=device,
                mmproj_name=mmproj_name,
            )[0]
            try:
                _validate_generation_head(clip, model_name)
                return _generate_native(
                    clip, prompt, image, system_prompt, thinking, max_tokens,
                    temperature, seed, mtp, unique_id,
                )
            finally:
                if unload_model:
                    comfy.model_management.unload_model_and_clones(
                        clip.patcher, unload_additional_models=False
                    )
                    clip = None
                    _clear_memory()

        if Llama is None:
            raise RuntimeError(
                "GGUF generation requires llama-cpp-python."
            ) from LLAMA_CPP_IMPORT_ERROR
        if n_gpu_layers > 0 and not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError("The installed llama-cpp-python has no CUDA GPU offload support.")
        model_path = folder_paths.get_full_path("clip_gguf", model_name)
        if model_path is None:
            model_path = folder_paths.get_full_path("text_encoders", model_name)
        if model_path is None:
            raise FileNotFoundError(f"GGUF text encoder not found: {model_name}")
        if mtp != "off" and not _gguf_has_mtp(model_path):
            if mtp == "auto":
                speculative = None
            else:
                raise ValueError(f"MTP was selected, but the GGUF model has no embedded MTP weights: {model_name}")
        else:
            speculative = _llama_mtp_config(mtp)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        vision_handler = None
        if image is None:
            user_content = prompt
            chat_handler = _text_chat_handler(thinking)
        else:
            if not mmproj_name or mmproj_name == "None":
                raise ValueError("An image input requires a matching mmproj selection.")
            mmproj_path = folder_paths.get_full_path("clip_gguf", mmproj_name)
            if mmproj_path is None:
                raise FileNotFoundError(f"mmproj GGUF not found: {mmproj_name}")

            user_content = [{"type": "text", "text": prompt}]
            for frame in image.detach().cpu():
                pixels = np.clip(255.0 * frame.numpy(), 0, 255).astype(np.uint8)
                pil_image = Image.fromarray(pixels).convert("RGB")
                pil_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                encoded = io.BytesIO()
                pil_image.save(encoded, format="JPEG", quality=90)
                data = base64.b64encode(encoded.getvalue()).decode("ascii")
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{data}"},
                })
            if any(name in model_name.lower() for name in ("qwen3.5", "qwen35", "qwen3.6", "qwen36")):
                vision_handler = QwenVisionChatHandler(
                    clip_model_path=mmproj_path,
                    enable_thinking=thinking,
                    verbose=False,
                )
                chat_handler = vision_handler
            else:
                chat_handler = None

        messages.append({"role": "user", "content": user_content})
        model = None
        try:
            model = Llama(
                model_path=model_path,
                chat_handler=chat_handler,
                mmproj_path=mmproj_path if image is not None and vision_handler is None else None,
                n_gpu_layers=n_gpu_layers,
                n_ctx=n_ctx,
                n_batch=256,
                n_threads=8,
                n_threads_batch=12,
                use_mmap=True,
                speculative=speculative,
                verbose=False,
            )
            sampling = {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "seed": seed,
                "top_k": 40,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.05,
            }
            if thinking:
                server = getattr(PromptServer, "instance", None)
                client_id = server.client_id if server is not None and unique_id is not None else None
                generated = []
                streamed_reasoning = []
                last_update = 0.0
                last_sent_thinking = None
                stream_options = {
                    "reasoning_start_in_prompt": True,
                    "reasoning_budget": max_tokens // 2,
                }
                for chunk in model.create_chat_completion(
                    **sampling, stream=True, **stream_options
                ):
                    delta = chunk["choices"][0]["delta"]
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content")
                    if content:
                        generated.append(content)
                    if reasoning:
                        streamed_reasoning.append(reasoning)

                    now = monotonic()
                    if server is not None and unique_id is not None and now - last_update >= 0.1:
                        _, partial_thinking = _split_response(
                            "".join(generated), "".join(streamed_reasoning), True
                        )
                        if partial_thinking and partial_thinking != last_sent_thinking:
                            server.send_progress_text(partial_thinking, unique_id, client_id)
                            last_update = now
                            last_sent_thinking = partial_thinking

                text, reasoning = _split_response(
                    "".join(generated), "".join(streamed_reasoning), True
                )
                if (
                    server is not None
                    and unique_id is not None
                    and reasoning
                    and reasoning != last_sent_thinking
                ):
                    server.send_progress_text(reasoning, unique_id, client_id)
            else:
                result = model.create_chat_completion(**sampling)
                response = result["choices"][0]["message"]
                text = response.get("content") or ""
                reasoning = response.get("reasoning_content") or ""
                if not isinstance(text, str) or not isinstance(reasoning, str):
                    raise TypeError("GGUF model returned a non-text response.")
                text, reasoning = _split_response(text, reasoning, False)
            return (text.strip(), reasoning)
        finally:
            if model is not None:
                model.close()
                model = None
            elif vision_handler is not None:
                vision_handler.close()
            if unload_model:
                _clear_memory()


NODE_CLASS_MAPPINGS = {
    "AdvancedTextGenerator": AdvancedTextGenerator,
}
