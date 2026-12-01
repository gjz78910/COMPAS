"""Code generation pipeline: local + API backends."""

import os
import re
import sys
import time
from typing import Optional

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from src.config import (
    FIXED_GEN_PARAMS,
    MODEL_REGISTRY,
    PipelineConfig,
    ModelInfo,
)
from src.data import CodeProblem
from src.templates import FormattedPrompt, format_compas_phase2_prompt, format_prompt, extract_code_block
from src.strategies import (
    GenerationResult,
    LLMCallResult,
    run_strategy,
)


# Per-call generation timeout (seconds). Prevents infinite hangs on pathological
# inputs (e.g. thinking models near context-window limit). Override via env var.
_GEN_TIMEOUT_S = int(os.environ.get("COMPAS_GEN_TIMEOUT_S", "3600"))

# Safety buffer (tokens) subtracted from max_context_len when clamping max_new_tokens,
# to leave headroom for the generation-prompt suffix and KV-cache overhead.
_CONTEXT_SAFETY_BUFFER = 64


class _ThinkingBudgetProcessor(LogitsProcessor):
    """Force </think> generation once the CoT token budget is exhausted.

    Mirrors the behaviour of transformers.ThinkingTokenBudgetProcessor (added
    in a recent transformers release not yet on the cluster).  The Qwen3 family
    uses a single special token for </think> (token ID looked up at construction
    time).  At 95 % of budget a soft boost is applied; at 100 % </think> is
    forced unconditionally, reserving the remaining max_new_tokens for code.

    Args:
        think_end_token_id: Token ID of the </think> token.
        max_thinking_tokens: Hard cap on thinking tokens.
    """

    def __init__(self, think_end_token_id: int, max_thinking_tokens: int) -> None:
        self._end_id = think_end_token_id
        self._max = max_thinking_tokens
        self._count = 0

    def __call__(self, input_ids: "torch.LongTensor", scores: "torch.FloatTensor") -> "torch.FloatTensor":
        self._count += 1
        if self._count >= self._max:
            # Hard force: zero out everything except </think>
            scores[:] = float("-inf")
            scores[:, self._end_id] = 0.0
        elif self._count >= int(self._max * 0.95):
            # Soft boost: nudge model toward closing thinking
            scores[:, self._end_id] += 5.0
        return scores


class _TimeoutStoppingCriteria(StoppingCriteria):
    """Stops generation when a wall-clock deadline is exceeded.

    Called by model.generate() after every generated token. If the deadline
    has passed the generation loop exits cleanly and tokens_out reflects
    how many tokens were actually produced before the timeout.
    """

    def __init__(self, deadline: float) -> None:
        self._deadline = deadline

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return time.time() >= self._deadline


class _StopStringCriteria(StoppingCriteria):
    """Stops generation when a designated stop-token ID is produced.

    Used to honour OpenAI-style stop sequences (e.g. "###") for local HF
    models. The stop token is looked up at construction time; generation halts
    as soon as the last emitted token matches any ID in stop_token_ids.
    """

    def __init__(self, stop_token_ids: list[int]) -> None:
        self._stop_ids = set(stop_token_ids)

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return int(input_ids[0, -1]) in self._stop_ids


class LocalHFBackend:
    """Backend for local models via HuggingFace Transformers."""

    def __init__(self, model_info: ModelInfo, use_flash_attention: bool = True, use_quantization: Optional[str] = None):
        """Initialize local HuggingFace model backend.
        
        Args:
            model_info: Model information
            use_flash_attention: If True, use Flash Attention 2 (faster, requires flash-attn package)
            use_quantization: If "4bit" or "8bit", use quantization (reduces memory, requires bitsandbytes)
        """
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_info = model_info
        self._call_count = 0
        model_source = model_info.hf_id
        try:
            from huggingface_hub import snapshot_download

            local_snapshot = snapshot_download(
                repo_id=model_info.hf_id,
                local_files_only=True,
            )
            if os.path.isdir(local_snapshot):
                model_source = local_snapshot
                print(f"[INFO] Loading local HF snapshot: {local_snapshot}")
        except Exception as e:
            print(
                f"[WARN] Local HF snapshot resolution failed for {model_info.hf_id}: {e}; "
                "falling back to repo id."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_source, trust_remote_code=True
        )

        model_config = AutoConfig.from_pretrained(
            model_source,
            trust_remote_code=True,
        )
        is_qwen3_5 = getattr(model_config, "model_type", "") == "qwen3_5"

        # Determine attention implementation
        # Qwen3.5 uses a hybrid linear+full attention architecture; flash_attention_2
        # and SDPA both conflict with the linear attention layers causing NaN outputs.
        # Force eager for qwen3_5 regardless of use_flash_attention.
        if is_qwen3_5:
            attn_impl = "eager"
            print(f"[INFO] Forcing eager attention for qwen3_5 hybrid architecture: {model_info.hf_id}")
        elif use_flash_attention:
            try:
                import flash_attn
                attn_impl = "flash_attention_2"
                print(f"[INFO] Using Flash Attention 2 for {model_info.hf_id}")
            except ImportError:
                print(f"[WARN] flash-attn not installed, falling back to SDPA")
                attn_impl = "sdpa"
        else:
            attn_impl = "sdpa"

        # Setup quantization if requested
        quantization_config = None
        if use_quantization:
            try:
                from transformers import BitsAndBytesConfig
                if use_quantization == "4bit":
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                    print(f"[INFO] Using 4-bit quantization for {model_info.hf_id}")
                elif use_quantization == "8bit":
                    quantization_config = BitsAndBytesConfig(
                        load_in_8bit=True,
                    )
                    print(f"[INFO] Using 8-bit quantization for {model_info.hf_id}")
            except ImportError:
                print(f"[WARN] bitsandbytes not installed, quantization disabled")
                quantization_config = None

        # Determine if this is a large model that needs memory-efficient loading
        # Use Accelerate's init_empty_weights + load_checkpoint_and_dispatch for:
        # - Very large models (>20B parameters estimated) WITHOUT quantization
        # Note: Quantization must be applied during from_pretrained(), so we use standard
        # loading for quantized models (quantization itself reduces memory during loading)
        is_large_model = (
            "32b" in model_info.hf_id.lower() or "30b" in model_info.hf_id.lower() or 
            "34b" in model_info.hf_id.lower() or "40b" in model_info.hf_id.lower() or
            "70b" in model_info.hf_id.lower()
        )
        
        use_memory_efficient_loading = is_large_model and quantization_config is None
        
        if use_memory_efficient_loading:
            # Use Accelerate's memory-efficient loading to avoid OOM during initial load
            # This is for large models WITHOUT quantization
            try:
                from accelerate import init_empty_weights, load_checkpoint_and_dispatch
                import gc
                
                print(f"[INFO] Using Accelerate memory-efficient loading for {model_info.hf_id}")
                
                # Clear GPU cache before loading
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()
                
                # Initialize model with empty weights (no memory allocation)
                with init_empty_weights():
                    model = AutoModelForCausalLM.from_config(
                        model_config,
                        trust_remote_code=True
                    )
                
                # Prepare dispatch kwargs
                # Note: load_checkpoint_and_dispatch doesn't accept trust_remote_code
                dispatch_kwargs = {
                    "checkpoint": model_source,
                    "device_map": "auto",
                    "dtype": "bfloat16",  # Set dtype for memory efficiency
                }
                
                # Set memory limits for large GPUs
                if torch.cuda.is_available():
                    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
                    if gpu_memory > 100:  # Large GPU (H100/H200)
                        # Reserve ~25GB for loading overhead and other operations
                        max_gpu_mem = f"{int(gpu_memory - 25)}GB"
                        dispatch_kwargs["max_memory"] = {0: max_gpu_mem, "cpu": "200GB"}
                        print(f"[INFO] Limiting GPU memory to {max_gpu_mem} during loading")
                
                # Load checkpoint and dispatch incrementally
                self.model = load_checkpoint_and_dispatch(
                    model,
                    **dispatch_kwargs
                )
                
            except ImportError:
                print(f"[WARN] accelerate not available, falling back to standard loading")
                use_memory_efficient_loading = False
            except Exception as e:
                print(f"[WARN] Memory-efficient loading failed: {e}, falling back to standard loading")
                use_memory_efficient_loading = False
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()
        
        if not use_memory_efficient_loading:
            # Standard loading approach (used for quantized models or when accelerate fails)
            model_kwargs = {
                "trust_remote_code": True,
                "device_map": "auto",
                "low_cpu_mem_usage": True,  # Reduces temporary memory spike during loading
                "config": model_config,
            }
            
            # For large models with quantization, use CPU offloading to prevent OOM
            # during the initial loading phase (before quantization is applied)
            # Note: Don't set max_memory for 8-bit direct loading (it handles memory automatically)
            if torch.cuda.is_available() and quantization_config is not None and is_large_model:
                # Check if it's 8-bit (will use direct parameter)
                is_8bit = hasattr(quantization_config, 'load_in_8bit') and quantization_config.load_in_8bit
                if not is_8bit:
                    # For 4-bit, use CPU offloading
                    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
                    if gpu_memory > 100:  # Large GPU (H100/H200)
                        # Reserve significant memory for loading overhead
                        # For H200 (141GB), use only 100GB to be safe
                        max_gpu_mem = f"{int(gpu_memory - 40)}GB"
                        model_kwargs["max_memory"] = {0: max_gpu_mem, "cpu": "200GB"}
                        print(f"[INFO] Using CPU offloading for quantized model: GPU limited to {max_gpu_mem}")
                else:
                    print(f"[INFO] Using 8-bit quantization (direct parameter, no max_memory needed)")
            elif torch.cuda.is_available() and quantization_config is None:
                # Only limit memory for non-quantized models
                # For H200 (141GB), reserve ~25GB for loading overhead
                if torch.cuda.get_device_properties(0).total_memory > 100 * 1024**3:
                    model_kwargs["max_memory"] = {0: "115GB"}
            
            # Clear GPU cache before loading large model (especially important for quantized)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                import gc
                gc.collect()
                if quantization_config is not None:
                    print(f"[INFO] Cleared GPU cache before loading quantized model")
            
            # Add quantization if requested
            if quantization_config is not None:
                # For 8-bit, try using direct parameter first (more compatible)
                # Check if it's 8-bit by looking at the config
                if hasattr(quantization_config, 'load_in_8bit') and quantization_config.load_in_8bit:
                    model_kwargs["load_in_8bit"] = True
                    # Don't use quantization_config for 8-bit to avoid set_submodule issue
                else:
                    # For 4-bit, use BitsAndBytesConfig
                    model_kwargs["quantization_config"] = quantization_config
            else:
                # Only set dtype and attention if not quantized
                model_kwargs["dtype"] = "bfloat16"
                model_kwargs["attn_implementation"] = attn_impl

            self.model = AutoModelForCausalLM.from_pretrained(
                model_source,
                **model_kwargs
            )
        
        # Set to eval mode
        self.model = self.model.eval()

        # NVML energy measurement (GPU only, fails silently if unavailable)
        self._pynvml = None
        self._nvml_handle = None
        if torch.cuda.is_available():
            try:
                import pynvml as _pynvml
                _pynvml.nvmlInit()
                self._nvml_handle = _pynvml.nvmlDeviceGetHandleByIndex(0)
                self._pynvml = _pynvml
                print(f"[INFO] NVML energy measurement enabled")
            except Exception as e:
                print(f"[WARN] NVML energy measurement not available: {e}")

    def call(self, messages: list[dict], sampling_params: dict) -> LLMCallResult:
        t0 = time.time()
        self._call_count += 1

        # Build prompt from messages
        if self.model_info.is_instruct:
            if self.model_info.enable_thinking:
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            else:
                # xcoder (Qwen3-Base-derived fine-tune) must NOT receive enable_thinking —
                # the official X-Coder eval pipeline passes no thinking param to the tokenizer.
                # Other models (qwen, nous) default thinking-on so we suppress explicitly.
                _suppress_thinking = self.model_info.family != "xcoder"
                try:
                    if _suppress_thinking:
                        prompt = self.tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False,
                        )
                    else:
                        prompt = self.tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True,
                        )
                except TypeError:
                    prompt = self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
        else:
            prompt = messages[-1]["content"]

        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        attn_mask = inputs.attention_mask.to(self.model.device)
        tokens_in = len(inputs.input_ids[0])

        temperature = sampling_params.get("temperature", 0.0)
        top_p = sampling_params.get("top_p", 0.75)
        top_k_val = sampling_params.get("top_k", -1)
        freq_penalty = sampling_params.get("frequency_penalty", 0.0)

        # Map frequency_penalty to HuggingFace repetition_penalty:
        # repetition_penalty > 1.0 penalizes repetition, < 1.0 encourages it
        repetition_penalty = 1.0 + freq_penalty

        max_new_tokens = FIXED_GEN_PARAMS["max_new_tokens"]
        env_override = os.environ.get("COMPAS_MAX_NEW_TOKENS")
        if env_override is not None:
            try:
                parsed = int(env_override)
                if parsed > 0:
                    max_new_tokens = parsed
            except ValueError:
                pass

        # Clamp max_new_tokens so that prompt + output fits within the model's
        # context window. Without this, thinking models near their context limit
        # (e.g. XCoder-RL-Qwen3-8B with max_position_embeddings=32768) can hang
        # for hours generating tokens at positions beyond the trained range.
        _ctx_len = getattr(self.model_info, "max_context_len", None)
        if _ctx_len is not None:
            available = _ctx_len - tokens_in - _CONTEXT_SAFETY_BUFFER
            if available <= 0:
                print(
                    f"[WARN] Prompt ({tokens_in} tok) exceeds context window "
                    f"({_ctx_len}); skipping generation.",
                    flush=True,
                )
                return LLMCallResult(
                    text="", tokens_in=tokens_in, tokens_out=0,
                    gen_time=0.0, decode_time=0.0, energy_J=None,
                )
            if max_new_tokens > available:
                print(
                    f"[WARN] Clamping max_new_tokens {max_new_tokens} → {available} "
                    f"(prompt={tokens_in}, context_len={_ctx_len}, "
                    f"buffer={_CONTEXT_SAFETY_BUFFER})",
                    flush=True,
                )
                max_new_tokens = available

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": repetition_penalty,
            "stopping_criteria": StoppingCriteriaList(
                [_TimeoutStoppingCriteria(time.time() + _GEN_TIMEOUT_S)]
            ),
        }

        if temperature == 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            if top_k_val > 0:
                gen_kwargs["top_k"] = top_k_val

        # Add "###" stop token (mirrors official LCB stop=["###"]).
        # Prevents the model from generating commentary after the code block
        # (e.g. "### Explanation:" headers that confuse code extraction).
        stop_ids = self.tokenizer.encode("###", add_special_tokens=False)
        if stop_ids:
            gen_kwargs["stopping_criteria"].append(_StopStringCriteria(stop_ids))

        # Apply thinking-budget processor when model has a thinking_budget.
        # Forces </think> at the budget boundary so remaining tokens are for code.
        # Uses transformers.ThinkingTokenBudgetProcessor if available; otherwise
        # falls back to our own _ThinkingBudgetProcessor implementation.
        thinking_budget = getattr(self.model_info, "thinking_budget", None)
        if thinking_budget is not None and thinking_budget > 0:
            # Resolve </think> token ID from the tokenizer (Qwen3 special token).
            think_end_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
            think_end_id = think_end_ids[-1] if think_end_ids else None
            if think_end_id is not None:
                try:
                    from transformers import ThinkingTokenBudgetProcessor
                    budget_processor = ThinkingTokenBudgetProcessor(
                        self.tokenizer,
                        max_thinking_tokens=thinking_budget,
                    )
                except ImportError:
                    budget_processor = _ThinkingBudgetProcessor(
                        think_end_token_id=think_end_id,
                        max_thinking_tokens=thinking_budget,
                    )
                existing = gen_kwargs.get("logits_processor")
                if existing is None:
                    gen_kwargs["logits_processor"] = LogitsProcessorList([budget_processor])
                else:
                    existing.append(budget_processor)

        energy_before = None
        if self._pynvml is not None:
            try:
                energy_before = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle)
            except Exception:
                pass

        gen_start = time.time()
        with torch.inference_mode():
            outputs = self.model.generate(
                inputs.input_ids,
                attention_mask=attn_mask,
                **gen_kwargs,
            )
        gen_time = time.time() - gen_start

        energy_J = None
        if energy_before is not None:
            try:
                energy_after = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle)
                energy_J = (energy_after - energy_before) / 1000.0  # mJ → J
            except Exception:
                pass

        # Decode only the new tokens (skip the prompt)
        completion = outputs[0][len(inputs.input_ids[0]):]
        tokens_out = len(completion)
        decode_start = time.time()
        text = self.tokenizer.decode(completion, skip_special_tokens=True)
        # Strip <think>...</think> blocks produced by reasoning models.
        text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
        # If the model hit max_new_tokens mid-thinking, </think> is absent.
        # Strip the dangling <think>... to avoid passing raw CoT to code extraction.
        if "<think>" in text and "</think>" not in text:
            text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL).strip()
        decode_time = time.time() - decode_start
        
        total_time = time.time() - t0
        # Heartbeat logging with newline so batch logs remain readable.
        if gen_time > 10 or (self._call_count % 25 == 0):
            gpu_info = ""
            if torch.cuda.is_available():
                device = self.model.device
                if isinstance(device, torch.device) and device.type == "cuda":
                    gpu_mem_allocated = torch.cuda.memory_allocated(device) / 1024**3  # GB
                    gpu_mem_reserved = torch.cuda.memory_reserved(device) / 1024**3  # GB
                    gpu_info = (
                        f" gpu={device.index} mem={gpu_mem_allocated:.1f}GB/{gpu_mem_reserved:.1f}GB"
                    )
            print(
                f"[GEN] call={self._call_count} tokens_in={tokens_in} tokens_out={tokens_out} "
                f"max_new={gen_kwargs['max_new_tokens']} gen={gen_time:.1f}s "
                f"decode={decode_time:.1f}s total={total_time:.1f}s{gpu_info}",
                flush=True,
            )
            sys.stdout.flush()

        return LLMCallResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            time_s=total_time,
            energy_J=energy_J,
        )



class OpenAICompatibleAPIBackend:
    """Backend for OpenAI-compatible chat completion APIs."""

    def __init__(self, model_info: ModelInfo):
        from openai import OpenAI

        self.model_info = model_info
        self.api_key_env = model_info.api_key_env
        self.base_url_env = model_info.api_base_url_env
        self._call_count = 0
        self._tokens_in_total = 0
        self._tokens_out_total = 0
        self._cost_total_usd = 0.0
        self._start_time = time.time()

        if not self.api_key_env:
            raise ValueError(
                f"Model '{model_info.model_id}' is missing api_key_env in MODEL_REGISTRY"
            )

        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise ValueError(
                f"Missing API key env var '{self.api_key_env}' for model '{model_info.model_id}'"
            )

        base_url = ""
        if self.base_url_env:
            base_url = os.environ.get(self.base_url_env, "").strip()
        if not base_url:
            base_url = model_info.api_base_url or ""
        self._base_url = base_url or "(provider default)"

        self._input_price_per_1m = (
            float(model_info.api_input_price_per_1m)
            if model_info.api_input_price_per_1m is not None
            else None
        )
        self._output_price_per_1m = (
            float(model_info.api_output_price_per_1m)
            if model_info.api_output_price_per_1m is not None
            else None
        )
        self._cost_enabled = (
            self._input_price_per_1m is not None
            and self._output_price_per_1m is not None
        )
        self._log_every = 1
        log_every_env = os.environ.get("COMPAS_API_LOG_EVERY", "").strip()
        if log_every_env:
            try:
                parsed = int(log_every_env)
                if parsed > 0:
                    self._log_every = parsed
            except ValueError:
                pass

        # Hard completion cap guard for API calls.
        self._max_completion_tokens = FIXED_GEN_PARAMS["max_new_tokens"]
        cap_env = os.environ.get("COMPAS_API_MAX_TOKENS", "").strip()
        if not cap_env:
            # Keep backward compatibility with existing local override.
            cap_env = os.environ.get("COMPAS_MAX_NEW_TOKENS", "").strip()
        if cap_env:
            try:
                parsed = int(cap_env)
                if parsed > 0:
                    self._max_completion_tokens = parsed
            except ValueError:
                pass

        # Optional fail-fast when provider does not honor cap (to avoid runaway cost).
        self._abort_on_cap_breach = True
        abort_env = os.environ.get("COMPAS_API_ABORT_ON_CAP_BREACH", "").strip().lower()
        if abort_env in ("0", "false", "no", "off"):
            self._abort_on_cap_breach = False
        self._cap_breach_margin = 256
        margin_env = os.environ.get("COMPAS_API_CAP_BREACH_MARGIN", "").strip()
        if margin_env:
            try:
                parsed = int(margin_env)
                if parsed >= 0:
                    self._cap_breach_margin = parsed
            except ValueError:
                pass

        # Model Studio (Qwen API) controls:
        # - disable thinking by default (cost guard)
        # - force zero thinking budget by default
        self._model_studio_enable_thinking = None
        self._model_studio_thinking_budget = None
        if self.model_info.backend == "model_studio_api":
            thinking_env = os.environ.get(
                "COMPAS_MODEL_STUDIO_ENABLE_THINKING", "false"
            ).strip().lower()
            if thinking_env in ("1", "true", "yes", "on"):
                self._model_studio_enable_thinking = True
            elif thinking_env in ("0", "false", "no", "off"):
                self._model_studio_enable_thinking = False

            budget_env = os.environ.get(
                "COMPAS_MODEL_STUDIO_THINKING_BUDGET", "0"
            ).strip()
            if budget_env:
                try:
                    parsed = int(budget_env)
                    if parsed >= 0:
                        self._model_studio_thinking_budget = parsed
                except ValueError:
                    pass

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)

        price_msg = (
            f"in={self._input_price_per_1m}/1M out={self._output_price_per_1m}/1M"
            if self._cost_enabled
            else "in/out price unavailable"
        )
        print(
            f"[API INIT] model={self.model_info.model_id} api_model={self.model_info.api_model} "
            f"base_url={self._base_url} price={price_msg} log_every={self._log_every} "
            f"max_tokens={self._max_completion_tokens} abort_on_cap_breach={self._abort_on_cap_breach}",
            flush=True,
        )
        if self.model_info.backend == "model_studio_api":
            print(
                f"[API INIT] model_studio enable_thinking={self._model_studio_enable_thinking} "
                f"thinking_budget={self._model_studio_thinking_budget}",
                flush=True,
            )

    @staticmethod
    def _usage_int(usage, key: str, default: int = 0) -> int:
        if usage is None:
            return default
        if isinstance(usage, dict):
            return int(usage.get(key, default) or default)
        return int(getattr(usage, key, default) or default)

    @staticmethod
    def _get_cached_prompt_tokens(usage) -> int:
        if usage is None:
            return 0
        details = None
        if isinstance(usage, dict):
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                return int(details.get("cached_tokens", 0) or 0)
            return 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is None:
            return 0
        if isinstance(details, dict):
            return int(details.get("cached_tokens", 0) or 0)
        return int(getattr(details, "cached_tokens", 0) or 0)

    def _estimate_call_cost_usd(self, tokens_in: int, tokens_out: int) -> Optional[float]:
        if not self._cost_enabled:
            return None
        return (
            (tokens_in / 1_000_000.0) * self._input_price_per_1m
            + (tokens_out / 1_000_000.0) * self._output_price_per_1m
        )

    def call(self, messages: list[dict], sampling_params: dict) -> LLMCallResult:
        t0 = time.time()
        call_index = self._call_count + 1

        temperature = sampling_params.get("temperature", 0.0)
        top_p = sampling_params.get("top_p", 0.75)
        # Mistral API constraint: greedy decoding (temperature=0) requires top_p=1.
        # Normalize here so existing COMPAS configs (e.g., low_temperature_decoding with top_p=0.75) work.
        if (
            self.model_info.backend == "mistral_api"
            and float(temperature) == 0.0
            and float(top_p) != 1.0
        ):
            top_p = 1.0

        # DeepSeek-R1's reasoning chain uses "###" as section headers, so applying the
        # LCB stop token would truncate every response.  Skip stop for reasoning-via-content
        # models (identified by family).
        _use_stop = self.model_info.family not in ("deepseek",)
        request_kwargs = {
            "model": self.model_info.api_model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": sampling_params.get("frequency_penalty", 0.0),
            # OpenAI-compatible cap
            "max_tokens": self._max_completion_tokens,
            # Stop at section separator (mirrors official LCB stop=["###"])
            **( {"stop": ["###"]} if _use_stop else {} ),
        }
        if self.model_info.backend == "model_studio_api":
            # Some Model Studio models treat completion cap separately.
            request_kwargs["max_completion_tokens"] = self._max_completion_tokens
            extra_body = {}
            if self._model_studio_enable_thinking is not None:
                extra_body["enable_thinking"] = self._model_studio_enable_thinking
            if self._model_studio_thinking_budget is not None:
                extra_body["thinking_budget"] = self._model_studio_thinking_budget
            if extra_body:
                request_kwargs["extra_body"] = extra_body
        elif not self.model_info.enable_thinking and self.model_info.family == "deepseek":
            request_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            response = self.client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            print(
                f"[API ERROR] model={self.model_info.model_id} call={call_index} "
                f"type={type(exc).__name__} err={exc}",
                flush=True,
            )
            raise

        if not response.choices:
            raise RuntimeError(
                f"API returned no choices for model={self.model_info.model_id} "
                f"call={call_index} (choices={response.choices!r})"
            )
        choice = response.choices[0]
        text = choice.message.content
        # DeepSeek-R1 (and similar reasoning models) may return the reasoning chain in
        # reasoning_content and an empty content field.  Concatenate so code extraction works.
        reasoning = getattr(choice.message, "reasoning_content", None) or ""
        if reasoning and not text:
            text = f"<think>\n{reasoning}\n</think>\n"
        if text:
            text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
            if "<think>" in text and "</think>" not in text:
                text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL).strip()
        usage = getattr(response, "usage", None)
        tokens_in = self._usage_int(usage, "prompt_tokens", 0)
        tokens_out = self._usage_int(usage, "completion_tokens", 0)
        cached_prompt_tokens = self._get_cached_prompt_tokens(usage)
        call_cost_usd = self._estimate_call_cost_usd(tokens_in, tokens_out)

        self._call_count = call_index
        self._tokens_in_total += tokens_in
        self._tokens_out_total += tokens_out
        if call_cost_usd is not None:
            self._cost_total_usd += call_cost_usd

        cap_breached = tokens_out > (self._max_completion_tokens + self._cap_breach_margin)
        breach_msg = ""
        if cap_breached:
            breach_msg = (
                f"cap_breach model={self.model_info.model_id} call={call_index} "
                f"tokens_out={tokens_out} cap={self._max_completion_tokens} "
                f"margin={self._cap_breach_margin}"
            )
            print(f"[API CAP BREACH] {breach_msg}", flush=True)

        elapsed_s = time.time() - t0
        wall_s = time.time() - self._start_time
        should_log = (self._call_count % self._log_every == 0) or elapsed_s >= 20.0
        if should_log:
            cache_msg = (
                f" cached_prompt={cached_prompt_tokens}"
                if cached_prompt_tokens > 0
                else ""
            )
            if call_cost_usd is not None:
                cost_msg = (
                    f" call_cost=${call_cost_usd:.6f} total_cost=${self._cost_total_usd:.6f}"
                )
            else:
                cost_msg = " call_cost=N/A total_cost=N/A"
            print(
                f"[API] model={self.model_info.model_id} call={self._call_count} "
                f"tokens_in={tokens_in} tokens_out={tokens_out}{cache_msg} "
                f"cum_in={self._tokens_in_total} cum_out={self._tokens_out_total}"
                f"{cost_msg} req={elapsed_s:.2f}s wall={wall_s:.1f}s",
                flush=True,
            )

        if cap_breached and self._abort_on_cap_breach:
            raise RuntimeError(f"[NON_RETRYABLE_CAP_BREACH] {breach_msg}")

        return LLMCallResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            time_s=time.time() - t0,
        )


class OpenAIAPIBackend(OpenAICompatibleAPIBackend):
    """Backend for OpenAI API models (registry-configured)."""


class MistralAPIBackend(OpenAICompatibleAPIBackend):
    """Backend for Mistral API models (registry-configured)."""


class ModelStudioAPIBackend(OpenAICompatibleAPIBackend):
    """Backend for Alibaba Model Studio (registry-configured)."""


def create_backend(
    model_id: str,
    use_flash_attention: Optional[bool] = None,
    use_quantization: Optional[str] = None,
):
    """Create the appropriate backend for a model.
    
    Args:
        model_id: Model identifier
        use_flash_attention: If True, use Flash Attention 2. If None, read from env var COMPAS_USE_FLASH_ATTN
        use_quantization: If "4bit" or "8bit", use quantization. If None, read from env var COMPAS_QUANTIZATION
    """
    info = MODEL_REGISTRY[model_id]
    
    # Read from environment variables if not provided
    if use_flash_attention is None:
        use_flash_attention = os.environ.get("COMPAS_USE_FLASH_ATTN", "true").lower() == "true"
    if use_quantization is None:
        use_quantization = os.environ.get("COMPAS_QUANTIZATION", "").lower()
        if use_quantization == "":
            use_quantization = None

    if model_id == "qwen3.5-9b":
        try:
            import transformers  # local import for lightweight startup on non-local jobs

            version_str = str(getattr(transformers, "__version__", "unknown"))

            def _as_tuple(v: str) -> tuple[int, int, int]:
                nums: list[int] = []
                for token in v.split("."):
                    digits = "".join(ch for ch in token if ch.isdigit())
                    if not digits:
                        break
                    nums.append(int(digits))
                    if len(nums) >= 3:
                        break
                while len(nums) < 3:
                    nums.append(0)
                return tuple(nums[:3])

            version_ok = _as_tuple(version_str) >= (4, 51, 0)
            print(
                f"[QWEN3.5 PRECHECK] model={model_id} transformers={version_str} "
                f"required>=4.51 {'OK' if version_ok else 'WARN'}; "
                "chat_template=on; /think-/no_think soft-switch=not relied on",
                flush=True,
            )
        except Exception as e:
            print(
                f"[QWEN3.5 PRECHECK] model={model_id} unable to read transformers version: {e}",
                flush=True,
            )

    # Qwen3.5 checkpoints can be unstable with FA2 in some runtimes.
    # (repeated CUDA illegal-memory-access faults). Force SDPA unless the caller
    # explicitly sets COMPAS_FORCE_FA2=1 to bypass the guard for revalidation.
    force_fa2 = os.environ.get("COMPAS_FORCE_FA2", "0") == "1"
    if model_id.startswith("qwen3.5-") and use_flash_attention and not force_fa2:
        print(f"[WARN] Disabling Flash Attention for {model_id} (stability guard). Set COMPAS_FORCE_FA2=1 to override.")
        use_flash_attention = False
    elif model_id.startswith("qwen3.5-") and use_flash_attention and force_fa2:
        print(f"[INFO] Flash Attention 2 FORCED for {model_id} (COMPAS_FORCE_FA2=1).")
    
    if info.backend == "local":
        return LocalHFBackend(info, use_flash_attention=use_flash_attention, use_quantization=use_quantization)
    elif info.backend == "openai_api":
        return OpenAIAPIBackend(info)
    elif info.backend == "mistral_api":
        return MistralAPIBackend(info)
    elif info.backend == "model_studio_api":
        return ModelStudioAPIBackend(info)
    else:
        raise ValueError(f"Unknown backend: {info.backend}")


def generate_code(
    problem: CodeProblem,
    config: PipelineConfig,
    backend,
    few_shot_examples: Optional[list[dict]] = None,
) -> GenerationResult:
    """Generate code for a problem using a pipeline config.

    This is the main entry point: it formats the prompt, runs the strategy,
    and returns the result with all metrics.
    """
    model_info = MODEL_REGISTRY[config.model_id]

    # Use starter_code as signature when available (LeetCode functional format)
    signature = problem.starter_code if problem.starter_code else problem.signature

    # Format the prompt — phase-2 configs use evolved instruction
    if config.instruction_prefix is not None:
        formatted = format_compas_phase2_prompt(
            instruction=config.instruction_prefix,
            prompt=problem.prompt,
            signature=signature,
            is_instruct=model_info.is_instruct,
        )
    else:
        formatted = format_prompt(
            template_id=config.template_id,
            prompt=problem.prompt,
            signature=signature,
            few_shot_examples=few_shot_examples,
            is_instruct=model_info.is_instruct,
        )

    # Build sampling params dict
    sp = config.sampling_params
    sampling_dict = {
        "temperature": float(sp.temperature),  # Convert to Python float for JSON
        "top_p": float(sp.top_p),
        "frequency_penalty": float(sp.frequency_penalty),
        "top_k": int(sp.top_k),  # -1 = disabled; thinking_decoding preset sets 20 per Qwen3 paper
    }

    # Run the strategy
    result = run_strategy(
        strategy_id=config.strategy_id,
        prompt_system=formatted.system_message,
        prompt_user=formatted.user_message,
        is_chat=formatted.is_chat,
        llm_call_fn=backend.call,
        sampling_params=sampling_dict,
    )

    return result
