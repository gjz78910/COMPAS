"""Configuration dataclass and config library for the routing experiment."""

import os
from dataclasses import dataclass
from itertools import product
from typing import Optional


ALL_PROMPT_IDS = ["zero_shot", "few_shot", "chain_of_thought", "structured_chain_of_thought", "self_planning", "expert_zero_shot", "trace_through", "constraint_first", "pattern_match", "expert_few_shot"]
DEFAULT_SEARCH_PROMPT_IDS = ["zero_shot", "few_shot", "chain_of_thought", "structured_chain_of_thought", "self_planning"]


def _parse_search_prompt_ids() -> list[str]:
    """Parse template search space from env.

    Env var:
    - COMPAS_SEARCH_PROMPT_IDS, comma-separated template IDs (e.g. "zero_shot,few_shot,chain_of_thought,structured_chain_of_thought,self_planning")

    The default search space uses the first five prompt families. The remaining
    prompt families stay available for explicit trials.
    """
    raw = os.getenv("COMPAS_SEARCH_PROMPT_IDS", "").strip()
    if not raw:
        return list(DEFAULT_SEARCH_PROMPT_IDS)

    values: list[str] = []
    for token in raw.split(","):
        tid = token.strip()
        if not tid:
            continue
        if tid in ALL_PROMPT_IDS and tid not in values:
            values.append(tid)

    return values or list(DEFAULT_SEARCH_PROMPT_IDS)


PROMPT_IDS = _parse_search_prompt_ids()
GENERATION_STRATEGY_IDS = ["single_pass", "self_reflection", "test_driven"]


def _parse_float_grid_values(env_name: str, default_values: list[float]) -> list[float]:
    """Parse comma-separated float grid values from env, preserving order."""
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return list(default_values)

    values: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if value not in values:
            values.append(value)
    return values or list(default_values)


@dataclass(frozen=True)
class SamplingParams:
    """Sampling hyperparameters for code generation.

    Based on Arora et al. 2024, Du et al. 2025, Donato et al. 2025:
    - Low temperatures (<0.5) often best for single-sample code correctness
    - Lower top_p (<=0.75) tends to be better for code
    - Mild frequency_penalty near 0.0 because repetition is often necessary in code
    """
    temperature: float = 0.0
    top_p: float = 0.75
    frequency_penalty: float = 0.0
    top_k: int = -1  # -1 = disabled; set to 20 for Qwen3-family thinking/extended-reasoning models

    @property
    def sampling_id(self) -> str:
        """Generate a unique ID for this sampling configuration."""
        return f"t{self.temperature}_p{self.top_p}_f{self.frequency_penalty}"


# Hyperparameter grid (optionally overridden via env)
DEFAULT_TEMPERATURE_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]
DEFAULT_TOP_P_VALUES = [0.05, 0.15, 0.35, 0.55, 0.75, 0.95]

TEMPERATURE_VALUES = _parse_float_grid_values(
    "COMPAS_TEMPERATURE_VALUES",
    DEFAULT_TEMPERATURE_VALUES,
)
TOP_P_VALUES = _parse_float_grid_values(
    "COMPAS_TOP_P_VALUES",
    DEFAULT_TOP_P_VALUES,
)


def _parse_frequency_penalty_values() -> list[float]:
    """Parse frequency penalty values from env.

    Env var:
    - COMPAS_FREQUENCY_PENALTY_VALUES, comma-separated floats
      Example: "-0.5,-0.1,0.0,0.1,0.5"

    Default grid [-0.5, -0.1, 0.0, 0.1, 0.5] is used by the joint phase-2
    sampler.  Set env var to override (e.g. "0.0" to disable penalty tuning).
    """
    raw = os.getenv("COMPAS_FREQUENCY_PENALTY_VALUES", "").strip()
    if not raw:
        return [-0.5, -0.1, 0.0, 0.1, 0.5]

    values: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if value not in values:
            values.append(value)

    return values or [0.0]


FREQUENCY_PENALTY_VALUES = _parse_frequency_penalty_values()


def build_sampling_grid() -> dict[str, SamplingParams]:
    """Build all sampling parameter combinations.

    Returns dict mapping sampling_id -> SamplingParams.
    Total: len(TEMPERATURE_VALUES) * len(TOP_P_VALUES) * len(FREQUENCY_PENALTY_VALUES).
    """
    grid = {}
    for temp in TEMPERATURE_VALUES:
        for top_p in TOP_P_VALUES:
            for freq_pen in FREQUENCY_PENALTY_VALUES:
                params = SamplingParams(
                    temperature=temp,
                    top_p=top_p,
                    frequency_penalty=freq_pen,
                )
                grid[params.sampling_id] = params
    return grid


# Full sampling grid
SAMPLING_GRID = build_sampling_grid()

# Legacy presets for backwards compatibility
low_temperature_decoding = SamplingParams(temperature=0.0, top_p=0.75)
balanced_decoding = SamplingParams(temperature=0.4, top_p=0.55)
high_temperature_decoding = SamplingParams(temperature=0.8, top_p=0.35)
# default_decoding: t0.0/p0.55/f0.0, the paper's canonical "Default" (no-search)
# baseline config for LiveCodeBench -- matches CodeGenPhase2AdapterJoint's
# _seed_candidate() docstring ("the real Default replay config") and the
# actual config_id recorded in the reported Default runs' raw results.
default_decoding = SamplingParams(temperature=0.0, top_p=0.55)
# thinking_decoding: Thinking/extended-reasoning preset for Qwen3-family models (coding tasks).
# Official Qwen docs (thinking mode, precise coding): temp=0.6, top_p=0.95, top_k=20.
# Confirmed by evalscope Qwen3 best-practice guide.
thinking_decoding = SamplingParams(temperature=0.6, top_p=0.95, top_k=20)
# thinking_decoding_no_top_k: Same temp/top_p as thinking_decoding but no top_k, for thinking-model families where
# top_k filtering should be left off.
thinking_decoding_no_top_k = SamplingParams(temperature=0.6, top_p=0.95)
SAMPLING_PRESETS = {"low_temperature_decoding": low_temperature_decoding, "balanced_decoding": balanced_decoding, "high_temperature_decoding": high_temperature_decoding, "default_decoding": default_decoding, "thinking_decoding": thinking_decoding, "thinking_decoding_no_top_k": thinking_decoding_no_top_k}


@dataclass(frozen=True)
class PipelineConfig:
    """A single pipeline configuration: model x template x strategy x sampling."""
    model_id: str
    template_id: str   # named prompt family, or "phase2" for evolved prompts
    strategy_id: str   # single_pass, self_reflection, test_driven
    sampling_id: str   # e.g., "t0.0_p1.0_f0.0_r0.0"
    instruction_prefix: Optional[str] = None  # Phase-2: evolved instruction text; None = use template

    @property
    def config_id(self) -> str:
        base = f"{self.model_id}__{self.template_id}__{self.strategy_id}__{self.sampling_id}"
        if self.instruction_prefix is not None:
            import hashlib
            h = hashlib.sha256(self.instruction_prefix.encode()).hexdigest()[:8]
            return f"{base}__ip{h}"
        return base

    @property
    def sampling_params(self) -> SamplingParams:
        # Check full grid first, then legacy presets
        if self.sampling_id in SAMPLING_GRID:
            return SAMPLING_GRID[self.sampling_id]
        if self.sampling_id in SAMPLING_PRESETS:
            return SAMPLING_PRESETS[self.sampling_id]
        # Parse continuous values from NSGA-II (format: t{temp}_p{top_p}_f{freq})
        try:
            import re
            match = re.match(r"t([0-9.]+)_p([0-9.]+)_f([0-9.+-]+)", self.sampling_id)
            if match:
                temp = float(match.group(1))
                top_p = float(match.group(2))
                freq_pen = float(match.group(3))
                return SamplingParams(
                    temperature=temp,
                    top_p=top_p,
                    frequency_penalty=freq_pen,
                )
        except (ValueError, AttributeError):
            pass
        raise KeyError(f"Invalid sampling_id: {self.sampling_id}")

    @property
    def model_info(self) -> "ModelInfo":
        return MODEL_REGISTRY[self.model_id]

    @property
    def is_cheap(self) -> bool:
        """True if this config uses a small/cheap model."""
        return self.model_info.size_label == "small"


def default_pipeline_config(model_id: str) -> PipelineConfig:
    """Project default config used by default-config baseline."""
    # Priority: thinking_sampling_id (thinking models) > default_sampling_id (per-model
    # override, e.g. xcoder uses thinking_decoding per paper) > global default "low_temperature_decoding".
    model_info = MODEL_REGISTRY.get(model_id)
    if model_info and model_info.enable_thinking and model_info.thinking_sampling_id:
        sid = model_info.thinking_sampling_id
    elif model_info and model_info.default_sampling_id:
        sid = model_info.default_sampling_id
    else:
        sid = "low_temperature_decoding"
    return PipelineConfig(
        model_id=model_id,
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id=sid,
    )


# Fixed generation parameters (not varied)
FIXED_GEN_PARAMS = {
    # Match LiveCodeBench defaults more closely to reduce truncation errors.
    "max_new_tokens": 2000,
    "repetition_penalty": 1.0,
}


# --- Model registry ---

@dataclass
class ModelInfo:
    model_id: str
    family: str
    size_label: str  # "small" or "large"
    param_size_b: float  # Parameter count in billions (for cost ranking)
    backend: str     # "local", "openai_api", "mistral_api", "model_studio_api"
    hf_id: Optional[str] = None       # HuggingFace model ID (for local)
    api_model: Optional[str] = None   # API model name
    api_key_env: Optional[str] = None
    api_base_url_env: Optional[str] = None
    api_base_url: Optional[str] = None
    api_input_price_per_1m: Optional[float] = None
    api_output_price_per_1m: Optional[float] = None
    is_instruct: bool = True
    enable_thinking: bool = False  # Pass enable_thinking=True to apply_chat_template (Qwen3-family)
    max_context_len: Optional[int] = None  # max_position_embeddings; None = no explicit limit
    thinking_budget: Optional[int] = None  # Token budget for CoT chain; remainder reserved for code
    thinking_sampling_id: Optional[str] = None  # Sampling preset override for thinking mode (e.g. "thinking_decoding")
    default_sampling_id: Optional[str] = None  # Override default "low_temperature_decoding" sampling for non-thinking models
    default_n_samples: int = 8  # Minimum n_samples for evaluation; thinking models should use 10
    compatible_templates: tuple = tuple(ALL_PROMPT_IDS)
    # v3 COMPAS: model-specific sampling search domains.
    # None means "use the global DEFAULT_*_VALUES".
    # Override for models with API constraints (e.g. deepseek-v4-flash rejects top_p=0.0).
    v3_temperature_values: Optional[list] = None
    v3_top_p_values: Optional[list] = None
    v3_frequency_penalty_values: Optional[list] = None


MODEL_REGISTRY = {
    # Devstral (Mistral API)
    "devstral-small": ModelInfo(
        model_id="devstral-small",
        family="devstral",
        size_label="small",
        param_size_b=24.0,
        backend="mistral_api",
        api_model="labs-devstral-small-2512",
        api_key_env="MISTRAL_API_KEY",
        api_base_url_env="MISTRAL_BASE_URL",
        api_base_url="https://api.mistral.ai/v1",
        api_input_price_per_1m=0.10,
        api_output_price_per_1m=0.30,
    ),
    "devstral-large": ModelInfo(
        model_id="devstral-large",
        family="devstral",
        size_label="large",
        param_size_b=123.0,
        backend="mistral_api",
        api_model="devstral-2512",
        api_key_env="MISTRAL_API_KEY",
        api_base_url_env="MISTRAL_BASE_URL",
        api_base_url="https://api.mistral.ai/v1",
        api_input_price_per_1m=0.40,
        api_output_price_per_1m=2.00,
    ),
    # Qwen API models via Model Studio (OpenAI-compatible; MODEL_STUDIO_BASE_URL
    # env var points at whichever region endpoint is configured -- currently
    # a cn-beijing workspace endpoint, not the dashscope-intl default below).
    "qwen3.5-flash": ModelInfo(
        model_id="qwen3.5-flash",
        family="qwen",
        size_label="large",
        param_size_b=35.0,
        backend="model_studio_api",
        api_model="qwen3.5-flash",
        api_key_env="MODEL_STUDIO_API_KEY",
        api_base_url_env="MODEL_STUDIO_BASE_URL",
        api_base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        enable_thinking=False,  # Qwen3.5 defaults to thinking-on; force off (cost guard)
        api_input_price_per_1m=0.07,
        api_output_price_per_1m=0.26,
    ),
    "qwen3.5-plus": ModelInfo(
        model_id="qwen3.5-plus",
        family="qwen",
        size_label="large",
        param_size_b=35.0,
        backend="model_studio_api",
        api_model="qwen3.5-plus",
        api_key_env="MODEL_STUDIO_API_KEY",
        api_base_url_env="MODEL_STUDIO_BASE_URL",
        api_base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        api_input_price_per_1m=0.40,
        api_output_price_per_1m=1.20,
    ),
    "deepseek-v4-flash": ModelInfo(
        model_id="deepseek-v4-flash",
        family="deepseek",
        size_label="large",
        param_size_b=671.0,
        backend="openai_api",
        api_model="deepseek-v4-flash",
        api_key_env="DEEPSEEK_API_KEY",
        api_base_url_env="DEEPSEEK_BASE_URL",
        api_base_url="https://api.deepseek.com",
        enable_thinking=False,
        default_n_samples=1,
        v3_top_p_values=[0.05, 0.15, 0.35, 0.55, 0.75, 0.95],
        api_input_price_per_1m=0.14,
        api_output_price_per_1m=0.28,
    ),
    "deepseek-v4-pro": ModelInfo(
        model_id="deepseek-v4-pro",
        family="deepseek",
        size_label="large",
        param_size_b=671.0,
        backend="openai_api",
        api_model="deepseek-v4-pro",
        api_key_env="DEEPSEEK_API_KEY",
        api_base_url_env="DEEPSEEK_BASE_URL",
        api_base_url="https://api.deepseek.com",
        enable_thinking=False,
        default_n_samples=1,
        v3_top_p_values=[0.05, 0.15, 0.35, 0.55, 0.75, 0.95],
        api_input_price_per_1m=0.435,
        api_output_price_per_1m=0.87,
    ),
}


def build_config_library(
    model_ids: list[str] | None = None,
    template_ids: list[str] | None = None,
    strategy_ids: list[str] | None = None,
    sampling_ids: list[str] | None = None,
    use_full_sampling_grid: bool = False,
) -> list[PipelineConfig]:
    """Build all valid (model x template x strategy x sampling) configs.

    Args:
        model_ids: List of model IDs (default: all 8 models)
        template_ids: Prompt-family identifiers to search.
        strategy_ids: Generation-strategy identifiers to search.
        sampling_ids: List of sampling IDs (default: low_temperature_decoding-high_temperature_decoding legacy presets)
        use_full_sampling_grid: If True, use all 240 sampling configs

    Returns:
        List of PipelineConfig objects.

    Note: Respects model-template compatibility.
    """
    if model_ids is None:
        model_ids = list(MODEL_REGISTRY.keys())
    if template_ids is None:
        template_ids = PROMPT_IDS
    if strategy_ids is None:
        strategy_ids = GENERATION_STRATEGY_IDS
    if sampling_ids is None:
        if use_full_sampling_grid:
            sampling_ids = list(SAMPLING_GRID.keys())
        else:
            sampling_ids = ["low_temperature_decoding", "balanced_decoding", "high_temperature_decoding"]

    configs = []
    for mid, tid, sid, hid in product(model_ids, template_ids, strategy_ids, sampling_ids):
        info = MODEL_REGISTRY[mid]
        if tid in info.compatible_templates:
            configs.append(PipelineConfig(
                model_id=mid,
                template_id=tid,
                strategy_id=sid,
                sampling_id=hid,
            ))
    return configs


def build_full_config_library() -> list[PipelineConfig]:
    """Build the complete config library with all configurations.

    Includes all prompt families, all generation strategies, and the full sampling grid.
    """
    return build_config_library(
        template_ids=ALL_PROMPT_IDS,
        use_full_sampling_grid=True,
    )


# --- Demo config library (small subset for initial testing) ---

def get_v3_sampling_domains(model_id: str) -> tuple[list[float], list[float], list[float]]:
    """Return (temperature_values, top_p_values, frequency_penalty_values) for v3 sampling search.

    Uses model-specific overrides from ModelInfo if set; otherwise falls back to global defaults.
    Non-thinking models only: call assert_v3_model_valid() before using in a v3 run.
    """
    info = MODEL_REGISTRY.get(model_id)
    temps = list(info.v3_temperature_values) if (info and info.v3_temperature_values is not None) else list(DEFAULT_TEMPERATURE_VALUES)
    top_ps = list(info.v3_top_p_values) if (info and info.v3_top_p_values is not None) else list(DEFAULT_TOP_P_VALUES)
    freq_pens = list(info.v3_frequency_penalty_values) if (info and info.v3_frequency_penalty_values is not None) else [0.0]
    return temps, top_ps, freq_pens


def assert_v3_model_valid(model_id: str) -> None:
    """Raise ValueError if model is a thinking model (not valid for v3 COMPAS)."""
    info = MODEL_REGISTRY.get(model_id)
    if info is None:
        raise ValueError(f"Unknown model_id: {model_id!r}")
    if info.enable_thinking and info.thinking_sampling_id is not None:
        raise ValueError(
            f"Model {model_id!r} is a thinking model (enable_thinking=True, "
            f"thinking_sampling_id={info.thinking_sampling_id!r}). "
            "COMPAS requires non-thinking models only."
        )


def build_demo_config_library() -> list[PipelineConfig]:
    """Small config library for the demo: 2 models x 3 templates x 2 strategies x 2 sampling."""
    return build_config_library(
        model_ids=["deepseek-v4-flash", "deepseek-v4-pro"],
        template_ids=["zero_shot", "few_shot", "structured_chain_of_thought"],
        strategy_ids=["single_pass", "self_reflection"],
        sampling_ids=["low_temperature_decoding", "balanced_decoding"],
    )
