"""Evaluation Dataset: Persistent storage for all code generation evaluation results.

This module provides a dataset-like storage system for code generation evaluations.
All evaluated (problem, config) combinations are saved to a central dataset file,
enabling reuse across experiments and future research (e.g., training predictive models).

Dataset Format:
- JSONL file (one JSON object per line)
- Each record represents one evaluation: (problem, config, model, n_samples) -> performance
- Queryable by any combination of problem_id, config_id, model_id, n_samples
"""

import json
import os
import csv
from dataclasses import dataclass, asdict
from typing import Optional, Dict, List, Tuple, Any
try:
    import fcntl  # Unix file lock for concurrent worker appends.
except ImportError:  # pragma: no cover
    fcntl = None

from src.config import PipelineConfig, MODEL_REGISTRY
from src.costing import estimate_cost_usd, model_price_info
from src.data import CodeProblem


@dataclass
class EvaluationRecord:
    """A single evaluation record in the dataset.
    
    Represents one evaluation: (problem, config, model, n_samples) -> performance metrics.
    """
    # Problem identifiers
    problem_id: str
    dataset: str
    split: str
    
    # Configuration identifiers
    config_id: str
    model_id: str
    template_id: str
    strategy_id: str
    sampling_id: str
    
    # Sampling hyperparameters (separate columns for analysis)
    temperature: float
    top_p: float
    frequency_penalty: float
    
    # Evaluation parameters
    n_samples: int
    
    # Performance metrics
    pass_at_1: float
    n_passed: int
    n_total: int
    per_sample_pass: List[bool]  # List of pass/fail for each sample
    
    # Resource usage
    tokens_in_total: int
    tokens_out_total: int
    tokens_total: int
    num_calls_total: int
    time_generation_s: float
    cost_usd: Optional[float] = None
    cost_source: Optional[str] = None
    input_price_per_1m: Optional[float] = None
    output_price_per_1m: Optional[float] = None
    price_missing: Optional[bool] = None
    
    # Additional metadata (with defaults - must come last)
    difficulty: Optional[str] = None
    compile_errors: int = 0
    experiment_name: Optional[str] = None  # e.g., "preliminary_transfer", "compas_offline"
    enable_thinking: Optional[bool] = None  # True = thinking chain active; False = no-think mode; None = unknown/legacy
    max_new_tokens: Optional[int] = None  # generation cap used; None stored as 2000 (historical default) in cache key
    energy_J_total: Optional[float] = None
    hardware_fingerprint: Optional[str] = None
    hardware_torch_version: Optional[str] = None
    hardware_cuda_version: Optional[str] = None
    hardware_gpu_count: Optional[int] = None
    hardware_gpu_name: Optional[str] = None
    hardware_gpu_memory_gb: Optional[float] = None
    hardware_gpu_compute_capability: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "EvaluationRecord":
        """Create from dictionary, ignoring unknown fields (e.g. extra analysis columns)."""
        import dataclasses
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


class EvaluationDataset:
    """Dataset storage for code generation evaluation results.
    
    Export to CSV: Use export_to_csv(dataset_path, csv_path) function.
    """
    
    def __init__(self, dataset_path: str = "results/evaluation_dataset.jsonl"):
        """Initialize the evaluation dataset.
        
        Args:
            dataset_path: Path to the JSONL dataset file
        """
        self.dataset_path = dataset_path
        self._ensure_directory()
        self._exact_index: Dict[
            Tuple[str, str, str, int, Optional[str], str, Optional[str]],
            EvaluationRecord,
        ] = {}
        self._file_offset: int = 0
        self._file_inode: Optional[int] = None
        self._loaded: bool = False  # True after initial load; skips os.stat on hot lookups
        self._cache_scope_by_hardware: bool = os.environ.get(
            "COMPAS_CACHE_SCOPE_BY_HARDWARE",
            "1",
        ).lower() not in {"0", "false", "no"}
        self._runtime_hardware_info: Optional[dict[str, Any]] = None
    
    def _ensure_directory(self):
        """Ensure the dataset directory exists."""
        dataset_dir = os.path.dirname(self.dataset_path)
        if dataset_dir:
            os.makedirs(dataset_dir, exist_ok=True)

    _DEFAULT_MAX_NEW_TOKENS = 2000  # historical default; used for backward-compat key normalisation

    def _exact_key(
        self,
        problem_id: str,
        config_id: str,
        model_id: str,
        n_samples: int,
        experiment_name: Optional[str],
        dataset: str,
        hardware_fingerprint: Optional[str],
        max_new_tokens: Optional[int],
    ) -> Tuple[str, str, str, int, Optional[str], str, Optional[str], int]:
        """Exact cache key for one evaluation record.

        max_new_tokens=None is treated as the historical default (2000) so that
        records written before this field existed are still reusable by runs with
        the same default budget.
        """
        return (
            problem_id,
            config_id,
            model_id,
            n_samples,
            experiment_name,
            dataset,
            hardware_fingerprint,
            max_new_tokens if max_new_tokens is not None else self._DEFAULT_MAX_NEW_TOKENS,
        )

    @staticmethod
    def _normalize_hardware_fingerprint(hardware_fingerprint: Optional[str]) -> Optional[str]:
        if hardware_fingerprint is None:
            return None
        hardware_fingerprint = str(hardware_fingerprint).strip()
        if not hardware_fingerprint:
            return None
        return hardware_fingerprint

    @staticmethod
    def _scope_to_gpu_type(
        hardware_fingerprint: Optional[str],
        hardware_gpu_name: Optional[str] = None,
    ) -> Optional[str]:
        """Normalise a hardware fingerprint to GPU-type scope only (strips CUDA version).

        This ensures cache entries are shared across nodes with the same GPU model
        even when CUDA driver versions differ between nodes.

        Examples:
            "gpu:NVIDIA A100-SXM4-40GB|cuda:12.1" + None → "gpu:NVIDIA A100-SXM4-40GB"
            None + "NVIDIA A100-SXM4-40GB"              → "gpu:NVIDIA A100-SXM4-40GB"
        """
        if hardware_gpu_name:
            return f"gpu:{hardware_gpu_name}"
        if hardware_fingerprint and hardware_fingerprint.startswith("gpu:"):
            # Strip "|cuda:..." suffix if present
            return hardware_fingerprint.split("|cuda:")[0]
        return hardware_fingerprint

    def _detect_runtime_hardware_info(self) -> dict[str, Any]:
        """Collect a lightweight runtime hardware fingerprint once per process."""
        info: dict[str, Any] = {
            "hardware_torch_version": None,
            "hardware_cuda_version": None,
            "hardware_gpu_count": 0,
            "hardware_gpu_name": None,
            "hardware_gpu_memory_gb": None,
            "hardware_gpu_compute_capability": None,
        }
        try:
            import torch  # Local import to avoid hard dependency at import time.

            info["hardware_torch_version"] = torch.__version__
            info["hardware_cuda_version"] = torch.version.cuda
            if torch.cuda.is_available():
                info["hardware_gpu_count"] = int(torch.cuda.device_count())
                info["hardware_gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["hardware_gpu_memory_gb"] = round(props.total_memory / 1e9, 1)
                info["hardware_gpu_compute_capability"] = f"{props.major}.{props.minor}"
        except Exception:
            # Keep hardware info best-effort; missing values should never block eval.
            pass

        fp_override = self._normalize_hardware_fingerprint(os.environ.get("COMPAS_HARDWARE_FINGERPRINT"))
        if fp_override is not None:
            info["hardware_fingerprint"] = fp_override
            return info

        gpu_name = self._normalize_hardware_fingerprint(info.get("hardware_gpu_name"))
        if gpu_name is not None:
            # Scope by GPU model only — CUDA version intentionally excluded so that
            # cache entries are reusable across nodes with matching GPU but different
            # CUDA versions can differ across machines with the same GPU model.
            info["hardware_fingerprint"] = f"gpu:{gpu_name}"
        else:
            info["hardware_fingerprint"] = "cpu_or_unknown"
        return info

    def _get_runtime_hardware_info(self) -> dict[str, Any]:
        if self._runtime_hardware_info is None:
            self._runtime_hardware_info = self._detect_runtime_hardware_info()
        return self._runtime_hardware_info

    def _resolve_hardware_scope(
        self,
        hardware_fingerprint: Optional[str] = None,
    ) -> Optional[str]:
        explicit = self._normalize_hardware_fingerprint(hardware_fingerprint)
        if explicit is not None:
            return explicit
        if not self._cache_scope_by_hardware:
            return None
        runtime_hw = self._get_runtime_hardware_info()
        return self._normalize_hardware_fingerprint(runtime_hw.get("hardware_fingerprint"))

    @staticmethod
    def _is_cache_usable(record: EvaluationRecord) -> bool:
        """Return True if a cached record represents a usable evaluation.

        We explicitly ignore transient generation-failure rows where no model call
        succeeded (tokens/calls both zero and all samples failed).
        """
        try:
            tokens_total = int(record.tokens_total or 0)
            num_calls_total = int(record.num_calls_total or 0)
            pass_at_1 = float(record.pass_at_1 or 0.0)
            compile_errors = int(record.compile_errors or 0)
            n_total = max(
                1,
                int(record.n_total or record.n_samples or 1),
            )
        except (TypeError, ValueError):
            return False

        if tokens_total < 0 or num_calls_total < 0:
            return False

        # Transient infra failure: no generated tokens/calls and all failed.
        if (
            tokens_total == 0
            and num_calls_total == 0
            and pass_at_1 <= 0.0
            and compile_errors >= n_total
        ):
            return False

        return True

    def _ingest_record_dict(self, record_dict: dict):
        """Parse one record dict and update in-memory caches."""
        if not isinstance(record_dict, dict):
            return
        try:
            record = EvaluationRecord.from_dict(record_dict)
        except TypeError:
            return

        # Normalise the stored fingerprint to GPU-type scope so that records written
        # by older code (which included "|cuda:X.Y" in the fingerprint) are found by
        # lookups using the new GPU-type-only fingerprint format.
        normalised_fp = self._scope_to_gpu_type(
            self._normalize_hardware_fingerprint(record.hardware_fingerprint),
            record.hardware_gpu_name,
        )
        self._exact_index[
            self._exact_key(
                record.problem_id,
                record.config_id,
                record.model_id,
                record.n_samples,
                record.experiment_name,
                record.dataset,
                normalised_fp,
                record.max_new_tokens,
            )
        ] = record

    def _load_lines_from_offset(self, start_offset: int):
        """Load and index JSONL lines from a given file offset."""
        if not os.path.exists(self.dataset_path):
            self._file_offset = 0
            self._file_inode = None
            return

        with open(self.dataset_path, "r") as f:
            f.seek(start_offset)
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record_dict = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                self._ingest_record_dict(record_dict)
            self._file_offset = f.tell()

        try:
            self._file_inode = os.stat(self.dataset_path).st_ino
        except OSError:
            self._file_inode = None

    def _refresh_index(self):
        """Refresh in-memory caches from the dataset file.

        After the initial load, skips os.stat entirely — same-process writes
        update _exact_index synchronously via save_record(), so no re-scan needed.
        """
        # Hot path: already loaded and no external writers expected
        if self._loaded:
            return

        if not os.path.exists(self.dataset_path):
            self._file_offset = 0
            self._file_inode = None
            self._loaded = True
            return

        self._load_lines_from_offset(0)
        self._loaded = True
    
    def save_record(self, record: EvaluationRecord):
        """Save an evaluation record to the dataset.
        
        Args:
            record: Evaluation record to save
        """
        # Append to JSONL file
        with open(self.dataset_path, "a") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(json.dumps(record.to_dict()) + "\n")
            f.flush()
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

        # Keep in-memory cache hot for same-process reuse.
        self._ingest_record_dict(record.to_dict())
        try:
            st = os.stat(self.dataset_path)
            self._file_offset = st.st_size
            self._file_inode = st.st_ino
        except OSError:
            pass
    
    def has_evaluation(
        self,
        problem_id: str,
        config_id: str,
        model_id: Optional[str] = None,
        n_samples: Optional[int] = None,
        experiment_name: Optional[str] = None,
        dataset: Optional[str] = None,
        hardware_fingerprint: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> bool:
        """Check if an evaluation already exists in the dataset.
        
        Args:
            problem_id: Problem identifier
            config_id: Configuration identifier
            model_id: Optional model ID (if None, checks for any model)
            n_samples: Optional n_samples (if None, checks for any n_samples)
            experiment_name: Optional experiment name (if None, matches any experiment)
            dataset: Optional dataset name (if None, matches any dataset)
        
        Returns:
            True if evaluation exists, False otherwise
        """
        self._refresh_index()
        expected_hardware_scope = self._resolve_hardware_scope(hardware_fingerprint)
        if model_id is not None and n_samples is not None and dataset is not None:
            key = self._exact_key(
                problem_id,
                config_id,
                model_id,
                n_samples,
                experiment_name,
                dataset,
                expected_hardware_scope,
                max_new_tokens,
            )
            record = self._exact_index.get(key)
            return bool(record is not None and self._is_cache_usable(record))

        for record in self.load_all_records():
            if record.problem_id != problem_id:
                continue
            if record.config_id != config_id:
                continue
            if model_id is not None and record.model_id != model_id:
                continue
            if n_samples is not None and record.n_samples != n_samples:
                continue
            if experiment_name is not None and record.experiment_name != experiment_name:
                continue
            if dataset is not None and record.dataset != dataset:
                continue
            if max_new_tokens is not None:
                rec_budget = record.max_new_tokens if record.max_new_tokens is not None else self._DEFAULT_MAX_NEW_TOKENS
                if rec_budget != (max_new_tokens if max_new_tokens is not None else self._DEFAULT_MAX_NEW_TOKENS):
                    continue
            if expected_hardware_scope is not None:
                record_scope = self._scope_to_gpu_type(
                    self._normalize_hardware_fingerprint(record.hardware_fingerprint),
                    record.hardware_gpu_name,
                )
                if record_scope != expected_hardware_scope:
                    continue
            if not self._is_cache_usable(record):
                continue
            return True
        return False
    
    def get_evaluation(
        self,
        problem_id: str,
        config_id: str,
        model_id: Optional[str] = None,
        n_samples: Optional[int] = None,
        experiment_name: Optional[str] = None,
        dataset: Optional[str] = None,
        hardware_fingerprint: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Optional[EvaluationRecord]:
        """Get an evaluation record from the dataset.
        
        Args:
            problem_id: Problem identifier
            config_id: Configuration identifier
            model_id: Optional model ID (if None, returns first match)
            n_samples: Optional n_samples (if None, returns first match)
            experiment_name: Optional experiment name (if None, matches any experiment)
            dataset: Optional dataset name (if None, matches any dataset)
        
        Returns:
            EvaluationRecord if found, None otherwise
        """
        self._refresh_index()
        expected_hardware_scope = self._resolve_hardware_scope(hardware_fingerprint)
        if model_id is not None and n_samples is not None and dataset is not None:
            key = self._exact_key(
                problem_id,
                config_id,
                model_id,
                n_samples,
                experiment_name,
                dataset,
                expected_hardware_scope,
                max_new_tokens,
            )
            record = self._exact_index.get(key)
            if record is None or not self._is_cache_usable(record):
                return None
            return record

        for record in self.load_all_records():
            if record.problem_id != problem_id:
                continue
            if record.config_id != config_id:
                continue
            if model_id is not None and record.model_id != model_id:
                continue
            if n_samples is not None and record.n_samples != n_samples:
                continue
            if experiment_name is not None and record.experiment_name != experiment_name:
                continue
            if dataset is not None and record.dataset != dataset:
                continue
            if max_new_tokens is not None:
                rec_budget = record.max_new_tokens if record.max_new_tokens is not None else self._DEFAULT_MAX_NEW_TOKENS
                if rec_budget != (max_new_tokens if max_new_tokens is not None else self._DEFAULT_MAX_NEW_TOKENS):
                    continue
            if expected_hardware_scope is not None:
                record_scope = self._scope_to_gpu_type(
                    self._normalize_hardware_fingerprint(record.hardware_fingerprint),
                    record.hardware_gpu_name,
                )
                if record_scope != expected_hardware_scope:
                    continue
            if not self._is_cache_usable(record):
                continue
            return record
        return None
    
    def load_all_records(self) -> List[EvaluationRecord]:
        """Load all records from the dataset by streaming the file.

        Does not hold all records in memory simultaneously — reads and returns
        a list by streaming the JSONL file from disk.
        """
        records: List[EvaluationRecord] = []
        if not os.path.exists(self.dataset_path):
            return records
        with open(self.dataset_path, "r") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record_dict = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record_dict, dict):
                    continue
                try:
                    records.append(EvaluationRecord.from_dict(record_dict))
                except TypeError:
                    continue
        return records
    
    def query(
        self,
        problem_id: Optional[str] = None,
        model_id: Optional[str] = None,
        template_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
        sampling_id: Optional[str] = None,
        n_samples: Optional[int] = None,
        dataset: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> List[EvaluationRecord]:
        """Query the dataset with filters.
        
        Args:
            problem_id: Filter by problem ID
            model_id: Filter by model ID
            template_id: Filter by template ID
            strategy_id: Filter by strategy ID
            sampling_id: Filter by sampling ID
            n_samples: Filter by number of samples
            dataset: Filter by dataset name
            difficulty: Filter by difficulty level
        
        Returns:
            List of matching evaluation records
        """
        records = []
        for record in self.load_all_records():
            # Apply filters
            if problem_id is not None and record.problem_id != problem_id:
                continue
            if model_id is not None and record.model_id != model_id:
                continue
            if template_id is not None and record.template_id != template_id:
                continue
            if strategy_id is not None and record.strategy_id != strategy_id:
                continue
            if sampling_id is not None and record.sampling_id != sampling_id:
                continue
            if n_samples is not None and record.n_samples != n_samples:
                continue
            if dataset is not None and record.dataset != dataset:
                continue
            if difficulty is not None and record.difficulty != difficulty:
                continue
            records.append(record)
        return records
    
    def save_from_evaluation(
        self,
        problem: CodeProblem,
        config: PipelineConfig,
        n_samples: int,
        eval_result: dict,
        tokens_in_total: int,
        tokens_out_total: int,
        num_calls_total: int,
        time_generation_s: float,
        compile_errors: int = 0,
        experiment_name: Optional[str] = None,
        energy_J_total: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ):
        """Save evaluation result to dataset (convenience method).
        
        Args:
            problem: Code problem
            config: Pipeline configuration
            n_samples: Number of samples generated
            eval_result: Evaluation result dict (from batch_evaluate_*)
            tokens_in_total: Total input tokens
            tokens_out_total: Total output tokens
            num_calls_total: Total LLM calls
            time_generation_s: Total generation time in seconds
            compile_errors: Number of compile errors
            experiment_name: Name of the experiment (optional)
        """
        # Do not persist transient full-failure rows with no model usage:
        # they pollute cache and can cause replay to keep failing without retry.
        tokens_total = int(tokens_in_total or 0) + int(tokens_out_total or 0)
        n_total = max(1, int(eval_result.get("n_total", n_samples) or n_samples or 1))
        if (
            tokens_total == 0
            and int(num_calls_total or 0) == 0
            and int(compile_errors or 0) >= n_total
        ):
            return

        # Extract sampling parameters
        sampling_params = config.sampling_params
        runtime_hw = self._get_runtime_hardware_info()
        model_info = MODEL_REGISTRY.get(config.model_id)
        thinking = model_info.enable_thinking if model_info is not None else None
        cost_usd = estimate_cost_usd(config.model_id, tokens_in_total, tokens_out_total)
        price_info = model_price_info(config.model_id)

        # Resolve actual generation cap: caller-supplied > env override > compiled default
        if max_new_tokens is None:
            env_val = os.environ.get("COMPAS_MAX_NEW_TOKENS", "").strip()
            if env_val:
                try:
                    parsed = int(env_val)
                    if parsed > 0:
                        max_new_tokens = parsed
                except ValueError:
                    pass

        record = EvaluationRecord(
            problem_id=problem.problem_id,
            dataset=problem.dataset,
            split=problem.split,
            difficulty=problem.difficulty,
            config_id=config.config_id,
            model_id=config.model_id,
            template_id=config.template_id,
            strategy_id=config.strategy_id,
            sampling_id=config.sampling_id,
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            frequency_penalty=sampling_params.frequency_penalty,
            n_samples=n_samples,
            pass_at_1=eval_result["pass@1"],
            n_passed=eval_result.get("n_passed", 0),
            n_total=eval_result.get("n_total", n_samples),
            per_sample_pass=eval_result.get("results", []),
            tokens_in_total=tokens_in_total,
            tokens_out_total=tokens_out_total,
            tokens_total=tokens_total,
            num_calls_total=num_calls_total,
            time_generation_s=time_generation_s,
            cost_usd=cost_usd,
            cost_source="usd" if cost_usd is not None else "tokens",
            input_price_per_1m=price_info["input_price_per_1m"],
            output_price_per_1m=price_info["output_price_per_1m"],
            price_missing=bool(price_info["price_missing"]),
            compile_errors=compile_errors,
            experiment_name=experiment_name,
            enable_thinking=thinking,
            max_new_tokens=max_new_tokens,
            energy_J_total=energy_J_total,
            hardware_fingerprint=self._normalize_hardware_fingerprint(runtime_hw.get("hardware_fingerprint")),
            hardware_torch_version=runtime_hw.get("hardware_torch_version"),
            hardware_cuda_version=runtime_hw.get("hardware_cuda_version"),
            hardware_gpu_count=runtime_hw.get("hardware_gpu_count"),
            hardware_gpu_name=runtime_hw.get("hardware_gpu_name"),
            hardware_gpu_memory_gb=runtime_hw.get("hardware_gpu_memory_gb"),
            hardware_gpu_compute_capability=runtime_hw.get("hardware_gpu_compute_capability"),
        )
        
        self.save_record(record)


# Global dataset instance (can be overridden)
_global_dataset: Optional[EvaluationDataset] = None


def get_dataset(dataset_path: str = "results/evaluation_dataset.jsonl") -> EvaluationDataset:
    """Get the global evaluation dataset instance.
    
    Args:
        dataset_path: Path to dataset file (used if creating new instance)
    
    Returns:
        Global EvaluationDataset instance
    """
    global _global_dataset
    if _global_dataset is None:
        _global_dataset = EvaluationDataset(dataset_path)
    return _global_dataset


def set_dataset(dataset: EvaluationDataset):
    """Set the global evaluation dataset instance.
    
    Args:
        dataset: EvaluationDataset instance to use globally
    """
    global _global_dataset
    _global_dataset = dataset


def export_to_csv(jsonl_path: str, csv_path: str):
    """Export JSONL dataset to CSV format for easier viewing/analysis.
    
    Removes redundant columns: dataset, split, config_id, sampling_id
    (these are redundant since we have separate hyperparameter columns).
    
    Args:
        jsonl_path: Path to JSONL dataset file
        csv_path: Path to output CSV file
    """
    dataset = EvaluationDataset(jsonl_path)
    records = dataset.load_all_records()
    
    if not records:
        return
    
    # Columns to exclude from CSV (redundant)
    exclude_cols = {"dataset", "split", "config_id", "sampling_id"}
    
    # Flatten nested fields for CSV
    csv_rows = []
    for record in records:
        row = record.to_dict()
        # Convert list to comma-separated string
        if isinstance(row.get("per_sample_pass"), list):
            row["per_sample_pass"] = ",".join(str(x) for x in row["per_sample_pass"])
        # Remove redundant columns
        for col in exclude_cols:
            row.pop(col, None)
        csv_rows.append(row)
    
    # Write CSV
    with open(csv_path, "w", newline="") as f:
        if csv_rows:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
