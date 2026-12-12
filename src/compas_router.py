"""COMPAS Framework Online Testing: difficulty routing and front selection."""

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_distances


@dataclass
class RoutingDecision:
    """Output of the COMPAS router."""
    selected_config_id: str
    selected_group_id: str
    confidence: float
    method: str  # "group_specific", "difficulty_fallback", or "global_fallback"
    neighbor_groups: list[tuple[str, float]]  # (group_id, weight) pairs
    routing_time_s: float  # Time taken for routing (excluding code generation)


class COMPASRouter:
    """Online Testing: predict difficulty, select its front, then select a configuration."""
    
    def __init__(
        self,
        k: int = 5,
        tau: float = 0.3,
        # The paper's difficulty-specific policy gives Easy groups more
        # weight to cost and Hard groups more weight to quality.
        alpha_easy: float = 0.2,
        alpha_medium: float = 0.5,
        alpha_hard: float = 0.8,
        preferred_fallback_model_id: Optional[str] = None,
        default_fallback_model_id: Optional[str] = None,
        default_fallback_sampling_id: str = "t0.0_p0.55_f0.0",
    ):
        """Initialize COMPAS router.

        Args:
            k: Number of nearest neighbors
            tau: Confidence threshold for group-specific vs difficulty fallback
            alpha_easy: Alpha for Easy problems — low value favours cost (Easy
                problems are solvable with cheap configs; save tokens).
            alpha_medium: Alpha for Medium problems — balanced quality/cost.
            alpha_hard: Alpha for Hard problems — high value favours pass@1
                (Hard problems rarely solved; invest tokens in best config).
        """
        self.k = k
        self.tau = tau
        self.alpha_easy = alpha_easy
        self.alpha_medium = alpha_medium
        self.alpha_hard = alpha_hard
        self.preferred_fallback_model_id = preferred_fallback_model_id
        self.default_fallback_model_id = (
            default_fallback_model_id or preferred_fallback_model_id
        )
        self.default_fallback_sampling_id = default_fallback_sampling_id
        # When a routed group produced no candidate of its own, deploy the
        # DEFAULT config for it (the "reuse default when search found nothing
        # better" rule) instead of borrowing another group's candidate via the
        # global cross-group Pareto front. Borrowing cross-group regresses
        # badly (e.g. an Easy-tuned prompt applied to Hard/stdin problems), and
        # it silently makes COMPAS lose to default. Set True to restore the old
        # global-fallback behavior.
        self.allow_global_cross_group_fallback = False
        self.version = "v2"
        
        # Fitted data
        self._train_embeddings = None  # (n_train, d) array
        self._train_groups = None  # list of group_id strings
        self._train_difficulties = None  # list of difficulty strings
        self._train_test_types = None  # list of test_type strings
        self._pareto_fronts = None  # dict: group_id -> list of {config_id, pass_at_1, cost}
        self._difficulty_pareto_fronts = None  # dict: difficulty -> list of {config_id, pass_at_1, cost}
        self._difficulty_type_pareto_fronts = None  # dict: (difficulty, test_type) -> list of {config_id, pass_at_1, cost}
        self._global_pareto_front = None  # list of {config_id, pass_at_1, cost}
    
    @staticmethod
    # Sensitivity Analysis. Extract features available before generation for difficulty prediction.
    def _extract_difficulty_scalar_features(prompt: str, signature: str) -> np.ndarray:
        """Extract scalar difficulty signals from raw problem text.

        Features (all float32):
          Structural: prompt_chars, prompt_lines, prompt_words, num_params, is_stdin
          Constraint magnitude: log10(max_n+1) where max_n is the largest integer
            in the constraints section (proxy for input size → algorithmic complexity)
          Complexity hints: has_dp, has_graph, has_tree, has_bitmask, has_geometry,
            has_two_pointer, has_binary_search, has_sort, has_string, has_math
          Output complexity: has_matrix_output, has_multiple_outputs
        """
        import re as _re

        p = prompt.lower()
        sig = (signature or "").lower()

        # Structural
        prompt_chars = float(len(prompt))
        prompt_lines = float(prompt.count("\n") + 1)
        prompt_words = float(len(prompt.split()))
        num_params = float(sig.count(",") + 1) if "(" in sig else 0.0
        is_stdin = 1.0 if not signature else 0.0

        # Largest integer in constraints block (e.g. "1 <= n <= 10^5")
        constraints_block = ""
        m = _re.search(r"constraints?[:\s]*(.*?)(?:\n\n|\Z)", prompt, _re.IGNORECASE | _re.DOTALL)
        if m:
            constraints_block = m.group(1)
        # Find all integers and powers of 10 in constraints
        nums: list[float] = []
        for tok in _re.findall(r"10\s*\^\s*(\d+)", constraints_block or p):
            nums.append(10 ** int(tok))
        for tok in _re.findall(r"\b(\d{3,})\b", constraints_block or p):
            nums.append(float(tok))
        max_n = max(nums) if nums else 100.0
        log_max_n = float(np.log10(max_n + 1.0))

        # Algorithmic complexity keywords
        has_dp        = 1.0 if _re.search(r"\b(dp|dynamic.program|memo|subproblem|optimal sub)\b", p) else 0.0
        has_graph     = 1.0 if _re.search(r"\b(graph|node|edge|path|cycle|connect|component|visit)\b", p) else 0.0
        has_tree      = 1.0 if _re.search(r"\b(tree|root|leaf|child|parent|ancestor|bst|trie)\b", p) else 0.0
        has_bitmask   = 1.0 if _re.search(r"\b(bitmask|bitwise|xor|and|or|bit.manipul|subset)\b", p) else 0.0
        has_geometry  = 1.0 if _re.search(r"\b(point|line|circle|polygon|area|distance|angle|intersect)\b", p) else 0.0
        has_two_ptr   = 1.0 if _re.search(r"\b(two.pointer|sliding.window|subarr|contiguous)\b", p) else 0.0
        has_bin_search= 1.0 if _re.search(r"\b(binary.search|bisect|monoton|lower.bound|upper.bound)\b", p) else 0.0
        has_sort      = 1.0 if _re.search(r"\b(sort|order|rank|arrang|permut)\b", p) else 0.0
        has_string    = 1.0 if _re.search(r"\b(string|substr|palindrom|anagram|pattern|regex|char)\b", p) else 0.0
        has_math      = 1.0 if _re.search(r"\b(prime|factorial|fibonacci|gcd|lcm|modulo|combinat|binomial)\b", p) else 0.0
        has_matrix    = 1.0 if _re.search(r"\b(matrix|grid|2d|row|col|cell)\b", p) else 0.0
        has_multi_out = 1.0 if _re.search(r"\b(return.*(list|array|tuple|pair|multiple)|output.*\d+.*(number|value))\b", p) else 0.0

        return np.array([
            prompt_chars, prompt_lines, prompt_words, num_params, is_stdin,
            log_max_n,
            has_dp, has_graph, has_tree, has_bitmask, has_geometry,
            has_two_ptr, has_bin_search, has_sort, has_string, has_math,
            has_matrix, has_multi_out,
        ], dtype=np.float32)

    def _build_feature_matrix(
        self,
        embeddings: np.ndarray,
        prompts: Optional[list[str]] = None,
        signatures: Optional[list[str]] = None,
    ) -> np.ndarray:
        """Concatenate embeddings with scalar difficulty features."""
        if prompts is None:
            return embeddings
        scalars = np.stack([
            self._extract_difficulty_scalar_features(p, s)
            for p, s in zip(prompts, signatures or [""] * len(prompts))
        ])
        return np.concatenate([embeddings, scalars], axis=1)

    # Sensitivity Analysis. Fit a difficulty classifier per task type using training labels.
    def fit_classifier(
        self,
        train_embeddings: np.ndarray,
        train_difficulties: list[str],
        train_test_types: Optional[list[str]] = None,
        train_prompts: Optional[list[str]] = None,
        train_signatures: Optional[list[str]] = None,
    ) -> None:
        """Train per-type XGBoost difficulty classifiers (Easy/Medium/Hard).

        Features: Qwen3-Embedding-0.6B vector concatenated with 18 scalar
        difficulty signals (constraint magnitude, algorithmic keyword flags,
        structural stats). Trains one classifier per problem type.
        """
        from sklearn.preprocessing import LabelEncoder

        try:
            from xgboost import XGBClassifier as _Clf
            _clf_kwargs: dict = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
                                     use_label_encoder=False, eval_metric="mlogloss",
                                     subsample=0.8, colsample_bytree=0.8,
                                     random_state=42, verbosity=0)
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier as _Clf  # type: ignore
            _clf_kwargs = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
                               subsample=0.8, random_state=42)

        types = list(train_test_types) if train_test_types else ["functional"] * len(train_difficulties)
        self._classifiers: dict = {}
        self._clf_uses_scalars: bool = train_prompts is not None

        for ttype in ("functional", "stdin"):
            indices = [i for i, t in enumerate(types) if self._normalize_test_type(t) == ttype]
            if len(indices) < 3:
                continue
            embs = np.array([train_embeddings[i] for i in indices])
            prompts_i = [train_prompts[i] for i in indices] if train_prompts else None
            sigs_i = [train_signatures[i] for i in indices] if train_signatures else None
            X = self._build_feature_matrix(embs, prompts_i, sigs_i)
            y_raw = [train_difficulties[i] for i in indices]
            le = LabelEncoder()
            y = le.fit_transform(y_raw)
            clf = _Clf(**_clf_kwargs)
            clf.fit(X, y)
            acc = clf.score(X, y)
            self._classifiers[ttype] = (clf, le)
            print(
                f"[XGBoostRouter] type={ttype} n={len(indices)} features={X.shape[1]} "
                f"train_acc={acc:.3f} classes={list(le.classes_)}",
                flush=True,
            )

    def _predict_difficulty_classifier(
        self, query_embedding: np.ndarray, test_type: Optional[str],
        prompt: Optional[str] = None, signature: Optional[str] = None,
    ) -> str:
        """Use trained classifier to predict difficulty."""
        ttype = test_type or "functional"
        entry = getattr(self, "_classifiers", {}).get(ttype)
        if entry is None:
            entry = getattr(self, "_classifiers", {}).get(
                "functional" if ttype == "stdin" else "stdin"
            )
        if entry is None:
            return "Medium"
        clf, le = entry
        uses_scalars = getattr(self, "_clf_uses_scalars", False)
        if uses_scalars and prompt is not None:
            x = self._build_feature_matrix(
                query_embedding.reshape(1, -1),
                [prompt], [signature or ""]
            )
        else:
            x = query_embedding.reshape(1, -1)
        pred = clf.predict(x)[0]
        return str(le.inverse_transform([pred])[0])

    def fit(
        self,
        train_embeddings: np.ndarray,
        train_groups: list[str],
        train_difficulties: list[str],
        pareto_fronts: dict,
        train_test_types: Optional[list[str]] = None,
    ):
        """Fit the router with training data.
        
        Args:
            train_embeddings: (n_train, d) array of problem embeddings
            train_groups: List of group_id for each training problem
            train_difficulties: List of difficulty for each training problem
            train_test_types: List of test types for each training problem
            pareto_fronts: Dict mapping group_id -> list of {config_id, pass_at_1, cost}
        """
        self._train_embeddings = train_embeddings
        self._train_groups = train_groups
        self._train_difficulties = train_difficulties
        self._train_test_types = list(train_test_types) if train_test_types is not None else None
        # Prefer configs that solved at least one training problem. If a group
        # has no positive configs, keep its raw front so routing can still
        # complete and report the weak result instead of crashing.
        self._pareto_fronts = {
            gid: [c for c in front if c["pass_at_1"] > 0] or list(front)
            for gid, front in pareto_fronts.items()
        }

        self._difficulty_type_pareto_fronts = {}
        for difficulty in ["Easy", "Medium", "Hard"]:
            for test_type in ["functional", "stdin"]:
                all_configs = []
                for group_id, front in pareto_fronts.items():
                    gdiff = self._extract_difficulty_from_group(group_id)
                    gtype = self._extract_test_type_from_group(group_id)
                    if gdiff == difficulty and gtype == test_type:
                        all_configs.extend(front)
                if all_configs:
                    config_dict = {}
                    for c in all_configs:
                        cid = c["config_id"]
                        if cid not in config_dict or c["pass_at_1"] > config_dict[cid]["pass_at_1"]:
                            config_dict[cid] = c
                    self._difficulty_type_pareto_fronts[(difficulty, test_type)] = self._compute_pareto_front(
                        list(config_dict.values())
                    )
                else:
                    self._difficulty_type_pareto_fronts[(difficulty, test_type)] = []
        
        # Build difficulty-level Pareto fronts (fallback)
        self._difficulty_pareto_fronts = {}
        for difficulty in ["Easy", "Medium", "Hard"]:
            # Aggregate all configs from groups with this difficulty
            all_configs = []
            for group_id, front in pareto_fronts.items():
                if difficulty in group_id:
                    all_configs.extend(front)
            
            # Compute Pareto front across all groups at this difficulty
            if all_configs:
                # Remove duplicates by config_id, keep best
                config_dict = {}
                for c in all_configs:
                    cid = c["config_id"]
                    if cid not in config_dict or c["pass_at_1"] > config_dict[cid]["pass_at_1"]:
                        config_dict[cid] = c
                
                # Compute Pareto front
                self._difficulty_pareto_fronts[difficulty] = self._compute_pareto_front(
                    list(config_dict.values())
                )
            else:
                self._difficulty_pareto_fronts[difficulty] = []

        # Global Pareto front fallback (across all groups)
        all_configs = []
        for front in pareto_fronts.values():
            all_configs.extend(front)
        if all_configs:
            config_dict = {}
            for c in all_configs:
                cid = c["config_id"]
                if cid not in config_dict or c["pass_at_1"] > config_dict[cid]["pass_at_1"]:
                    config_dict[cid] = c
            self._global_pareto_front = self._compute_pareto_front(list(config_dict.values()))
        else:
            self._global_pareto_front = []
    
    def route(self, query_embedding: np.ndarray) -> RoutingDecision:
        """Route a test problem to select a config (default alpha utility)."""
        return self.route_with_selection(query_embedding, selection="alpha")

    # Online Testing Phase. Resolve the task group before choosing a configuration on its front.
    def route_with_selection(
        self,
        query_embedding: np.ndarray,
        selection: str = "alpha",
        known_difficulty: Optional[str] = None,
        known_test_type: Optional[str] = None,
        prompt: Optional[str] = None,
        signature: Optional[str] = None,
    ) -> RoutingDecision:
        """Run the COMPAS Online Testing routing policy.

        Args:
            query_embedding: (d,) array of problem embedding
            selection: Selection rule on the chosen Pareto front:
                - "alpha": difficulty-aware alpha utility (default)
                - "pass": highest pass@1 (ties -> lower cost)
                - "cost": lowest cost (ties -> higher pass@1)
            known_difficulty: If provided, skip k-NN difficulty prediction and
                use this label directly (oracle routing). Useful as an ablation
                to isolate routing error from config quality.
            known_test_type: If provided, restrict routing to this test type.

        Returns:
            RoutingDecision with selected config and metadata
        """
        import time
        routing_start = time.time()

        query_emb = query_embedding.reshape(1, -1)
        distances = cosine_distances(query_emb, self._train_embeddings).flatten()
        top_k_indices = np.argsort(distances)[:self.k]

        selected_test_type = self._normalize_test_type(known_test_type)

        # Stage 1: Predict difficulty via classifier (if fitted) or k-NN majority vote,
        # or use oracle label if provided.
        if known_difficulty is not None:
            predicted_difficulty = known_difficulty
        elif getattr(self, "_classifiers", None):
            predicted_difficulty = self._predict_difficulty_classifier(
                query_embedding, selected_test_type, prompt=prompt, signature=signature
            )
        else:
            difficulty_votes: dict[str, int] = {}
            for idx in top_k_indices:
                d = self._train_difficulties[idx]
                difficulty_votes[d] = difficulty_votes.get(d, 0) + 1
            predicted_difficulty = max(difficulty_votes, key=difficulty_votes.get)

        # Stage 2: k-NN restricted to the predicted difficulty.
        # Cluster selection is now within-difficulty, so an Easy test problem
        # can never be routed to a Hard cluster.
        diff_indices_list = [
            i for i, d in enumerate(self._train_difficulties) if d == predicted_difficulty
        ]
        if selected_test_type is not None and self._train_test_types is not None:
            typed_indices = [
                i for i in diff_indices_list
                if self._normalize_test_type(self._train_test_types[i]) == selected_test_type
            ]
            if typed_indices:
                diff_indices_list = typed_indices
        diff_indices = np.array(diff_indices_list)
        if len(diff_indices) == 0:
            # Degenerate: no training problems for this difficulty (shouldn't happen)
            diff_indices = np.arange(len(self._train_difficulties))

        diff_distances = distances[diff_indices]
        k_eff = min(self.k, len(diff_indices))
        top_k_diff = diff_indices[np.argsort(diff_distances)[:k_eff]]

        # Distance-weighted group voting within predicted difficulty
        neighbor_groups = []
        group_weights: dict[str, float] = {}
        for idx in top_k_diff:
            group_id = self._train_groups[idx]
            weight = 1.0 / (distances[idx] + 1e-6)
            neighbor_groups.append((group_id, weight))
            group_weights[group_id] = group_weights.get(group_id, 0.0) + weight

        if not group_weights:
            raise ValueError("No neighbors found")

        sorted_groups = sorted(group_weights.items(), key=lambda x: -x[1])
        selected_group_id = sorted_groups[0][0]
        top_weight = sorted_groups[0][1]
        second_weight = sorted_groups[1][1] if len(sorted_groups) > 1 else 0.0

        confidence = (top_weight - second_weight) / top_weight if top_weight > 0 else 0.0
        selected_difficulty = predicted_difficulty

        # Step 3: Select Pareto front
        if confidence >= self.tau:
            # Use group-specific Pareto front
            pareto_front = self._pareto_fronts.get(selected_group_id, [])
            method = "group_specific"
        else:
            pareto_front, selected_group_id, method = self._fallback_front(
                selected_difficulty,
                selected_test_type,
            )
            # Low-confidence routing: prefer stronger/larger model if available.
            if self.preferred_fallback_model_id:
                preferred_front = self._filter_front_by_model(
                    pareto_front, self.preferred_fallback_model_id
                )
                if preferred_front:
                    pareto_front = preferred_front
                    method = f"{method}_preferred_model"
        
        # Recovery fallback chain: group -> difficulty -> global
        if not pareto_front and method == "group_specific":
            pareto_front, selected_group_id, method = self._fallback_front(
                selected_difficulty,
                selected_test_type,
            )
        
        if (
            not pareto_front
            and self.allow_global_cross_group_fallback
            and self._global_pareto_front
        ):
            pareto_front = self._global_pareto_front
            method = "global_fallback"
            selected_group_id = "global_fallback"
        
        # Step 6: α-selection from Pareto front
        if not pareto_front:
            fallback_config = self._default_fallback_config()
            if fallback_config is None:
                raise ValueError(f"No Pareto front available for {selected_group_id}")
            pareto_front = [fallback_config]
            method = "default_config_fallback"
            selected_group_id = f"{selected_group_id}__default_fallback"
        
        selected_config = self._select_from_front(
            pareto_front=pareto_front,
            difficulty=selected_difficulty,
            selection=selection,
        )
        
        routing_time = time.time() - routing_start
        
        return RoutingDecision(
            selected_config_id=selected_config["config_id"],
            selected_group_id=selected_group_id,
            confidence=confidence,
            method=method,
            neighbor_groups=neighbor_groups,
            routing_time_s=routing_time,
        )
    
    def _extract_difficulty_from_group(self, group_id: str) -> str:
        """Extract difficulty from group_id."""
        if "difficulty_" in group_id:
            parts = group_id.split("difficulty_")
            if len(parts) > 1:
                tail = parts[-1]
                return tail.split("__type_")[0]
        # Try to find difficulty in group_id
        for d in ["Easy", "Medium", "Hard"]:
            if d in group_id:
                return d
        return "Medium"  # Default

    def _extract_test_type_from_group(self, group_id: str) -> Optional[str]:
        if "__type_" in group_id:
            return self._normalize_test_type(group_id.split("__type_")[-1])
        return None

    def _normalize_test_type(self, test_type: Optional[str]) -> Optional[str]:
        if not test_type:
            return None
        tt = str(test_type).strip().lower()
        if tt in {"functional", "stdin"}:
            return tt
        return None

    # Online Testing Phase. If the fine-grained front is empty, try the coarser group.
    def _fallback_front(
        self,
        difficulty: str,
        test_type: Optional[str],
    ) -> tuple[list[dict], str, str]:
        if test_type is not None:
            typed_group_id = f"difficulty_{difficulty}__type_{test_type}"
            typed_front = self._difficulty_type_pareto_fronts.get((difficulty, test_type), [])
            if typed_front:
                return typed_front, typed_group_id, "difficulty_fallback"
        difficulty_front = self._difficulty_pareto_fronts.get(difficulty, [])
        return difficulty_front, f"difficulty_{difficulty}", "difficulty_fallback"

    def _filter_front_by_model(self, pareto_front: list[dict], model_id: str) -> list[dict]:
        if not pareto_front:
            return []
        filtered = []
        for cfg in pareto_front:
            cfg_id = str(cfg.get("config_id", ""))
            cfg_model = cfg_id.split("__", 1)[0] if "__" in cfg_id else cfg_id
            if cfg_model == model_id:
                filtered.append(cfg)
        return filtered

    def _default_fallback_config(self) -> Optional[dict]:
        """Return a conservative config when offline search produced no front.

        This is a last-resort guard for sparse/failed offline searches. It keeps
        online evaluation alive and records the fallback through routing metadata
        instead of crashing before any test result is produced.
        """
        if not self.default_fallback_model_id:
            return None
        return {
            "config_id": (
                f"{self.default_fallback_model_id}__zero_shot__single_pass__"
                f"{self.default_fallback_sampling_id}"
            ),
            "pass_at_1": 0.0,
            "cost": float("inf"),
        }
    
    def _get_alpha(self, difficulty: str) -> float:
        """Get α value for difficulty level."""
        if difficulty == "Easy":
            return self.alpha_easy
        elif difficulty == "Hard":
            return self.alpha_hard
        else:
            return self.alpha_medium

    def _select_from_front(
        self,
        pareto_front: list[dict],
        difficulty: str,
        selection: str,
    ) -> dict:
        """Select one config from a Pareto front using the requested rule."""
        if not pareto_front:
            raise ValueError("Empty Pareto front")

        if selection == "alpha":
            alpha = self._get_alpha(difficulty)
            return self._alpha_select(pareto_front, alpha)

        if selection == "pass":
            # Max pass@1, then min cost.
            return max(pareto_front, key=lambda c: (c["pass_at_1"], -c["cost"]))

        if selection == "cost":
            # Min cost, then max pass@1.
            return min(pareto_front, key=lambda c: (c["cost"], -c["pass_at_1"]))

        raise ValueError(f"Unknown selection strategy: {selection}")
    
    # Equation (3). Reuse the difficulty weight to rank configurations within this front.
    def _alpha_select(self, pareto_front: list[dict], alpha: float) -> dict:
        """Select config from Pareto front using α-utility.
        
        utility = α × normalize(pass@1) + (1-α) × normalize(1/cost)
        """
        if not pareto_front:
            raise ValueError("Empty Pareto front")
        
        # Normalize pass@1 and 1/cost
        pass_rates = [c["pass_at_1"] for c in pareto_front]
        costs = [c["cost"] for c in pareto_front]
        
        max_pass = max(pass_rates) if pass_rates else 1.0
        min_pass = min(pass_rates) if pass_rates else 0.0
        max_cost = max(costs) if costs else 1.0
        min_cost = min(costs) if costs else 1.0
        
        # Normalize
        normalized_pass = [
            (p - min_pass) / (max_pass - min_pass + 1e-6) 
            for p in pass_rates
        ]
        normalized_inv_cost = [
            (1.0 / (c + 1e-6) - 1.0 / (max_cost + 1e-6)) / 
            (1.0 / (min_cost + 1e-6) - 1.0 / (max_cost + 1e-6) + 1e-6)
            for c in costs
        ]
        
        # Compute utility
        utilities = [
            alpha * npass + (1 - alpha) * nic
            for npass, nic in zip(normalized_pass, normalized_inv_cost)
        ]
        
        # Select best
        best_idx = np.argmax(utilities)
        return pareto_front[best_idx]
    
    # Stage 2. Discard candidates dominated in quality and cost before applying the routing rule.
    def _compute_pareto_front(self, configs: list[dict]) -> list[dict]:
        """Compute Pareto front from configs (maximize pass@1, minimize cost).

        Configs with pass@1=0.0 are excluded before computing the front when at
        least one positive config exists. If every config has zero pass@1, keep
        the raw configs so online routing can still finish and expose that result.
        """
        if not configs:
            return []

        positive_configs = [c for c in configs if c["pass_at_1"] > 0]
        if positive_configs:
            configs = positive_configs

        sorted_configs = sorted(
            configs,
            key=lambda x: (-x["pass_at_1"], x["cost"])
        )
        
        pareto = []
        for config in sorted_configs:
            is_dominated = False
            for p in pareto:
                if (p["pass_at_1"] > config["pass_at_1"] and 
                    p["cost"] <= config["cost"]):
                    is_dominated = True
                    break
                if (p["pass_at_1"] >= config["pass_at_1"] and 
                    p["cost"] < config["cost"]):
                    is_dominated = True
                    break
            
            if not is_dominated:
                pareto = [p for p in pareto if not (
                    config["pass_at_1"] > p["pass_at_1"] and 
                    config["cost"] <= p["cost"]
                )]
                pareto.append(config)
        
        return pareto


def load_compas_router(
    offline_dir: str,
    train_embeddings: np.ndarray,
    train_groups: list[str],
    train_difficulties: list[str],
    train_test_types: Optional[list[str]] = None,
    use_classifier: bool = False,
    train_prompts: Optional[list[str]] = None,
    train_signatures: Optional[list[str]] = None,
    preferred_fallback_model_id: Optional[str] = None,
    default_fallback_model_id: Optional[str] = None,
) -> COMPASRouter:
    """Load COMPAS router from offline search results.

    Args:
        offline_dir: Directory containing pareto_fronts.json and metadata.json
        train_embeddings: Training problem embeddings
        train_groups: Training problem group IDs
        train_difficulties: Training problem difficulties
        train_test_types: Training problem test types
        use_classifier: If True, train per-type XGBoost difficulty classifiers
            instead of k-NN for difficulty prediction.

    Returns:
        Fitted COMPASRouter
    """
    pareto_file = os.path.join(offline_dir, "pareto_fronts.json")
    with open(pareto_file) as f:
        pareto_fronts = json.load(f)

    router = COMPASRouter(
        preferred_fallback_model_id=preferred_fallback_model_id,
        default_fallback_model_id=default_fallback_model_id,
    )
    router.fit(
        train_embeddings=train_embeddings,
        train_groups=train_groups,
        train_difficulties=train_difficulties,
        train_test_types=train_test_types,
        pareto_fronts=pareto_fronts,
    )
    if use_classifier:
        router.fit_classifier(
            train_embeddings=train_embeddings,
            train_difficulties=train_difficulties,
            train_test_types=train_test_types,
            train_prompts=train_prompts,
            train_signatures=train_signatures,
        )

    return router
