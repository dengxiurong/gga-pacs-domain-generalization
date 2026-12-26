"""Historical Completion and V4 GGA search variants.

The legacy ERM_GGA class remains unchanged.
"""

import itertools
from typing import Any

import torch
import torch.nn.functional as F
from torch import autograd

from .algorithms import ERM_GGA


class ERM_GGA_Extended(ERM_GGA):
    """GGA with historical fixed-budget and adaptive-budget variants."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        num_classes: int,
        num_domains: int,
        hparams: Any,
    ) -> None:
        """Initialize a ResNet variant from the existing DomainBed configuration."""
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.gga_variant = hparams.get("gga_variant", "completion")
        if self.gga_variant not in {"completion", "v4"}:
            raise ValueError("Expected completion or v4")

        self.gga_similarity_target = hparams.get("gga_similarity_target", "min")
        self.gga_perturbation_mode = hparams.get("gga_perturbation_mode", "global")
        self.gga_layer_scale_policy = hparams.get(
            "gga_layer_scale_policy", "historical"
        )
        if self.gga_layer_scale_policy not in {"historical", "bounded"}:
            raise ValueError("Invalid layer scale policy")
        self.gga_layer_scale_min = float(hparams.get("gga_layer_scale_min", 0.5))
        self.gga_layer_scale_max = float(hparams.get("gga_layer_scale_max", 2.0))

        # V4: EMA-guided adaptive search budget
        self.gga_ema_beta = float(hparams.get("gga_ema_beta", 0.9))
        self.gga_budget_min = int(hparams.get("gga_budget_min", min(128, self.na)))
        self.gga_budget_max = int(hparams.get("gga_budget_max", self.na))
        self.gga_budget_gain_target = float(hparams.get("gga_budget_gain_target", 0.15))
        self.gga_budget_accept_target = float(
            hparams.get("gga_budget_accept_target", 0.05)
        )

        if self.gga_variant == "completion":
            self.gga_budget_min = self.na
            self.gga_budget_max = self.na

        if not (0.0 <= self.gga_ema_beta < 1.0):
            raise ValueError("Invalid EMA beta")
        if not (0 < self.gga_budget_min <= self.gga_budget_max <= self.na):
            raise ValueError("Invalid adaptive budget range")
        if self.gga_budget_gain_target <= 0 or self.gga_budget_accept_target <= 0:
            raise ValueError("Budget targets must be positive")

        self.gga_ema_gain = None
        self.gga_ema_accept = None
        self.gga_budget_current = self.gga_budget_max

        if self.gga_similarity_target not in {"min", "mean"}:
            raise ValueError("gga_similarity_target must be 'min' or 'mean'")
        if self.gga_perturbation_mode not in {"global", "layerwise"}:
            raise ValueError("gga_perturbation_mode must be 'global' or 'layerwise'")
        if not (0 < self.gga_layer_scale_min <= 1.0 <= self.gga_layer_scale_max):
            raise ValueError("layer scales must bracket 1.0")

        # ResNet stages used by the PACS ResNet-18 experiments. The classifier
        # participates in the gradient objective, while perturbations are
        # applied to the feature extractor, matching the reference code.
        self._network_named_params = list(self.network.named_parameters())
        layer_prefixes = {
            "stem": ("0.network.conv1.", "0.network.bn1."),
            "layer1": ("0.network.layer1.",),
            "layer2": ("0.network.layer2.",),
            "layer3": ("0.network.layer3.",),
            "layer4": ("0.network.layer4.",),
        }
        self._layer_param_groups = {
            layer: [
                i
                for i, (name, _) in enumerate(self._network_named_params)
                if name.startswith(prefixes)
            ]
            for layer, prefixes in layer_prefixes.items()
        }
        if any(not indices for indices in self._layer_param_groups.values()):
            raise RuntimeError(
                "Extended GGA requires a ResNet backbone with stem/layer1-layer4."
            )

    def _layer_name_from_featurizer_param(self, name: str) -> str | None:
        if name.startswith("network.conv1.") or name.startswith("network.bn1."):
            return "stem"
        for layer in ("layer1", "layer2", "layer3", "layer4"):
            if name.startswith(f"network.{layer}."):
                return layer
        return None

    def perturb_weights(self, layer_scales: dict[str, float] | None = None) -> None:
        """Perturb the feature extractor; optionally use conflict-aware layer scales."""
        with torch.no_grad():
            for name, param in self.featurizer.named_parameters():
                if not param.requires_grad:
                    continue
                layer = self._layer_name_from_featurizer_param(name)
                scale = 1.0
                if layer_scales is not None and layer in layer_scales:
                    scale = float(layer_scales[layer])
                noise = (torch.rand_like(param) * 2.0 - 1.0) * (
                    self.neighborhoodSize * self.P_T * scale
                )
                param.add_(noise)

    def save_best_weights(self) -> None:
        """Save a detached snapshot of all network parameters."""
        self.best_params = [
            param.detach().clone() for param in self.network.parameters()
        ]

    def restore_best_weights(self) -> None:
        """Restore the saved network parameters before optimization."""
        with torch.no_grad():
            for param, best_param in zip(
                self.network.parameters(), self.best_params, strict=False
            ):
                param.copy_(best_param)

    def calculate_domain_gradients(
        self,
        x: list[torch.Tensor] | tuple[torch.Tensor, ...],
        y: list[torch.Tensor] | tuple[torch.Tensor, ...],
        include_layers: bool = True,
    ) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
        """Return flattened floating-point gradients for each source domain.

        Args:
            x: Source batches of shape (N, C, H, W).
            y: Corresponding class indices of shape (N,), dtype long.
            include_layers: Also compute flattened ResNet stage gradients.

        Returns:
            Lists of full vectors and per-stage vector dictionaries.

        Raises:
            ValueError: Fewer than two aligned domains or empty trainable stage.
        """
        if len(x) != len(y) or len(x) < 2:
            raise ValueError("Expected at least two aligned source-domain batches")
        params = [p for _, p in self._network_named_params if p.requires_grad]
        # The PACS ResNet-18 model has all listed parameters trainable. Keep an
        # explicit map in case a future config freezes a parameter.
        param_to_full_index = {id(p): i for i, p in enumerate(params)}
        layer_indices = {}
        if include_layers:
            for layer, indices in self._layer_param_groups.items():
                selected = []
                for full_index in indices:
                    p = self._network_named_params[full_index][1]
                    if p.requires_grad:
                        selected.append(param_to_full_index[id(p)])
                if not selected:
                    raise ValueError(f"No trainable parameters in {layer}")
                layer_indices[layer] = selected

        full_grads = []
        layer_grads = []
        for x_i, y_i in zip(x, y, strict=False):
            loss_i = F.cross_entropy(self.predict(x_i), y_i)
            grad_i = autograd.grad(
                loss_i,
                params,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )
            safe_grads = [
                torch.zeros_like(p) if g is None else g.detach()
                for p, g in zip(params, grad_i, strict=False)
            ]
            full_grads.append(torch.cat([g.reshape(-1) for g in safe_grads]))
            if include_layers:
                layer_grads.append(
                    {
                        layer: torch.cat([safe_grads[i].reshape(-1) for i in indices])
                        for layer, indices in layer_indices.items()
                    }
                )

        return full_grads, layer_grads

    def calculate_similarity_summary(
        self, grads_i_v: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return minimum and mean pairwise cosine similarity of flat vectors."""
        if len(grads_i_v) < 2:
            raise ValueError("Expected at least two source-domain gradients")
        pairwise = [
            self.cos(grads_i_v[i], grads_i_v[j])
            for i, j in itertools.combinations(range(len(grads_i_v)), 2)
        ]
        sims = torch.stack(pairwise)
        return sims.min(), sims.mean()

    def calculate_layerwise_scales(
        self, layer_grads_i_v: list[dict[str, torch.Tensor]]
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Allocate larger perturbations to backbone stages with stronger conflicts."""
        layer_min_sims = {}
        conflicts = []
        layer_names = list(self._layer_param_groups.keys())
        for layer in layer_names:
            pairwise = [
                self.cos(layer_grads_i_v[i][layer], layer_grads_i_v[j][layer])
                for i, j in itertools.combinations(range(len(layer_grads_i_v)), 2)
            ]
            s_min = torch.stack(pairwise).min()
            layer_min_sims[layer] = s_min
            # Map cosine similarity [-1, 1] to conflict severity [0, 1].
            conflicts.append(((1.0 - s_min.clamp(-1.0, 1.0)) / 2.0).clamp_min(1e-6))

        conflict_tensor = torch.stack(conflicts)
        scales = conflict_tensor / conflict_tensor.mean().clamp_min(1e-6)
        scales = scales.clamp(self.gga_layer_scale_min, self.gga_layer_scale_max)
        # Keep the mean perturbation scale equal to the global-rho baseline.
        scales = scales / scales.mean().clamp_min(1e-6)
        if self.gga_layer_scale_policy == "bounded":
            # Contract deviations toward one, preserving ordering and mean.
            # The historical policy intentionally retains its original behavior.
            deviations = scales - 1.0
            positive = float(deviations.max().item())
            negative = float((-deviations).max().item())
            factor = 1.0
            if positive > 0.0:
                factor = min(factor, (self.gga_layer_scale_max - 1.0) / positive)
            if negative > 0.0:
                factor = min(factor, (1.0 - self.gga_layer_scale_min) / negative)
            scales = 1.0 + factor * deviations
        return (
            {
                layer: float(scales[i].detach().cpu().item())
                for i, layer in enumerate(layer_names)
            },
            {
                layer: float(layer_min_sims[layer].detach().cpu().item())
                for layer in layer_names
            },
        )

    def update_simulated_annealing(
        self,
        x: list[torch.Tensor] | tuple[torch.Tensor, ...],
        y: list[torch.Tensor] | tuple[torch.Tensor, ...],
        **kwargs: Any,
    ) -> dict[str, float | int]:
        """Search with mean/min similarity and optional layer-wise scaling."""
        all_x = torch.cat(x)
        all_y = torch.cat(y)

        grads_i_v, layer_grads_i_v = self.calculate_domain_gradients(
            x, y, include_layers=True
        )
        initial_min_sim, initial_mean_sim = self.calculate_similarity_summary(grads_i_v)
        best_min_sim = initial_min_sim
        best_mean_sim = initial_mean_sim
        accepted_count = 0
        current_loss = F.cross_entropy(self.predict(all_x), all_y).item()

        layer_scales, layer_min_sims = self.calculate_layerwise_scales(layer_grads_i_v)
        applied_scales = (
            layer_scales if self.gga_perturbation_mode == "layerwise" else None
        )

        current_params = [param.detach().clone() for param in self.network.parameters()]
        self.save_best_weights()
        # V4: budget selected by the previous EMA state
        search_steps = int(self.gga_budget_current)
        search_steps = max(self.gga_budget_min, min(self.gga_budget_max, search_steps))
        best_search_loss = current_loss
        best_objective = (
            initial_min_sim if self.gga_similarity_target == "min" else initial_mean_sim
        )

        for _ in range(search_steps):
            self.perturb_weights(applied_scales)
            candidate_grads, _ = self.calculate_domain_gradients(
                x, y, include_layers=False
            )
            candidate_min_sim, candidate_mean_sim = self.calculate_similarity_summary(
                candidate_grads
            )
            candidate_loss = F.cross_entropy(self.predict(all_x), all_y).item()
            candidate_objective = (
                candidate_min_sim
                if self.gga_similarity_target == "min"
                else candidate_mean_sim
            )

            delta_loss = candidate_loss - best_search_loss
            if delta_loss < 0.1 and candidate_objective > best_objective:
                best_objective = candidate_objective
                best_min_sim = candidate_min_sim
                best_mean_sim = candidate_mean_sim
                best_search_loss = candidate_loss
                self.save_best_weights()
                accepted_count += 1

            # Every candidate is sampled around the same pre-search theta_t,
            # matching the reference algorithm's theta_a = theta_t + U(-rho,rho).
            with torch.no_grad():
                for param, original_param in zip(
                    self.network.parameters(), current_params, strict=False
                ):
                    param.copy_(original_param)

        self.restore_best_weights()
        loss = F.cross_entropy(self.predict(all_x), all_y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        result = {
            "loss": float(loss.item()),
            "gga_min_sim_initial": float(initial_min_sim.detach().cpu().item()),
            "gga_mean_sim_initial": float(initial_mean_sim.detach().cpu().item()),
            "gga_min_sim_best": float(best_min_sim.detach().cpu().item()),
            "gga_mean_sim_best": float(best_mean_sim.detach().cpu().item()),
            "gga_search_gain_min": float(
                (best_min_sim - initial_min_sim).detach().cpu().item()
            ),
            "gga_search_gain_mean": float(
                (best_mean_sim - initial_mean_sim).detach().cpu().item()
            ),
            "gga_accept_rate": float(accepted_count / search_steps),
        }
        result["gga_candidate_count"] = int(search_steps)
        result["gga_accepted_count"] = int(accepted_count)
        if self.gga_variant == "v4":
            # V4: EMA of search gain and candidate acceptance
            initial_objective = (
                initial_min_sim
                if self.gga_similarity_target == "min"
                else initial_mean_sim
            )

            objective_gain = max(
                0.0, float((best_objective - initial_objective).detach().cpu().item())
            )
            accept_rate = float(accepted_count / max(search_steps, 1))

            if self.gga_ema_gain is None:
                self.gga_ema_gain = objective_gain
                self.gga_ema_accept = accept_rate
            else:
                beta = self.gga_ema_beta
                self.gga_ema_gain = (
                    beta * self.gga_ema_gain + (1.0 - beta) * objective_gain
                )
                self.gga_ema_accept = (
                    beta * self.gga_ema_accept + (1.0 - beta) * accept_rate
                )

            gain_score = min(
                max(self.gga_ema_gain / self.gga_budget_gain_target, 0.0), 1.0
            )
            accept_score = min(
                max(self.gga_ema_accept / self.gga_budget_accept_target, 0.0), 1.0
            )

            budget_efficiency = 0.5 * gain_score + 0.5 * accept_score

            next_budget = int(
                round(
                    self.gga_budget_min
                    + budget_efficiency * (self.gga_budget_max - self.gga_budget_min)
                )
            )

            next_budget = max(
                self.gga_budget_min, min(self.gga_budget_max, next_budget)
            )

            self.gga_budget_current = next_budget

            result.update(
                {
                    "gga_ema_gain": float(self.gga_ema_gain),
                    "gga_ema_accept_rate": float(self.gga_ema_accept),
                    "gga_budget_efficiency": float(budget_efficiency),
                    "gga_next_budget": int(next_budget),
                }
            )

        for layer in self._layer_param_groups:
            result[f"gga_layer_min_sim_{layer}"] = float(layer_min_sims[layer])
            result[f"gga_layer_scale_{layer}"] = float(layer_scales[layer])
        return result

    def update(
        self,
        x: list[torch.Tensor] | tuple[torch.Tensor, ...],
        y: list[torch.Tensor] | tuple[torch.Tensor, ...],
        **kwargs: Any,
    ) -> dict[str, float]:
        """Perform a standard ERM update outside the search window."""
        all_x = torch.cat(x)
        all_y = torch.cat(y)

        loss = F.cross_entropy(self.predict(all_x), all_y)
        self.optimizer.zero_grad()
        loss.backward()

        self.optimizer.step()

        return {"loss": loss.item()}

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return floating-point class logits of shape (batch, num_classes)."""
        return self.network(x)
