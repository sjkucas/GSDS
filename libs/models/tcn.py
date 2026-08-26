# Originally written by yabufarha
# https://github.com/yabufarha/ms-tcn/blob/master/model.py

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiStageTCN(nn.Module):
    """
    Y. Abu Farha and J. Gall.
    MS-TCN: Multi-Stage Temporal Convolutional Network for Action Segmentation.
    In IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2019

    parameters used in originl paper:
        n_features: 64
        n_stages: 4
        n_layers: 10
    """

    def __init__(
        self,
        in_channel: int,
        n_features: int,
        n_classes: int,
        n_stages: int,
        n_layers: int,
        **kwargs: Any
    ) -> None:
        super().__init__()
        self.stage1 = SingleStageTCN(in_channel, n_features, n_classes, n_layers)

        stages = [
            SingleStageTCN(n_classes, n_features, n_classes, n_layers)
            for _ in range(n_stages - 1)
        ]
        self.stages = nn.ModuleList(stages)

        if n_classes == 1:
            self.activation = nn.Sigmoid()
        else:
            self.activation = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # for training
            outputs = []
            out = self.stage1(x)
            outputs.append(out)
            for stage in self.stages:
                out = stage(self.activation(out))
                outputs.append(out)
            return outputs
        else:
            # for evaluation
            out = self.stage1(x)
            for stage in self.stages:
                out = stage(self.activation(out))
            return out

class SingleStageTCN(nn.Module):
    def __init__(
        self,
        in_channel: int,
        n_features: int,
        n_classes: int,
        n_layers: int,
        **kwargs: Any
    ) -> None:
        super().__init__()
        self.conv_in = nn.Conv1d(in_channel, n_features, 1)
        layers = [
            DilatedResidualLayer(2 ** i, n_features, n_features)
            for i in range(n_layers)
        ]
        self.layers = nn.ModuleList(layers)
        self.conv_out = nn.Conv1d(n_features, n_classes, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out, mask)
        out = self.conv_out(out)
        return out * mask[:, 0:1, :]

class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation: int, in_channel: int, out_channels: int) -> None:
        super().__init__()
        self.conv_dilated = nn.Conv1d(
            in_channel, out_channels, 3, padding=dilation, dilation=dilation
        )
        self.conv_in = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = F.relu(self.conv_dilated(x))
        out = self.conv_in(out)
        out = self.dropout(out)

        return (x + out) * mask[:, 0:1, :]

#=====================================================
import torch
import torch.nn as nn

class unit_tcn(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1, dilation=1, norm='BN', dropout=0):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm_cfg = norm if isinstance(norm, dict) else dict(type=norm)
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1))
        self.bn = nn.BatchNorm2d(out_channels) if norm is not None else nn.Identity()
        self.drop = nn.Dropout(dropout, inplace=True)
        self.stride = stride

    def forward(self, x):
        return self.drop(self.bn(self.conv(x)))

    def init_weights(self):
        conv_init(self.conv)
        bn_init(self.bn, 1)


class mstcn(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 mid_channels=None,
                 num_joints=25,
                 dropout=0.,
                 ms_cfg=[(3, 1), (3, 2), (3, 3), (3, 4), ('max', 3), '1x1'],
                 stride=1):

        super().__init__()
        self.ms_cfg = ms_cfg
        num_branches = len(ms_cfg)
        self.num_branches = num_branches
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.act = nn.ReLU()
        self.num_joints = num_joints
        self.add_coeff = nn.Parameter(torch.zeros(self.num_joints))

        if mid_channels is None:
            mid_channels = out_channels // num_branches
            rem_mid_channels = out_channels - mid_channels * (num_branches - 1)
        else:
            assert isinstance(mid_channels, float) and mid_channels > 0
            mid_channels = int(out_channels * mid_channels)
            rem_mid_channels = mid_channels

        self.mid_channels = mid_channels
        self.rem_mid_channels = rem_mid_channels

        branches = []
        for i, cfg in enumerate(ms_cfg):
            branch_c = rem_mid_channels if i == 0 else mid_channels
            if cfg == '1x1':
                branches.append(nn.Conv2d(in_channels, branch_c, kernel_size=1, stride=(stride, 1)))
                continue
            assert isinstance(cfg, tuple)
            if cfg[0] == 'max':
                branches.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, branch_c, kernel_size=1), nn.BatchNorm2d(branch_c), self.act,
                        nn.MaxPool2d(kernel_size=(cfg[1], 1), stride=(stride, 1), padding=(1, 0))))
                continue
            assert isinstance(cfg[0], int) and isinstance(cfg[1], int)
            branch = nn.Sequential(
                nn.Conv2d(in_channels, branch_c, kernel_size=1), nn.BatchNorm2d(branch_c), self.act,
                unit_tcn(branch_c, branch_c, kernel_size=cfg[0], stride=stride, dilation=cfg[1], norm=None))
            branches.append(branch)

        self.branches = nn.ModuleList(branches)
        tin_channels = mid_channels * (num_branches - 1) + rem_mid_channels

        self.transform = nn.Sequential(
            nn.BatchNorm2d(tin_channels), self.act, nn.Conv2d(tin_channels, out_channels, kernel_size=1))

        self.bn = nn.BatchNorm2d(out_channels)
        self.drop = nn.Dropout(dropout, inplace=True)

    def inner_forward(self, x):
        N, C, T, V = x.shape
        x = torch.cat([x, x.mean(-1, keepdim=True)], -1)

        branch_outs = []
        for tempconv in self.branches:
            out = tempconv(x)
            branch_outs.append(out)

        out = torch.cat(branch_outs, dim=1)
        local_feat = out[..., :V]
        global_feat = out[..., V]
        global_feat = torch.einsum('nct,v->nctv', global_feat, self.add_coeff[:V])
        feat = local_feat + global_feat
        feat = self.transform(feat)
        return feat

    def forward(self, x):
        out = self.inner_forward(x)
        out = self.bn(out)
        return self.drop(out)


def conv_init(conv):
    nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)



import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalDensityTokenAggregation(nn.Module):
    """
    Density-driven Token Aggregation for temporal skeleton features.

    Input:
        x: [B, T, C]

    Output:
        merged_tokens: [B, K, C]
        center_indices: [B, K]
        assignments: [B, T]
    """

    def __init__(
        self,
        keep_ratio: float = 0.03,
        min_clusters: int = 8,
        max_clusters: Optional[int] = None,
        subsample_factor: int = 4,
        density_neighbors: int = 8,
        temperature: float = 0.1,
        deterministic_sampling: bool = True,
        norm_restoration: str = "cluster_mean",
        eps: float = 1e-6,
    ):
        super().__init__()

        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError(
                f"keep_ratio must be in (0, 1], but got {keep_ratio}."
            )

        if subsample_factor < 2:
            raise ValueError("subsample_factor should be at least 2.")

        if temperature <= 0:
            raise ValueError("temperature must be positive.")

        if norm_restoration not in {
            "none",
            "global_max",
            "cluster_mean",
        }:
            raise ValueError(
                "norm_restoration must be one of "
                "{'none', 'global_max', 'cluster_mean'}."
            )

        self.keep_ratio = keep_ratio
        self.min_clusters = min_clusters
        self.max_clusters = max_clusters
        self.subsample_factor = subsample_factor
        self.density_neighbors = density_neighbors
        self.temperature = temperature
        self.deterministic_sampling = deterministic_sampling
        self.norm_restoration = norm_restoration
        self.eps = eps

    def _get_cluster_num(self, sequence_length: int) -> int:
        cluster_num = max(
            self.min_clusters,
            int(round(sequence_length * self.keep_ratio)),
        )

        if self.max_clusters is not None:
            cluster_num = min(cluster_num, self.max_clusters)

        return min(cluster_num, sequence_length)

    def _stratified_temporal_sampling(
        self,
        sequence_length: int,
        cluster_num: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Divide the sequence into K contiguous temporal regions and sample
        several candidate frames from each region.

        Returns:
            sampled_indices: [S]
        """
        target_sample_num = min(
            sequence_length,
            max(
                2 * cluster_num,
                self.subsample_factor * cluster_num,
            ),
        )

        samples_per_region = max(
            1,
            math.ceil(target_sample_num / cluster_num),
        )

        sampled_indices = []

        for region_idx in range(cluster_num):
            start = math.floor(
                region_idx * sequence_length / cluster_num
            )
            end = math.floor(
                (region_idx + 1) * sequence_length / cluster_num
            )

            end = max(end, start + 1)
            region_length = end - start

            num_samples = min(samples_per_region, region_length)

            if self.deterministic_sampling:
                # Uniformly sample within the temporal interval.
                relative_indices = torch.linspace(
                    0,
                    region_length - 1,
                    steps=num_samples,
                    device=device,
                ).round().long()
            else:
                relative_indices = torch.randperm(
                    region_length,
                    device=device,
                )[:num_samples]

            sampled_indices.append(start + relative_indices)

        sampled_indices = torch.cat(sampled_indices, dim=0)
        sampled_indices = torch.unique(sampled_indices, sorted=True)

        # Supplement candidates when rounding produces too few samples.
        if sampled_indices.numel() < target_sample_num:
            all_indices = torch.arange(sequence_length, device=device)

            selected_mask = torch.zeros(
                sequence_length,
                dtype=torch.bool,
                device=device,
            )
            selected_mask[sampled_indices] = True

            remaining_indices = all_indices[~selected_mask]
            required = target_sample_num - sampled_indices.numel()

            if self.deterministic_sampling:
                supplement_position = torch.linspace(
                    0,
                    remaining_indices.numel() - 1,
                    steps=required,
                    device=device,
                ).round().long()
                supplement = remaining_indices[supplement_position]
            else:
                supplement = remaining_indices[
                    torch.randperm(
                        remaining_indices.numel(),
                        device=device,
                    )[:required]
                ]

            sampled_indices = torch.cat(
                [sampled_indices, supplement],
                dim=0,
            )

        return sampled_indices[:target_sample_num]

    @staticmethod
    def _batch_gather(
        x: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        x:       [B, T, C]
        indices: [B, K]

        return:  [B, K, C]
        """
        batch_size, _, channels = x.shape

        gather_indices = indices.unsqueeze(-1).expand(
            batch_size,
            indices.shape[1],
            channels,
        )

        return torch.gather(x, dim=1, index=gather_indices)

    def _select_density_centers(
        self,
        normalized_x: torch.Tensor,
        cluster_num: int,
    ) -> torch.Tensor:
        """
        Select centers using density-peak scores.

        normalized_x: [B, T, C]

        return:
            center_indices: [B, K]
        """
        batch_size, sequence_length, _ = normalized_x.shape
        device = normalized_x.device

        sampled_indices = self._stratified_temporal_sampling(
            sequence_length=sequence_length,
            cluster_num=cluster_num,
            device=device,
        )

        # [B, S, C]
        sampled_x = normalized_x[:, sampled_indices, :]

        # [B, S, S]
        sampled_similarity = torch.matmul(
            sampled_x,
            sampled_x.transpose(-1, -2),
        )

        sample_num = sampled_x.shape[1]

        diagonal_mask = torch.eye(
            sample_num,
            dtype=torch.bool,
            device=device,
        ).unsqueeze(0)

        sampled_similarity = sampled_similarity.masked_fill(
            diagonal_mask,
            -1.0,
        )

        # Local density: average cosine similarity to m nearest neighbors.
        neighbor_num = min(
            self.density_neighbors,
            sample_num - 1,
        )

        nearest_similarity = torch.topk(
            sampled_similarity,
            k=neighbor_num,
            dim=-1,
            largest=True,
        ).values

        density = nearest_similarity.mean(dim=-1)

        # A tiny deterministic offset avoids ties.
        tie_break = torch.arange(
            sample_num,
            device=device,
            dtype=density.dtype,
        )
        tie_break = tie_break / max(sample_num, 1)
        density = density + tie_break.unsqueeze(0) * 1e-6

        # higher_density_mask[b, i, j] = True:
        # sampled token j has higher density than token i.
        higher_density_mask = (
            density[:, None, :] > density[:, :, None]
        )

        similarity_to_higher = sampled_similarity.masked_fill(
            ~higher_density_mask,
            float("-inf"),
        )

        max_similarity_to_higher = similarity_to_higher.max(
            dim=-1
        ).values

        separation = 1.0 - max_similarity_to_higher

        # For the maximum-density point, no higher-density point exists.
        # Use its maximum distance to all other candidates.
        no_higher_density = ~higher_density_mask.any(dim=-1)
        maximum_distance = 1.0 - sampled_similarity.min(dim=-1).values

        separation = torch.where(
            no_higher_density,
            maximum_distance,
            separation,
        )

        separation = separation.clamp_min(0.0)

        # Density peak score: gamma = rho * delta.
        center_score = density * separation

        center_in_sample = torch.topk(
            center_score,
            k=cluster_num,
            dim=-1,
            largest=True,
        ).indices

        sampled_indices_batch = sampled_indices.unsqueeze(0).expand(
            batch_size,
            -1,
        )

        center_indices = torch.gather(
            sampled_indices_batch,
            dim=1,
            index=center_in_sample,
        )

        return center_indices

    def _restore_norm(
        self,
        merged_tokens: torch.Tensor,
        x: torch.Tensor,
        assignment: torch.Tensor,
        weights: torch.Tensor,
        cluster_num: int,
    ) -> torch.Tensor:
        if self.norm_restoration == "none":
            return merged_tokens

        merged_norm = merged_tokens.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(self.eps)

        merged_direction = merged_tokens / merged_norm

        if self.norm_restoration == "global_max":
            # Faithful to the SAT repository/paper implementation.
            target_norm = x.norm(dim=-1).amax(
                dim=1,
                keepdim=True,
            ).unsqueeze(-1)

            return merged_direction * target_norm

        # More conservative option for skeleton temporal features:
        # restore each prototype using the weighted mean norm of frames
        # assigned to that cluster.
        batch_size, sequence_length, _ = x.shape

        frame_norm = x.norm(dim=-1, keepdim=True)
        weighted_frame_norm = frame_norm * weights.unsqueeze(-1)

        cluster_norm_sum = x.new_zeros(
            batch_size,
            cluster_num,
            1,
        )

        scatter_index = assignment.unsqueeze(-1)

        cluster_norm_sum.scatter_add_(
            dim=1,
            index=scatter_index,
            src=weighted_frame_norm,
        )

        cluster_weight_sum = x.new_zeros(
            batch_size,
            cluster_num,
            1,
        )

        cluster_weight_sum.scatter_add_(
            dim=1,
            index=scatter_index,
            src=weights.unsqueeze(-1),
        )

        target_norm = cluster_norm_sum / cluster_weight_sum.clamp_min(
            self.eps
        )

        return merged_direction * target_norm

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, T, C]

        Returns:
            merged_tokens: [B, K, C]
            center_indices: [B, K]
            assignment: [B, T]
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape [B, T, C], got {x.shape}."
            )

        batch_size, sequence_length, channels = x.shape
        cluster_num = self._get_cluster_num(sequence_length)

        normalized_x = F.normalize(
            x.float(),
            dim=-1,
            eps=self.eps,
        ).to(dtype=x.dtype)

        # Top-k center selection and hard assignment are discrete.
        # Excluding them from the autograd graph saves memory.
        with torch.no_grad():
            center_indices = self._select_density_centers(
                normalized_x=normalized_x,
                cluster_num=cluster_num,
            )

            normalized_centers = self._batch_gather(
                normalized_x,
                center_indices,
            )

            # [B, T, K]
            token_center_similarity = torch.matmul(
                normalized_x,
                normalized_centers.transpose(-1, -2),
            )

            # Hard assignment of each frame to one temporal prototype.
            assignment = token_center_similarity.argmax(dim=-1)

        # Recompute similarities so similarity weights remain differentiable.
        centers = self._batch_gather(x, center_indices)
        normalized_centers = F.normalize(
            centers,
            dim=-1,
            eps=self.eps,
        )

        token_center_similarity = torch.matmul(
            F.normalize(x, dim=-1, eps=self.eps),
            normalized_centers.transpose(-1, -2),
        )

        assigned_similarity = torch.gather(
            token_center_similarity,
            dim=2,
            index=assignment.unsqueeze(-1),
        ).squeeze(-1)

        # Similarity-weighted aggregation from the SAT paper.
        # Subtracting the per-sequence maximum improves numerical stability.
        assigned_similarity = (
            assigned_similarity
            - assigned_similarity.amax(dim=1, keepdim=True)
        )

        weights = torch.exp(
            assigned_similarity / self.temperature
        )

        merged_sum = x.new_zeros(
            batch_size,
            cluster_num,
            channels,
        )

        scatter_index = assignment.unsqueeze(-1).expand(
            -1,
            -1,
            channels,
        )

        merged_sum.scatter_add_(
            dim=1,
            index=scatter_index,
            src=x * weights.unsqueeze(-1),
        )

        weight_sum = x.new_zeros(
            batch_size,
            cluster_num,
            1,
        )

        weight_sum.scatter_add_(
            dim=1,
            index=assignment.unsqueeze(-1),
            src=weights.unsqueeze(-1),
        )

        merged_tokens = merged_sum / weight_sum.clamp_min(self.eps)

        merged_tokens = self._restore_norm(
            merged_tokens=merged_tokens,
            x=x,
            assignment=assignment,
            weights=weights,
            cluster_num=cluster_num,
        )

        return merged_tokens, center_indices, assignment


class TemporalSelectiveAggregationAttention(nn.Module):
    """
    Selective Aggregation Attention for skeleton action segmentation.

    Expected input:
        x: [B, C, T]

    Output:
        out: [B, C, T]

    Full-resolution temporal Query:
        Q: [B, H, T, Dq]

    Compressed temporal Key/Value:
        K: [B, H, K, Dq]
        V: [B, H, K, Dv]
    """

    def __init__(
        self,
        channels: int = 64,
        num_heads: int = 4,
        keep_ratio: float = 0.03,
        qk_ratio: float = 0.5,
        min_clusters: int = 8,
        max_clusters: Optional[int] = 256,
        subsample_factor: int = 4,
        density_neighbors: int = 8,
        aggregation_temperature: float = 0.1,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
        norm_restoration: str = "cluster_mean",
        use_residual: bool = True,
    ):
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError(
                f"channels={channels} must be divisible by "
                f"num_heads={num_heads}."
            )

        qk_channels = int(channels * qk_ratio)

        # Make qk_channels divisible by num_heads.
        qk_channels = max(
            num_heads,
            (qk_channels // num_heads) * num_heads,
        )

        if qk_channels % num_heads != 0:
            raise ValueError(
                "The compressed Q/K dimension must be divisible "
                "by num_heads."
            )

        self.channels = channels
        self.num_heads = num_heads
        self.qk_channels = qk_channels
        self.qk_head_dim = qk_channels // num_heads
        self.value_head_dim = channels // num_heads
        self.scale = self.qk_head_dim ** -0.5
        self.use_residual = use_residual

        self.input_norm = nn.LayerNorm(channels)

        self.aggregation = TemporalDensityTokenAggregation(
            keep_ratio=keep_ratio,
            min_clusters=min_clusters,
            max_clusters=max_clusters,
            subsample_factor=subsample_factor,
            density_neighbors=density_neighbors,
            temperature=aggregation_temperature,
            norm_restoration=norm_restoration,
        )

        self.query_projection = nn.Linear(
            channels,
            qk_channels,
            bias=True,
        )

        self.key_projection = nn.Linear(
            channels,
            qk_channels,
            bias=True,
        )

        self.value_projection = nn.Linear(
            channels,
            channels,
            bias=True,
        )

        self.output_projection = nn.Linear(
            channels,
            channels,
            bias=True,
        )

        self.attention_dropout = nn.Dropout(attention_dropout)
        self.projection_dropout = nn.Dropout(projection_dropout)

        # Small residual scale avoids destabilizing an existing backbone
        # when inserting this module into a trained architecture.
        self.residual_scale = nn.Parameter(
            torch.full((channels,), 1e-4)
        )

    def forward(
        self,
        x: torch.Tensor,
        return_auxiliary: bool = False,
    ):
        """
        Args:
            x:
                [B, C, T], for example [4, 64, 6000].

            return_auxiliary:
                Return cluster indices, assignments and attention map.

        Returns:
            output:
                [B, C, T]

            auxiliary, when requested:
                dictionary containing clustering information.
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected input [B, C, T], got {x.shape}."
            )

        batch_size, channels, sequence_length = x.shape

        if channels != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, got {channels}."
            )

        residual = x

        # [B, C, T] -> [B, T, C]
        tokens = x.transpose(1, 2).contiguous()
        tokens = self.input_norm(tokens)

        # [B, K, C]
        compressed_tokens, center_indices, assignment = (
            self.aggregation(tokens)
        )

        cluster_num = compressed_tokens.shape[1]

        # Full-resolution Query: [B, H, T, Dq]
        query = self.query_projection(tokens)
        query = query.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.qk_head_dim,
        ).permute(0, 2, 1, 3)

        # Compressed Key: [B, H, K, Dq]
        key = self.key_projection(compressed_tokens)
        key = key.reshape(
            batch_size,
            cluster_num,
            self.num_heads,
            self.qk_head_dim,
        ).permute(0, 2, 1, 3)

        # Compressed Value: [B, H, K, Dv]
        value = self.value_projection(compressed_tokens)
        value = value.reshape(
            batch_size,
            cluster_num,
            self.num_heads,
            self.value_head_dim,
        ).permute(0, 2, 1, 3)

        # Attention matrix: [B, H, T, K]
        attention_logits = torch.matmul(
            query,
            key.transpose(-1, -2),
        ) * self.scale

        attention = torch.softmax(
            attention_logits,
            dim=-1,
        )

        attention = self.attention_dropout(attention)

        # [B, H, T, Dv]
        output = torch.matmul(attention, value)

        # [B, T, C]
        output = output.permute(0, 2, 1, 3).contiguous()
        output = output.reshape(
            batch_size,
            sequence_length,
            channels,
        )

        output = self.output_projection(output)
        output = self.projection_dropout(output)

        # [B, T, C] -> [B, C, T]
        output = output.transpose(1, 2).contiguous()

        if self.use_residual:
            output = residual + (
                output * self.residual_scale.view(1, -1, 1)
            )

        if not return_auxiliary:
            return output

        auxiliary = {
            "center_indices": center_indices,       # [B, K]
            "assignments": assignment,              # [B, T]
            "compressed_tokens": compressed_tokens, # [B, K, C]
            "attention": attention,                 # [B, H, T, K]
        }

        return output, auxiliary


class Curvature(nn.Module):
    def __init__(self, q, w=10):
        super().__init__()
        self.q = q
        self.w = w

    def curvature_estimation(self, embs, q=10, device=0, w=10, normalization=None):
        embs = torch.tensor(embs, device=device)
        batch_size, emb_dim, seq_len = embs.shape

        # 根据选择的归一化方案进行处理
        if normalization is not None and normalization.lower() != 'none':
            # 计算归一化所需的范数
            if normalization.lower() == 'temporal':
                # 时序归一化：沿seq_len维度归一化
                norms = torch.norm(embs, p=2, dim=2, keepdim=True) + 1e-8
            elif normalization.lower() == 'channel':
                # 通道归一化：沿emb_dim维度归一化
                norms = torch.norm(embs, p=2, dim=1, keepdim=True) + 1e-8
            elif normalization.lower() == 'global':
                # 全局归一化：沿emb_dim和seq_len维度归一化
                norms = torch.norm(embs, p=2, dim=(1, 2), keepdim=True) + 1e-8
            else:
                raise ValueError(
                    f"不支持的归一化方案: {normalization}，可选方案为'none', 'temporal', 'channel', 'global'")

            # 应用L2归一化
            embs = embs / norms
        q = self.q
        w = self.w

        # 转置维度用于卷积操作
        # embs = embs.permute(0, 2, 1)  # [B, D, T]

        # 构建左右padding
        embs_pad_left = F.pad(embs, (q - 1, 0), mode='replicate')
        embs_pad_right = F.pad(embs, (0, q - 1), mode='replicate')

        # 构建差分卷积核
        kernel = torch.zeros(emb_dim, 1, q, device=embs.device)
        kernel[:, :, 0] = -1
        kernel[:, :, -1] = 1

        # 并行计算左右变化向量
        cv_left = F.conv1d(embs_pad_left, kernel, groups=emb_dim)
        cv_right = F.conv1d(embs_pad_right, kernel, groups=emb_dim)

        # 恢复原始维度
        cv_left = cv_left.permute(0, 2, 1)  # [B, T, D]
        cv_right = cv_right.permute(0, 2, 1)

        # 计算向量范数
        norm_left = torch.norm(cv_left, dim=2, keepdim=True)  # [B, T, 1]
        norm_right = torch.norm(cv_right, dim=2, keepdim=True)

        # 计算余弦相似度
        cos_sim = F.cosine_similarity(cv_left, cv_right, dim=2)
        cos_sim = torch.clamp(cos_sim, -1 + 1e-6, 1 - 1e-6)

        # 计算角度和曲率
        angle = torch.acos(cos_sim)
        curvature = angle / (norm_left.squeeze() + norm_right.squeeze() + 1e-6)

        # 移动平均平滑
        curvature = curvature.unsqueeze(1)  # [B, 1, T]
        curvature_pad = F.pad(curvature, (w - 1, w), mode='replicate')
        avg_kernel = torch.ones(1, 1, 2 * w, device=embs.device) / (2 * w)
        movavg = F.conv1d(curvature_pad, avg_kernel)

        # 反转并标准化到[0,1]
        movavg = movavg.squeeze(1)  # [B, T]
        movavg = movavg.max(dim=1, keepdim=True)[0] - movavg
        min_val = movavg.min(dim=1, keepdim=True)[0]
        max_val = movavg.max(dim=1, keepdim=True)[0]
        movavg = (movavg - min_val) / (max_val - min_val + 1e-6)

        curv = torch.squeeze(curvature)
        curv = torch.max(curv) - curv  # make CP higher than In-Segment
        curv = (curv - torch.min(curv)) / (torch.max(curv) - torch.min(curv))

        curv_reciprocal = ((norm_left.squeeze() + norm_right.squeeze()) / (angle + 1e-6))
        curv_reciprocal = (curv_reciprocal - torch.min(curv_reciprocal)) / (
                    torch.max(curv_reciprocal) - torch.min(curv_reciprocal))

        return curv, curv_reciprocal, movavg
    def forward(self, embs):
        # 计算预测曲率
        _, pred_curv, _ = self.curvature_estimation(embs)  # [B, T]
        return pred_curv


