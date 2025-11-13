# Copyright (c) OpenMMLab. All rights reserved.
import torch
import os

from ..moe import SoftmaxTopKBuilder, SoftmaxTopKImpl


class DefaultSoftmaxTopKImpl(SoftmaxTopKImpl):
    """RMS norm implementation api."""

    def __init__(self, top_k: int, dim: int = -1):
        self.top_k = top_k
        self.dim = dim

    def forward(self, x: torch.Tensor):
        """forward."""
        routing_weights = torch.softmax(x, dim=self.dim, dtype=torch.float32)
        topk_weights, topk_ids = torch.topk(routing_weights, self.top_k, dim=self.dim)
        return topk_weights, topk_ids
    

class AvgSoftmaxTopKImpl(SoftmaxTopKImpl):
    """RMS norm implementation api."""

    def __init__(self, top_k: int, dim: int = -1):
        self.top_k = top_k
        self.dim = dim
        self.n_groups = int(os.getenv('ROUTER_N_GROUPS', 8))
    
    def forward(self, x: torch.Tensor):
        """forward."""
        routing_weights = torch.softmax(x, dim=self.dim, dtype=torch.float32)  # seq, ne
        seq, ne = routing_weights.shape
        group_size = max(1, ne // self.n_groups)
        routing_weights = routing_weights.view(seq, self.n_groups, group_size)
        group_local_max_idx = torch.topk(routing_weights, k=self.top_k // self.n_groups, dim=2)[1]  # [seq, n_groups, top_k_per_group]
        group_offsets = (torch.arange(self.n_groups, device=routing_weights.device) * group_size).view(1, -1, 1)  # [1, n_groups, 1]
        topk_ids = (group_local_max_idx + group_offsets).to(torch.long)  # [seq, n_groups, top_k_per_group]
        routing_weights = routing_weights.view(seq, ne)
        topk_ids = topk_ids.view(seq, -1)  # [seq, top_k]
        topk_weights = routing_weights.gather(1, topk_ids)
        return topk_weights, topk_ids


class DefaultSoftmaxTopKBuilder(SoftmaxTopKBuilder):
    """RMS norm implementation builder."""

    @staticmethod
    def build(top_k: int, dim: int = -1):
        """build."""
        if os.getenv('USE_GROUPED_ROUTER', '0') == '1':
            # with open('/mnt/shared-storage-user/caoweihan/lmdeploy_log.txt', 'a') as f:
            #     f.write('use AvgSoftmaxTopKImpl\n')
            print("use AvgSoftmaxTopKImpl")
            return AvgSoftmaxTopKImpl(top_k, dim)
        # with open('/mnt/shared-storage-user/caoweihan/lmdeploy_log.txt', 'a') as f:
        #     f.write('use DefaultSoftmaxTopKImpl\n')
        print("use DefaultSoftmaxTopKImpl")
        return DefaultSoftmaxTopKImpl(top_k, dim)
