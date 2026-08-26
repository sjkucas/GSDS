import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_
import math
import numpy as np
import einops
class SniAttModule(nn.Module):
    def __init__(self, dilation, in_channels, out_channels, r1, r2, att_type, stage, alpha, joint_num, segment_num, A):
        super(SniAttModule, self).__init__()

        # self.GCN_layer = ConvFeedForward(A, in_channels, out_channels, dilation)
        # self.convForReshapeV = self.conv_1x1 = nn.Conv1d(out_channels * segment_num, out_channels, 1)

        self.Vatt_layer = Spatial_AttLayer(in_channels, out_channels, in_channels // r1,
                                         num_frames=1,
                                         num_joints= joint_num,
                                         num_heads=3,
                                         kernel_size= (1,1),
                                         use_pes=True,
                                         att_drop= 0)

        # self.TCN_layer = nn.Sequential( nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(dilation, 0), dilation=(dilation, 1)),
        #                             nn.GELU(), nn.BatchNorm2d(in_channels, track_running_stats=False)
        #                             )

        self.convForReshapeT = self.conv_1x1 = nn.Conv1d(out_channels * joint_num, out_channels, 1)
        self.instance_norm = nn.BatchNorm1d(in_channels)
        self.instance_norm2d = nn.BatchNorm2d(in_channels)
        self.att_layer = AttLayer(in_channels, in_channels, out_channels, r1, r1, r2, dilation, att_type=att_type,
                                  stage=stage)  # dilation
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout()
        self.joint_num =joint_num
        self.alpha = alpha
        self.segment_num = segment_num
        self.A = A

        self.feed_forward1 = ConvFeedForward_withoutGCN(joint_num, in_channels * 2, out_channels)
        self.feed_forward2 = ConvFeedForward_withoutGCN(joint_num, in_channels*2, out_channels)
        self.instance_norm2d2 = nn.BatchNorm2d(64)

    def forward(self, x, f, mask):
        # gcn_out, _ = self.GCN_layer(x, self.A)
        gcn_out = x
        N, C, T, V = gcn_out.size()  # N：batch C: channel T:temporal V:joint
        # out = F.avg_pool2d(gcn_out, kernel_size=(T // self.segment_num, 1))
        out = F.adaptive_avg_pool2d(
            gcn_out,
            output_size=(self.segment_num, V)
        )
        out = out.permute(0, 2, 1, 3).contiguous().view(N * self.segment_num, C, V)  # （N*64，C，V）
        out = out.unsqueeze(2)  # (N, C * 64, 1, V)

        out = self.Vatt_layer(out)
        out = out.squeeze(2)
        out = out.view(N, self.segment_num, C, V).permute(0, 2, 1, 3).contiguous()  # （N*64，C，V）

        out = nn.functional.interpolate(out, size=(T, V), mode='bilinear')
        out = torch.concat((gcn_out, out), dim=1)
        out = self.feed_forward1(out)


        # tcn_out = self.TCN_layer(out)
        tcn_out = x
        out1 = tcn_out.permute(0, 1, 3, 2).contiguous()  # （N,C,V,T）
        out1 = out1.view(N, V * C, T)


        out1 = self.convForReshapeT(out1)

        out1 = self.alpha * self.att_layer(self.instance_norm(out1), f, mask) + out1
        out1 = self.conv_1x1(out1)
        out1 = self.dropout(out1)
        out1 = out1.unsqueeze(-1).expand(-1,-1,-1,self.joint_num)
        out1 = self.instance_norm2d(out1)
        out1 = torch.concat((tcn_out, out1),dim=1)
        out1 = self.feed_forward2(out1)
        out = x + 0.1 * out + 0.1 * out1
        # out = self.instance_norm2d2(out)
        return  out * (mask[:, 0:1, :].unsqueeze(-1))

class ConvFeedForward_withoutGCN(nn.Module):
    def __init__(self, joint_num, in_channels, out_channels):
        super(ConvFeedForward_withoutGCN, self).__init__()

        self.convRS = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding=(1, 0), dilation=(1, 1)),
            nn.GELU(), nn.BatchNorm2d(out_channels, track_running_stats=False)

            )

    def _reset_parameters(self):
        constant_(self.layer[0].bias, 0.)

    def forward(self, x):
        out = self.convRS(x)  # gcn
        return out


class Spatial_AttLayer(nn.Module):
    def __init__(self, in_channels, out_channels, qkv_dim,
                 num_frames, num_joints, num_heads,
                 kernel_size, use_pes=True, att_drop=0):
        super().__init__()

        if qkv_dim % 2 != 0:
            raise ValueError(
                f"qkv_dim must be even for Q+/Q- and K+/K- splitting, got {qkv_dim}"
            )

        self.qkv_dim = qkv_dim
        self.head_dim = qkv_dim // 2
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.use_pes = use_pes

        pads = int((kernel_size[1] - 1) / 2)

        if self.use_pes:
            self.pes = Pos_Embed(in_channels, num_frames, num_joints)

        # Q/K 投影；每个 head 的 qkv_dim 随后按通道拆为正、负两条路径
        self.to_q = nn.Conv2d(in_channels, num_heads * qkv_dim, 1, bias=True)
        self.to_k = nn.Conv2d(in_channels, num_heads * qkv_dim, 1, bias=True)

        # 标准 value 投影；保持每个 head 输出 in_channels，以兼容原 out_nets
        self.to_v = nn.Conv2d(
            in_channels, num_heads * in_channels, 1, bias=True
        )

        # λ = exp(λq1·λk1) - exp(λq2·λk2) + λinit
        # 每个 head 均有独立的可学习向量，作为对应通道子空间的平衡因子
        self.lambda_q1 = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.1)

        # 论文中的随机初始化常量，不参与训练
        self.register_buffer(
            "lambda_init",
            torch.empty(1, num_heads, 1, 1).uniform_(0.0, 1.0)
        )

        self.out_nets = nn.Sequential(
            nn.Conv2d(
                in_channels * num_heads,
                out_channels,
                (1, kernel_size[1]),
                padding=(0, pads)
            ),
            nn.BatchNorm2d(out_channels)
        )
        self.ff_net = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels)
        )

        if in_channels != out_channels:
            self.ress = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
            self.rest = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.ress = lambda x: x
            self.rest = lambda x: x

        self.relu = nn.LeakyReLU(0.1)
        self.drop = nn.Dropout(att_drop)

    def forward(self, x):
        N, C, T, V = x.size()
        xs = self.pes(x) + x if self.use_pes else x

        # [N, H, qkv_dim, T, V] -> Q+/Q-、K+/K-
        q = self.to_q(xs).view(N, self.num_heads, self.qkv_dim, T, V)
        k = self.to_k(xs).view(N, self.num_heads, self.qkv_dim, T, V)
        q_pos, q_neg = torch.chunk(q, 2, dim=2)
        k_pos, k_neg = torch.chunk(k, 2, dim=2)

        # 在片段时间维与子通道维上聚合，得到关节间注意力
        scale = math.sqrt(self.head_dim * T)
        pos_attention = torch.einsum(
            "nhctu,nhctv->nhuv", q_pos, k_pos
        ) / scale
        neg_attention = torch.einsum(
            "nhctu,nhctv->nhuv", q_neg, k_neg
        ) / scale

        pos_attention = F.softmax(pos_attention, dim=-1)
        neg_attention = F.softmax(neg_attention, dim=-1)

        lambda_factor = (
            torch.exp((self.lambda_q1 * self.lambda_k1).sum(dim=-1))
            - torch.exp((self.lambda_q2 * self.lambda_k2).sum(dim=-1))
        ).view(1, self.num_heads, 1, 1) + self.lambda_init

        # DFE: positive pathway - λ * negative pathway
        attention = pos_attention - lambda_factor * neg_attention
        attention = self.drop(attention)

        value = self.to_v(x).view(N, self.num_heads, C, T, V)
        xs = torch.einsum(
            "nhctu,nhuv->nhctv", value, attention
        ).contiguous().view(N, self.num_heads * C, T, V)

        x_ress = self.ress(x)
        xs = self.relu(self.out_nets(xs) + x_ress)

        return xs


class Pos_Embed(nn.Module):
    def __init__(self, channels, num_frames, num_joints):
        super().__init__()

        pos_list = []
        for tk in range(num_frames):
            for st in range(num_joints):
                pos_list.append(st)

        position = torch.from_numpy(np.array(pos_list)).unsqueeze(1).float()

        pe = torch.zeros(num_frames * num_joints, channels)

        div_term = torch.exp(torch.arange(0, channels, 2).float() * -(math.log(10000.0) / channels))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.view(num_frames, num_joints, channels).permute(2, 0, 1).unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):  # nctv
        x = self.pe.expand(-1, -1, x.size(2), -1)
        return x

class AttLayer(nn.Module):
    def __init__(self, q_dim, k_dim, v_dim, r1, r2, r3,
                 dilaion, stage, att_type, downrate=1):
        super(AttLayer, self).__init__()

        self.att_dim = q_dim // r1
        if self.att_dim != k_dim // r2:
            raise ValueError(
                "q_dim // r1 must equal k_dim // r2 for differential attention"
            )

        # Project then split the channel axis into Q+/Q- and K+/K-.
        self.query_conv = nn.Conv1d(q_dim, 2 * self.att_dim, kernel_size=1)
        self.key_conv = nn.Conv1d(k_dim, 2 * self.att_dim, kernel_size=1)
        self.value_conv = nn.Conv1d(v_dim, v_dim // r3, kernel_size=1)
        self.conv_out = nn.Conv1d(v_dim // r3, v_dim, kernel_size=1)

        # lambda = exp(lambda_q1 dot lambda_k1)
        #        - exp(lambda_q2 dot lambda_k2) + lambda_init
        self.lambda_q1 = nn.Parameter(torch.randn(self.att_dim) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.att_dim) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.att_dim) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.att_dim) * 0.1)
        self.register_buffer("lambda_init", torch.empty(1).uniform_(0.0, 1.0))

        self.downrate = downrate
        self.dilaion = dilaion
        self.stage = stage
        self.att_type = att_type
        assert self.att_type in ['normal_att', 'block_att', 'sliding_att']
        assert self.stage in ['encoder', 'decoder']

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x1, x2, mask):
        # x1 is from the current stage; x2 is from the last stage.
        query = self.query_conv(x1)

        if self.stage == 'decoder':
            assert x2 is not None
            value = self.value_conv(x2)
            key = self.key_conv(x2)
        else:
            value = self.value_conv(x1)
            key = self.key_conv(x1)

        if self.att_type == 'normal_att':
            return self._normal_self_att(query, key, value, mask)
        elif self.att_type == 'block_att':
            return self._block_wise_self_att(query, key, value, mask)
        elif self.att_type == 'sliding_att':
            if self.stage == 'encoder':
                return self._sliding_window_self_att(query, key, value, mask)
            return self._sliding_window_self_att_cross(query, key, value, mask)

    def _differential_attention(self, q, k, padding_mask):
        """Return positive-path attention minus lambda-weighted negative attention."""
        q_pos, q_neg = torch.chunk(q, 2, dim=2)
        k_pos, k_neg = torch.chunk(k, 2, dim=2)

        scale = math.sqrt(self.att_dim)
        positive_logits = torch.einsum('nbci,nbcj->nbij', q_pos, k_pos) / scale
        negative_logits = torch.einsum('nbci,nbcj->nbij', q_neg, k_neg) / scale

        positive_attention = self.softmax(
            positive_logits + torch.log(padding_mask + 1e-6)
        )
        negative_attention = self.softmax(
            negative_logits + torch.log(padding_mask + 1e-6)
        )

        lambda_factor = (
            torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
            - torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))
            + self.lambda_init
        )
        return (positive_attention - lambda_factor * negative_attention) * padding_mask

    def _sliding_window_self_att(self, q, k, v, mask):
        QB, QE, QS = q.size()
        _, _, KS = k.size()

        nb = QS // self.dilaion
        if QS % self.dilaion != 0:
            pad = self.dilaion - QS % self.dilaion
            q = F.pad(q, pad=(0, pad), mode='constant', value=0)
            k = F.pad(k, pad=(0, pad), mode='constant', value=0)
            v = F.pad(v, pad=(0, pad), mode='constant', value=0)
            nb += 1

        padding_mask = torch.cat([
            torch.ones((QB, 1, QS), device=q.device, dtype=q.dtype) * mask[:, 0:1, :],
            torch.zeros((QB, 1, self.dilaion * nb - QS), device=q.device, dtype=q.dtype)
        ], dim=-1)

        q = q.reshape(QB, QE, nb, self.dilaion).permute(0, 2, 1, 3)
        k = F.pad(k, pad=(self.dilaion // 2, self.dilaion // 2), mode='constant', value=0)
        v = F.pad(v, pad=(self.dilaion // 2, self.dilaion // 2), mode='constant', value=0)
        padding_mask = F.pad(
            padding_mask, pad=(self.dilaion // 2, self.dilaion // 2),
            mode='constant', value=0
        )

        k = torch.cat([
            k[:, :, i * self.dilaion:(i + 1) * self.dilaion + self.dilaion].unsqueeze(1)
            for i in range(nb)
        ], dim=1)
        v = torch.cat([
            v[:, :, i * self.dilaion:(i + 1) * self.dilaion + self.dilaion].unsqueeze(1)
            for i in range(nb)
        ], dim=1)
        padding_mask = torch.cat([
            padding_mask[:, :, i * self.dilaion:(i + 1) * self.dilaion + self.dilaion].unsqueeze(1)
            for i in range(nb)
        ], dim=1)

        window_mask = torch.zeros(
            (1, self.dilaion, 2 * self.dilaion), device=q.device, dtype=q.dtype
        )
        for i in range(self.dilaion):
            window_mask[:, i, i:i + self.dilaion] = 1

        final_mask = window_mask.unsqueeze(1).repeat(QB, nb, 1, 1) * padding_mask
        attention = self._differential_attention(q, k, final_mask)
        output = torch.einsum('nbck,nbqk->nbcq', v, attention)

        bb, cc, _, _ = output.shape
        output = einops.rearrange(output, 'b c h w -> (b c) h w')
        output = self.conv_out(F.gelu(output))
        output = einops.rearrange(output, '(b c) h w -> b c h w', b=bb, c=cc)
        output = output.reshape(QB, nb, -1, self.dilaion).permute(0, 2, 1, 3)
        output = output.reshape(QB, -1, nb * self.dilaion)[:, :, :QS]
        return output * mask[:, 0:1, :]

    def _sliding_window_self_att_cross(self, q, k, v, mask):
        QB, QE, QS = q.size()
        _, _, KS = k.size()

        Q_dilaion = self.dilaion
        KV_dilaion = self.dilaion * self.downrate

        nb = QS // Q_dilaion
        if QS % Q_dilaion != 0:
            q = F.pad(q, pad=(0, Q_dilaion - QS % Q_dilaion), mode='constant', value=0)
            nb += 1
        if KS % KV_dilaion != 0:
            pad = KV_dilaion - KS % KV_dilaion
            k = F.pad(k, pad=(0, pad), mode='constant', value=0)
            v = F.pad(v, pad=(0, pad), mode='constant', value=0)

        padding_mask = torch.cat([
            torch.ones((QB, 1, QS), device=q.device, dtype=q.dtype) * mask[:, 0:1, :],
            torch.zeros((QB, 1, Q_dilaion * nb - QS), device=q.device, dtype=q.dtype)
        ], dim=-1)

        q = q.reshape(QB, QE, nb, Q_dilaion).permute(0, 2, 1, 3)
        k = F.pad(k, pad=(KV_dilaion // 2, KV_dilaion // 2), mode='constant', value=0)
        v = F.pad(v, pad=(KV_dilaion // 2, KV_dilaion // 2), mode='constant', value=0)
        padding_mask = F.pad(
            padding_mask, pad=(Q_dilaion // 2, Q_dilaion // 2),
            mode='constant', value=0
        )

        k = torch.cat([
            k[:, :, i * KV_dilaion:(i + 1) * KV_dilaion + KV_dilaion].unsqueeze(1)
            for i in range(nb)
        ], dim=1)
        v = torch.cat([
            v[:, :, i * KV_dilaion:(i + 1) * KV_dilaion + KV_dilaion].unsqueeze(1)
            for i in range(nb)
        ], dim=1)
        padding_mask = torch.cat([
            padding_mask[:, :, i * Q_dilaion:(i + 1) * Q_dilaion].unsqueeze(1)
            for i in range(nb)
        ], dim=1).permute(0, 1, 3, 2).contiguous()

        window_mask = torch.zeros(
            (1, Q_dilaion, 2 * KV_dilaion), device=q.device, dtype=q.dtype
        )
        for i in range(Q_dilaion):
            window_mask[:, i, i:i + KV_dilaion] = 1

        final_mask = window_mask.unsqueeze(1).repeat(QB, nb, 1, 1) * padding_mask
        attention = self._differential_attention(q, k, final_mask)
        output = torch.einsum('nbck,nbqk->nbcq', v, attention)

        bb, cc, _, _ = output.shape
        output = einops.rearrange(output, 'b c h w -> (b c) h w')
        output = self.conv_out(F.gelu(output))
        output = einops.rearrange(output, '(b c) h w -> b c h w', b=bb, c=cc)
        output = output.reshape(QB, nb, -1, Q_dilaion).permute(0, 2, 1, 3)
        output = output.reshape(QB, -1, nb * Q_dilaion)[:, :, :QS]
        return output * mask[:, 0:1, :]


class ConvFeedForward(nn.Module):
    def __init__(self, A, in_channels, out_channels, dilation):
        super(ConvFeedForward, self).__init__()
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, 3)

        self.edge_importance = nn.Parameter(torch.ones(A.size()))



    def _reset_parameters(self):
        constant_(self.layer[0].bias, 0.)

    def forward(self, x, A):
        out, A = self.gcn(x,A * self.edge_importance) #gcn


        return out, A



class ConvTemporalGraphical(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 t_kernel_size=1,
                 t_stride=1,
                 t_padding=0,
                 t_dilation=1,
                 bias=True):
        super().__init__()

        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * kernel_size,
            kernel_size=(t_kernel_size, 1),
            padding=(t_padding, 0),
            stride=(t_stride, 1),
            dilation=(t_dilation, 1),
            bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc//self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))

        return x.contiguous(), A


class ConvTemporalGraphical1(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 node_types,
                 t_kernel_size=1,
                 t_stride=1,
                 t_padding=0,
                 t_dilation=1,
                 bias=True):
        super().__init__()

        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * kernel_size,
            kernel_size=(t_kernel_size, 1),
            padding=(t_padding, 0),
            stride=(t_stride, 1),
            dilation=(t_dilation, 1),
            bias=bias)
        self.conv1 = nn.Conv2d(in_channels, 5 * out_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, 5 * out_channels, 1)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.node_types = node_types
        self.num_semantic=5
    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x1, x2 = None, None
        tmp_x = x
        x1 = self.conv1(tmp_x).reshape(n, 5, self.out_channels, t, v)
        x2 = self.conv2(tmp_x).reshape(n, 5, self.out_channels, t, v)
        x1 = x1.mean(dim=-2, keepdim=True)
        x2 = x2.mean(dim=-2, keepdim=True)
        node_type = self.node_type.to(x.device)
        semantic_masks = []
        for i in range(self.num_semantic):
            mask = (node_type == i)
            semantic_masks.append(mask)

        graph_list = []
        for i in range(self.num_semantic):
            mask = semantic_masks[i]
            # semantic nodes
            x1_sem = x1[:, i, :, :, mask]  # (N,C,T,Vs)
            # semantic mean
            x1_sem = x1_sem.mean(-1, keepdim=True)  # (N,C,T,1)

            # rest nodes
            x2_all = x2[:, i]  # (N,C,T,V)

            # one-vs-rest
            diff = x1_sem.unsqueeze(-1) - x2_all.unsqueeze(-2)

            # shape
            # (N,C,T,1,V)

            graph_list.append(diff)
        x = x.view(n, self.kernel_size, kc//self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))

        return x.contiguous(), A