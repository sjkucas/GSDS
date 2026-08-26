from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import copy
import math
import numpy as np
import torch.fft
from torch.nn.init import constant_
from .tcn import SingleStageTCN, TemporalSelectiveAggregationAttention, Curvature, mstcn
from .SP import MultiScale_GraphConv, unit_gcn, GCN_Block, ConvFeedForward

import torch.nn.functional as F
from libs.tools import segment_video_labels, gen_label, generate_segment_features, create_logits, generate_freq_features, generate_freq_features1
from .snippet import SniAttModule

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

class TemporalOrthogonalInteraction(nn.Module):
    def __init__(self, channels, num_vectors=8, dropout=0.0):
        super().__init__()
        self.basis = nn.Parameter(torch.empty(num_vectors, channels))
        nn.init.orthogonal_(self.basis)

        self.output = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Dropout(dropout),
        )
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x):
        # x: (N, C, T) -> 每个时间步为一个 token
        tokens = x.transpose(1, 2)                 # (N, T, C)
        basis = F.normalize(self.basis, dim=-1)     # (M, C)

        # HiOD Eq. (2): token 与每个正交向量的点积
        coefficients = tokens @ basis.transpose(0, 1)  # (N, T, M)
        interaction = coefficients @ basis             # (N, T, C)

        # 只返回增量，残差在 OrthoModule.forward 外部完成
        return (self.gamma * self.output(interaction)).transpose(1, 2)

    def orthogonality_loss(self):
        basis = F.normalize(self.basis, dim=-1)
        gram = basis @ basis.transpose(0, 1)
        identity = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        return F.mse_loss(gram, identity)

class OrthogonalVectorInteraction(nn.Module):
    """Project joint tokens onto a learnable, approximately orthogonal basis.

    ``x`` is a batch of segment-level joint features with shape ``(B, C, V)``.
    The M basis vectors live in channel space, so they can be shared by every
    joint and every temporal segment. Coefficients are the token-basis dot
    products in HiOD Eq. (2), while orthogonality uses a penalty instead of QR.
    """

    def __init__(self, channels, num_vectors=8, dropout=0.0):
        super().__init__()
        if not 0 < num_vectors <= channels:
            raise ValueError("num_vectors must be in [1, channels].")

        self.basis = nn.Parameter(torch.empty(num_vectors, channels))
        nn.init.orthogonal_(self.basis)
        self.output = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Dropout(dropout),
        )
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x):
        # (B, C, V) -> (B, V, C): each joint is a token in one segment.
        tokens = x.transpose(1, 2)
        basis = F.normalize(self.basis, dim=-1)
        # HiOD Eq. (2): w_i = x . b_i^T / ||b_i||^2. Since ``basis`` is
        # L2-normalized, the denominator is one. Do not use softmax: signed
        # coefficients preserve an orthogonal projection rather than a mixture.
        coefficients = tokens @ basis.transpose(0, 1)             # (B, V, M)
        interaction = coefficients @ basis                         # (B, V, C)
        return (tokens + self.gamma * self.output(interaction)).transpose(1, 2)

    def orthogonality_loss(self):
        """Mean-square penalty for B B^T = I; add this to the training loss."""
        basis = F.normalize(self.basis, dim=-1)
        gram = basis @ basis.transpose(0, 1)
        target = torch.eye(gram.size(0), dtype=gram.dtype, device=gram.device)
        return F.mse_loss(gram, target)

class OrthoModule(nn.Module):
    def __init__(self, dilation, in_channels, out_channels, joint_num, segment_num,
                 num_ortho_vectors=16):
        super(OrthoModule, self).__init__()

        self.GCN_layer = unit_gcn(in_channels, in_channels)

        self.convForReshapeV = self.conv_1x1 = nn.Conv1d(out_channels * segment_num, out_channels, 1)

        # Replaces the former segment-internal joint self-attention.  Each
        # joint exchanges information with M shared orthogonal vectors.
        self.spatial_ortho = OrthogonalVectorInteraction(
            out_channels, num_vectors=num_ortho_vectors, dropout=0.0)

        self.TCN_layer = nn.Sequential( nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(dilation, 0), dilation=(dilation, 1)),
                                    nn.GELU(), nn.BatchNorm2d(in_channels, track_running_stats=False)
                                    )

        self.convForReshapeT = self.conv_1x1 = nn.Conv1d(out_channels * joint_num, out_channels, 1)
        self.instance_norm = nn.BatchNorm1d(in_channels)
        self.instance_norm2d = nn.BatchNorm2d(in_channels)
        self.temporal_ortho = TemporalOrthogonalInteraction(
            channels=out_channels,
            num_vectors=16,  # M，可尝试 4/8/16
            dropout=0.0,
        )
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout()
        self.joint_num =joint_num
        self.alpha = 1.0
        self.segment_num = segment_num

        self.feed_forward1 = ConvFeedForward_withoutGCN(joint_num, in_channels * 2, out_channels)
        self.feed_forward2 = ConvFeedForward_withoutGCN(joint_num, in_channels * 2, out_channels)
        self.instance_norm2d2 = nn.BatchNorm2d(64)

    def forward(self, x, mask, A):
        gcn_out, _ = self.GCN_layer(x, A)

        N, C, T, V = gcn_out.size()  # N：batch C: channel T:temporal V:joint
        out = F.avg_pool2d(gcn_out, kernel_size=(T // self.segment_num, 1))
        out = out.permute(0, 2, 1, 3).contiguous().view(N * self.segment_num, C, V)  # （N*64，C，V）
        out = self.spatial_ortho(out)
        out = out.view(N, self.segment_num, C, V).permute(0, 2, 1, 3).contiguous()  # （N*64，C，V）

        out = nn.functional.interpolate(out, size=(T, V), mode='bilinear')
        out = torch.concat((gcn_out, out), dim=1)
        out = self.feed_forward1(out)

        tcn_out = self.TCN_layer(x)
        out1 = tcn_out.permute(0, 1, 3, 2).contiguous()  # （N,C,V,T）
        out1 = out1.view(N, V * C, T)
        out1 = self.convForReshapeT(out1)
        out1 = out1 + self.alpha * self.temporal_ortho(self.instance_norm(out1))
        out1 = self.conv_1x1(out1)
        out1 = self.dropout(out1)
        out1 = out1.unsqueeze(-1).expand(-1, -1, -1, self.joint_num)
        out1 = self.instance_norm2d(out1)
        out1 = torch.concat((tcn_out, out1), dim=1)
        out1 = self.feed_forward2(out1)
        out = x + out + out1
        out = self.instance_norm2d2(out)
        return out * (mask[:, 0:1, :].unsqueeze(-1))

    def orthogonality_loss(self):
        return (
                self.spatial_ortho.orthogonality_loss()
                + self.temporal_ortho.orthogonality_loss()
        )


def exponential_descrease(idx_decoder, p=3):
    return math.exp(-p*idx_decoder)

class Linear_Attention(nn.Module):
    def __init__(self,
                 in_channel,
                 n_features,
                 out_channel,
                 n_heads=4,
                 drop_out=0.05
                 ):
        super().__init__()
        self.n_heads = n_heads

        self.query_projection = nn.Linear(in_channel, n_features)
        self.key_projection = nn.Linear(in_channel, n_features)
        self.value_projection = nn.Linear(in_channel, n_features)
        self.out_projection = nn.Linear(n_features, out_channel) #64-64
        self.dropout = nn.Dropout(drop_out) #0.05 dropout

    def elu(self, x):
        return torch.sigmoid(x)
        # return torch.nn.functional.elu(x) + 1

    def forward(self, queries, keys, values, mask=None):

        B, L, _ = queries.shape
        _, S, _ = keys.shape
        queries = self.query_projection(queries).view(B, L, self.n_heads, -1)
        keys = self.key_projection(keys).view(B, S, self.n_heads, -1)
        values = self.value_projection(values).view(B, S, self.n_heads, -1)

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2) #（n,head,t,c）

        queries = self.elu(queries)
        keys = self.elu(keys)
        KV = torch.einsum('...sd,...se->...de', keys, values) # （n,head,t,c）,（n,head,t,c）->(n,head,c,c)
        Z = 1.0 / torch.einsum('...sd,...d->...s',queries, keys.sum(dim=-2)+1e-6) #（n,head,t,c）,（n,head,c） ->(n,head,t)

        x = torch.einsum('...de,...sd,...s->...se', KV, queries, Z).transpose(1, 2) #(n,head,c,c),(n,head,t,c),(n,head,t)->(n,head,t,c)

        x = x.reshape(B, L, -1) #（n,t,c）
        x = self.out_projection(x)
        x = self.dropout(x) #0.05 dropout
        if mask is not None:
            return x * mask[:, 0, :, None]
        else: return x

class FFT_conv_filter(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(FFT_conv_filter, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.conv1x1_mag = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.conv1x1_mag2 = nn.Conv1d(in_channels, out_channels, kernel_size=1)

        self.batchnorm = nn.BatchNorm1d(in_channels)
        self.relu = nn.ReLU()

    def forward(self, x, mask):
        N, C, T = x.shape

        x_fft = torch.fft.rfft(x, dim=2)

        x_fft_real = x_fft.real
        x_fft_imag = x_fft.imag

        x_fft_real_imag = torch.cat([x_fft_real, x_fft_imag], dim=0)
        x_fft_real_imag = self.conv1x1_mag(x_fft_real_imag)
        x_fft_real_imag = self.conv1x1_mag2(x_fft_real_imag)

        x_fft_real, x_fft_imag = torch.chunk(x_fft_real_imag, 2, dim=0)

        out_fft = torch.complex(x_fft_real,x_fft_imag)

        out_ifft = torch.fft.irfft(out_fft, dim=2, n=T)
        out_ifft = out_ifft + x

        return out_ifft * mask


class CustomProcessing(nn.Module):
    def __init__(self, V):
        super(CustomProcessing, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d((64, V))
        self.linear1 = nn.Linear(V, 4)  # (N, C, T, V) -> (N, C, T, 4)
        self.linear2 = nn.Linear(64, 4)  # (N, C, T, 4) -> (N, C, 4, 4)
        self.linear3 = nn.Linear(16, 4)  # (N, C, 16) -> (N, C, 4)

    def forward(self, x):
        x = self.pool(x)
        x = self.linear1(x)  # (N, C, T, V) -> (N, C, T, 4)
        x = self.linear2(x.transpose(2, 3))
        x = x.transpose(2, 3)  #  (N, C, 4, 4)
        x = x.flatten(2)  #  (N, C, 16)
        x = self.linear3(x)  # (N, C, 16) -> (N, C, 4)
        x = x.permute(2, 0, 1)
        return x


class FFT_filter(nn.Module):
    def __init__(self, in_channels, out_channels, filter_size=64, joint_num=17):
        super(FFT_filter, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.choose_filter = CustomProcessing(joint_num)

        # LARA joint layout: upper body (1--8), trunk (0, 9, 10), lower body (11--18).
        # upper_joints = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
        # trunk_joints = torch.tensor([0, 9, 10])
        # lower_joints = torch.tensor([11, 12, 13, 14, 15, 16, 17, 18])
        # if joint_num != 19:
        #     raise ValueError("Regional FFT_filter currently uses the 19-joint LARA layout.")

        # PKU-view / PKU-subject：Kinect v2，25 个关节
        # 上肢：颈部、头部、左右手臂及手指
        # 躯干：SpineBase、SpineMid、SpineShoulder
        # 下肢：左右腿

        if joint_num != 25:
            raise ValueError("Regional FFT_filter currently uses the 25-joint PKU layout.")

        upper_joints = torch.tensor([
            2, 3,  # Neck, Head
            4, 5, 6, 7, 21, 22,  # Left shoulder/arm/hand/fingers
            8, 9, 10, 11, 23, 24  # Right shoulder/arm/hand/fingers
        ])

        trunk_joints = torch.tensor([
            0, 1, 20  # SpineBase, SpineMid, SpineShoulder
        ])

        lower_joints = torch.tensor([
            12, 13, 14, 15,  # Left hip, knee, ankle, foot
            16, 17, 18, 19  # Right hip, knee, ankle, foot
        ])


        self.register_buffer("upper_joints", upper_joints)
        self.register_buffer("trunk_joints", trunk_joints)
        self.register_buffer("lower_joints", lower_joints)

        self.Gfilter1 = nn.Parameter(torch.ones(1, 1, 64, len(upper_joints)))
        self.Gfilter2 = nn.Parameter(torch.ones(1, 1, 64, len(trunk_joints)))
        self.Gfilter3 = nn.Parameter(torch.ones(1, 1, 64, len(lower_joints)))
        self.Gfilter4 = nn.Parameter(torch.ones(1, 1, 64, joint_num))

        self.scale = nn.Parameter(torch.zeros(4, 1, 64, 1, 1))


    def forward(self, x, mask):
        N, C, T, V = x.shape

        x_fft = torch.fft.rfft(x, dim=2)

        N, C, T1, V  = x_fft.shape

        routeing = torch.abs(x)
        routeing = self.choose_filter(routeing)
        scale_dy = routeing.unsqueeze(-1).unsqueeze(-1)

        scale_dy = scale_dy.softmax(dim=0)

        # Each local filter is applied only to its corresponding body part.
        def apply_regional_filter(gfilter, joints):
            local_filter = F.interpolate(gfilter, size=(T1, joints.numel()), mode="nearest")
            local_fft = x_fft[:, :, :, joints] * local_filter
            out_fft = x_fft.clone()
            out_fft[:, :, :, joints] = local_fft
            return out_fft

        out_fft1 = apply_regional_filter(self.Gfilter1, self.upper_joints)
        out_ifft1 = torch.fft.irfft(out_fft1, dim=2, n=T)

        out_fft2 = apply_regional_filter(self.Gfilter2, self.trunk_joints)
        out_ifft2 = torch.fft.irfft(out_fft2, dim=2, n=T)

        out_fft3 = apply_regional_filter(self.Gfilter3, self.lower_joints)
        out_ifft3 = torch.fft.irfft(out_fft3, dim=2, n=T)

        expanded_filter4 = F.interpolate(self.Gfilter4, size=(T1,V), mode="nearest")
        out_fft4 = x_fft * expanded_filter4
        out_ifft4 = torch.fft.irfft(out_fft4, dim=2, n=T)

        scale_pa = self.scale.softmax(dim=0)

        out_ifft_dy = out_ifft1 * scale_dy[0] + out_ifft2 * scale_dy[1] + out_ifft3 * scale_dy[2] + out_ifft4 * scale_dy[3]
        out_ifft_pa = out_ifft1 * scale_pa[0] + out_ifft2 * scale_pa[1] + out_ifft3 * scale_pa[2] + out_ifft4 * scale_pa[3]

        out_ifft = (out_ifft_dy + out_ifft_pa) / 2

        out_ifft = (out_ifft + x)/2

        return out_ifft * mask.unsqueeze(dim=-1)


class WaveletAttentionDecoupling(nn.Module):
    """Haar wavelet enhancement along the temporal axis."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden_channels = max(channels // reduction, 1)
        self.salient_attention = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, 1, 1, bias=False),
            nn.Sigmoid()
        )
        self.subtle_attention = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, 1, 1, bias=False),
            nn.Sigmoid()
        )
        self.tcn1 = nn.Conv1d(
            in_channels=2,
            out_channels=1,
            kernel_size=7,
            padding=3
        )
        self.tcn2 = nn.Conv1d(
            in_channels=2,
            out_channels=1,
            kernel_size=7,
            padding=3
        )
        self.att_layer1 = Linear_Attention(channels, channels, channels)
        self.att_layer2 = Linear_Attention(channels, channels, channels)
    def haar_decompose(self, x):
        _, _, T, _ = x.shape
        if T % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1), mode='replicate')

        x_even = x[:, :, 0::2, :]
        x_odd = x[:, :, 1::2, :]
        x_salient = (x_even + x_odd) * 0.5
        x_subtle = (x_even - x_odd) * 0.5
        return x_salient, x_subtle, T

    def haar_reconstruct(self, x_salient, x_subtle, out_t):
        x_even = x_salient + x_subtle
        x_odd = x_salient - x_subtle
        x = torch.stack((x_even, x_odd), dim=3).flatten(2, 3)
        return x[:, :, :out_t, :]

    def forward(self, x, mask):
        x_salient, x_subtle, out_t = self.haar_decompose(x)
        B, C, T, V = x_salient.shape

        x_salient = x_salient.permute(0, 1, 3, 2).reshape(B, C * V, T)
        x_subtle = x_subtle.permute(0, 1, 3, 2).reshape(B, C * V, T)
        avg_salient = x_salient.mean(dim=1, keepdim=True)
        max_salient = x_salient.max(dim=1, keepdim=True).values
        pool_salient = torch.cat([avg_salient, max_salient], dim=1)
        attention_salient = torch.sigmoid(self.tcn1(pool_salient))
        x_salient1 = x_salient * attention_salient

        x_salient_q = x_salient * self.salient_attention(x_salient1)
        x_salient_k = x_salient * self.salient_attention(x_salient1)
        x_salient = self.att_layer1(x_salient_q.transpose(1, 2), x_salient_k.transpose(1, 2),
                                    x_salient.transpose(1, 2)).transpose(1, 2) + x_salient1 + x_salient
        x_salient = x_salient.reshape(B, C, V, T).permute(0, 1, 3, 2)

        avg_subtle = x_subtle.mean(dim=1, keepdim=True)
        max_subtle = x_subtle.max(dim=1, keepdim=True).values
        pool_subtle = torch.cat([avg_subtle, max_subtle], dim=1)
        attention_subtle = torch.sigmoid(self.tcn2(pool_subtle))
        x_subtle1 = x_subtle * attention_subtle

        x_subtle_q = x_subtle * self.subtle_attention(x_subtle1)
        x_subtle_k = x_subtle * self.subtle_attention(x_subtle1)
        x_subtle = self.att_layer2(x_subtle_q.transpose(1, 2), x_subtle_k.transpose(1, 2),
                                   x_subtle.transpose(1, 2)).transpose(1, 2) + x_subtle1 + x_subtle
        x_subtle = x_subtle.reshape(B, C, V, T).permute(0, 1, 3, 2)
        x_wavelet = self.haar_reconstruct(x_salient, x_subtle, out_t)
        return x_wavelet * mask.unsqueeze(dim=-1), x_subtle



class AttModule(nn.Module):
    def __init__(self, dilation, in_channel, out_channel, stage, alpha):
        super(AttModule, self).__init__()
        self.stage = stage
        self.alpha = alpha

        self.feed_forward = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, 3, padding=dilation, dilation=dilation),
            nn.ReLU()
            )
        self.instance_norm = nn.InstanceNorm1d(out_channel, track_running_stats=False)
        self.att_layer = Linear_Attention(out_channel, out_channel, out_channel)
        #=================
        self.TCN_layer1 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1, dilation=1),
            nn.GELU(), nn.BatchNorm1d(64, track_running_stats=False)
        )
        self.TCN_layer2 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2),
            nn.GELU(), nn.BatchNorm1d(64, track_running_stats=False)
        )
        self.TCN_layer3 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=4),
            nn.GELU(), nn.BatchNorm1d(64, track_running_stats=False)
        )
        self.TCN_layer4 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=8, dilation=8),
            nn.GELU(), nn.BatchNorm1d(64, track_running_stats=False)
        )
        #========================
        self.conv_out = nn.Conv1d(out_channel, out_channel, 1)
        self.dropout = nn.Dropout()

    def forward(self, x, f, mask, isup=False):
        out = self.feed_forward(x) #一个时间卷积
        if self.stage == 'encoder':
            if isup:
                q = self.instance_norm(out).permute(0, 2, 1)
                out = self.alpha * self.att_layer(q, q, q, mask).permute(0, 2, 1) + out
            #=================
            else:
                q = self.instance_norm(out).permute(0, 2, 1)
                feature_1 = self.TCN_layer1(q.permute(0, 2, 1))
                feature_2 = self.TCN_layer2(q.permute(0, 2, 1))
                feature_3 = self.TCN_layer3(q.permute(0, 2, 1))
                feature_4 = self.TCN_layer4(q.permute(0, 2, 1))
                feature = (feature_1 + feature_2 + feature_3 + feature_4) / 4.0
                out = 0.5 * feature + out + 0.5 * self.att_layer(q, q, q, mask).permute(0, 2, 1)
            #=================
        else:
            assert f is not None
            q = self.instance_norm(out).permute(0, 2, 1)
            f = f.permute(0, 2, 1)
            out = self.alpha * self.att_layer(q, q, f, mask).permute(0, 2, 1) + out #linear transformer

        out = self.conv_out(out)
        out = self.dropout(out)

        return (x + out) * mask

class SFI(nn.Module):
    def __init__(self, in_channel, n_features):
        super().__init__()
        self.conv_s = nn.Conv1d(in_channel, n_features, 1) #19->64
        self.softmax = nn.Softmax(dim=-1)
        self.ff = nn.Sequential(nn.Linear(n_features, n_features),
                                nn.GELU(),
                                nn.Dropout(0.3),
                                nn.Linear(n_features, n_features)) #64—>64
        self.conv_fusion = nn.Conv1d(2 * n_features, n_features, 1)

    def forward(self, feature_s, feature_t, mask): #feature_s for（n,t,v) feature_t for (n,t,c)
        n, c, t, v = feature_s.shape
        feature_s = feature_s.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)  # (n,8,t,v) -->(n,v*8,t)
        feature_s = self.conv_s(feature_s) #(n,v,t)->(n,c,t)
        feature_cross = self.conv_fusion(torch.cat([feature_t, feature_s], dim=1))
        feature_cross = feature_cross.permute(0, 2, 1) #(n,t,c）
        feature_cross = self.ff(feature_cross).permute(0, 2, 1) + feature_t

        return feature_cross * mask

class STI(nn.Module):
    def __init__(self, node, in_channel, n_features, out_channel, num_layers, SFI_layer, channel_masking_rate=0.3, alpha=1):
        super().__init__()
        self.SFI_layer = SFI_layer #（1,2,3,4,5,6,7,8,9）
        num_SFI_layers = len(SFI_layer)
        self.channel_masking_rate = channel_masking_rate
        self.dropout = nn.Dropout2d(p=channel_masking_rate) #0.3 dropout

        self.conv_in = nn.Conv2d(in_channel, (num_SFI_layers + 1) * 8, kernel_size=1)  # 64->80
        self.conv_t = nn.Conv1d(node * 8, n_features, 1)
        self.SFI_layers = nn.ModuleList(
            [SFI(node * 8, n_features) for i in range(num_SFI_layers)])
        self.layers = nn.ModuleList(
            [AttModule(2 ** i, n_features, n_features, 'encoder', alpha) for i in
                range(num_layers)]) #10层扩张注意力
        self.fft_layers = nn.ModuleList(
            [FFT_conv_filter(n_features, n_features) for i in range(num_layers)])


        self.max_pool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)


        self.conv_out = nn.Conv1d(n_features, out_channel, 1)
        self.conv_out_lower = nn.ModuleList([
            nn.Conv1d(n_features, out_channel, 1)
            for _ in range(3)
        ])

    def forward(self, x, mask):
        if self.channel_masking_rate > 0:
            x = self.dropout(x) #0.3

        x = self.conv_in(x) #c=64->80

        feature_s, feature_t = torch.split(x, (len(self.SFI_layers)*8, 8), dim=1) #（n,80,t,v）->(n,72,t,v)+(n,8,t,v)

        N, C, T ,V = feature_t.shape
        feature_t = feature_t.permute(0, 3, 1, 2).contiguous().view(N, V*C, T) #(n,8,t,v) -->(n,v*8,t)
        feature_st = self.conv_t(feature_t) #(n,v,t)->(n,64,t)

        count = 0
        for index, (layer, fft_layer) in enumerate(zip(self.layers, self.fft_layers)):
            if index in self.SFI_layer:
                feature_st = self.SFI_layers[count](feature_s[:, count * 8:(count + 1) * 8, :], feature_st, mask)
                count += 1
            feature_st = layer(feature_st, None, mask)
            feature_st = fft_layer(feature_st, mask)

        feature_st = self.conv_out(feature_st)
        return feature_st * mask


class Decoder(nn.Module):
    def __init__(self, in_channel, n_features, out_channel, num_layers, alpha=1):
        super().__init__()

        self.conv_in = nn.Conv1d(in_channel, n_features, 1)
        self.layers = nn.ModuleList(
            [AttModule(2 ** i, n_features, n_features, 'decoder', alpha) for i in
             range(num_layers)])
        self.conv_out = nn.Conv1d(n_features, out_channel, 1)

    def forward(self, x, fencoder, mask):
        feature = self.conv_in(x)
        for layer in self.layers:
            feature = layer(feature, fencoder, mask)
        out = self.conv_out(feature)

        return out, feature



class Model(nn.Module):
    """
    this model predicts both frame-level classes and boundaries.
    Args:
        in_channel:
        n_feature: 64
        n_classes: the number of action classes
        n_layers: 10
    """

    def __init__(
        self,
        in_channel: int,
        n_features: int,
        n_classes: int,
        n_stages: int,
        n_layers: int,
        n_refine_layers: int,
        n_stages_asb: Optional[int] = None,
        n_stages_brb: Optional[int] = None,
        SFI_layer: Optional[int] = None,
        dataset: str = None,
        A=None,
        **kwargs: Any
    ) -> None:

        if not isinstance(n_stages_asb, int):
            n_stages_asb = n_stages

        if not isinstance(n_stages_brb, int):
            n_stages_brb = n_stages

        super().__init__()


        self.in_channel = in_channel
        if dataset == "LARA":
            node = 19
        elif dataset == "TCG-15":
            node = 17
        else:
            node = 25

        self.dataset = dataset
        self.logit_scale = nn.Parameter(torch.ones(2) * np.log(1 / 0.07))  # 2.6593

        self.SP = MultiScale_GraphConv(13, in_channel, n_features, dataset)   #multi-scale
        self.tcn = mstcn(n_features, n_features, num_joints=node)
        self.STI = STI(node, n_features, n_features, n_features, n_layers, SFI_layer)
        self.A = A.unsqueeze(0).repeat(3, 1, 1)
        self.snippet_atten1 = SniAttModule(64, n_features, n_features, 2, 2, 'sliding_att', 'encoder', 1, node,
                                       64, self.A)
        # self.snippet_atten2 = SniAttModule(32, n_features, n_features, 2, 2, 'sliding_att', 'encoder', 1, node,
        #                                    32, self.A)
        # self.snippet_atten3 = SniAttModule(128, n_features, n_features, 2, 2, 'sliding_att', 'encoder', 1, node,
        #                                    128, self.A)


        self.fft_filter = FFT_filter(n_features, n_features, joint_num=node)
        self.wavelet_filter = WaveletAttentionDecoupling(n_features * node)
        self.gcn1 = unit_gcn(32, 32)
        self.gcn2 = GCN_Block(64, 64, 1, residual=False)

        if dataset == "TCG-15":
            self.conv_freq = nn.Conv2d(n_features, 64, 1)

        self.conv_cls = nn.Conv1d(n_features, n_classes, 1) #cls head
        self.conv_bound = nn.Conv1d(n_features, 1, 1) #boundary head
        self.conv_feature = nn.Conv1d(n_features, 768, 1)  # feature head

        # action segmentation branch
        asb = [
            copy.deepcopy(Decoder(n_classes, n_features, n_classes, n_refine_layers, alpha=exponential_descrease(s))) for s in range(n_stages_asb - 1)
        ]
        conv_asb_feature = [nn.Conv1d(n_features, 768, 1) for s in range(n_stages_asb - 1)]
        # boundary regression branch
        brb = [
            SingleStageTCN(1, n_features, 1, n_refine_layers) for _ in range(n_stages_brb - 1)
        ]
        self.asb = nn.ModuleList(asb)
        self.brb = nn.ModuleList(brb)
        self.conv_asb_feature = nn.ModuleList(conv_asb_feature)

        self.activation_asb = nn.Softmax(dim=1)
        self.activation_brb = nn.Sigmoid()


    def forward(self, x: torch.Tensor, mask: torch.Tensor, joint_graph, t_segment=None, dataset=None) -> Tuple[torch.Tensor, torch.Tensor]:


        x = self.SP(x, joint_graph) * mask.unsqueeze(3) # （n,c,t,v） spatial modeling
        x = self.tcn(x) * mask.unsqueeze(3)
        x = self.snippet_atten1(x, None, mask)
        # x2 = self.snippet_atten2(x, None, mask)
        # x3 = self.snippet_atten3(x, None, mask)
        # x = (x + x2 + x3) / 3.0

        x_fft = self.fft_filter(x, mask) # frequency modeling
        x_wavelet, x_subtle = self.wavelet_filter(x, mask)
        x = x_fft + x_wavelet

        if self.dataset == "TCG-15":
            freq_feature = self.conv_freq(x_fft)
        else:
            freq_feature = x_fft

        #=======================
        if self.training:
            new_freq_feature_list = []
            freq_feature_list = generate_freq_features(freq_feature, t_segment, 'cuda', dataset, isproto=True)
            for freq_feature_item in freq_feature_list:
                freq_feature_item = freq_feature_item.mean(dim=1).permute(0, 2, 1).unsqueeze(2)
                freq_feature_item, _= self.gcn1(freq_feature_item, joint_graph.unsqueeze(0))
                freq_feature_item = freq_feature_item.squeeze(2).flatten(1)
                new_freq_feature_list.append(freq_feature_item)
            new_freq_feature = torch.cat(new_freq_feature_list, dim=0)
            new_wave_feature_list = []
            wave_feature_list = generate_freq_features1(x_subtle, t_segment, 'cuda', dataset, isproto=True)
            for wave_feature_item in wave_feature_list:
                wave_feature_item = wave_feature_item.permute(0, 1, 3, 2)
                wave_feature_item, _ = self.gcn2(wave_feature_item, joint_graph.unsqueeze(0))
                wave_feature_item = wave_feature_item.mean(dim=1).flatten(1)
                new_wave_feature_list.append(wave_feature_item)
            new_wave_feature = torch.cat(new_wave_feature_list, dim=0)

        #=======================
        feature = self.STI(x, mask)  # temporal modeling
        # feature, decoder_features, decoder_mask = self.STI(x, mask) #temporal modeling

        out_cls = self.conv_cls(feature) #cls
        out_bound = self.conv_bound(feature) #boundary
        out_feature = self.conv_feature(feature)  # feature


        if self.training:
            outputs_cls = [out_cls]
            outputs_bound = [out_bound]
            outputs_feature = [out_feature]

            for as_stage, conv_stage in zip(self.asb, self.conv_asb_feature):
                out_cls, feature = as_stage(self.activation_asb(out_cls) * mask, feature * mask, mask)
                out_feature = conv_stage(feature)
                outputs_cls.append(out_cls)
                outputs_feature.append(out_feature)

            for br_stage in self.brb:
                out_bound = br_stage(self.activation_brb(out_bound), mask)
                outputs_bound.append(out_bound)


            return (outputs_cls, outputs_bound, outputs_feature, freq_feature, self.logit_scale, new_freq_feature, new_wave_feature)
        else:
            for as_stage in self.asb:
                out_cls, feature = as_stage(self.activation_asb(out_cls)* mask, feature* mask, mask)

            for br_stage in self.brb:
                out_bound = br_stage(self.activation_brb(out_bound), mask)

            return (out_cls, out_bound)

