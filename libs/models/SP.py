import torch
import torch.nn as nn
import numpy as np
from libs.models.tcn import mstcn, unit_tcn
from .graph.graph import Graph
from .graph.tools import k_adjacency, normalize_adjacency_matrix, get_adjacency_matrix
from torch.nn.init import constant_

class MultiScale_GraphConv(nn.Module):
    def __init__(self,
                 num_scales,  # 13
                 in_channels,
                 out_channels,
                 dataset,
                 disentangled_agg=True,
                 use_mask=True,
                 dropout=0,
                 activation='relu'):
        super().__init__()

        self.graph = Graph(labeling_mode='spatial', layout=dataset)  # get graph
        neighbor = self.graph.neighbor  # in and out
        self.num_scales = num_scales  # 13-hop

        if dataset == 'LARA':
            A_binary = get_adjacency_matrix(neighbor, 19)
        elif dataset == 'TCG-15':
            A_binary = get_adjacency_matrix(neighbor, 17)
        else:
            A_binary = get_adjacency_matrix(neighbor, 25)

        if disentangled_agg:  # 13-HOP
            A_powers = [k_adjacency(A_binary, k, with_self=True) for k in range(num_scales)]  # 13（V，V）
            A_powers = np.concatenate([normalize_adjacency_matrix(g) for g in A_powers])  # （13×V，V）
        else:
            A_powers = [A_binary + np.eye(len(A_binary)) for k in range(num_scales)]
            A_powers = [normalize_adjacency_matrix(g) for g in A_powers]
            A_powers = [np.linalg.matrix_power(g, k) for k, g in enumerate(A_powers)]
            A_powers = np.concatenate(A_powers)

        self.A_powers = torch.Tensor(A_powers)
        self.A_binary = torch.Tensor(A_binary)
        self.use_mask = use_mask
        if use_mask:
            # NOTE: the inclusion of residual mask appears to slow down training noticeably
            self.A_res = nn.init.uniform_(nn.Parameter(torch.Tensor(self.A_powers.shape)), -1e-6, 1e-6)

        self.mlp = MLP(in_channels * num_scales, [out_channels], dropout=dropout, activation=activation)

        self.CTRGCN = CTRGC(out_channels, out_channels)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, joint_graph):
        x = x.transpose(2, 3)  # n,c,v,t->n,c,t,v
        N, C, T, V = x.shape
        self.A_powers = self.A_powers.to(x.device)  # (13*v,v)
        self.A_binary = self.A_binary.to(x.device)  # (v,v)
        A = self.A_powers.to(x.dtype)
        if self.use_mask:
            A = A + self.A_res.to(x.dtype)  # add B

        support = torch.einsum('vu,nctu->nctv', A, x)  # （n,c,t,13*v）
        support = support.view(N, C, T, self.num_scales, V)  # （n,c,t,13,v）
        support = support.permute(0, 3, 1, 2, 4).contiguous().view(N, self.num_scales * C, T, V)  ##（n,13*c,t,v）
        x = self.mlp(support)  # （n,c,t,v）

        out = self.CTRGCN(x, joint_graph, self.A_binary, self.alpha, self.beta)
        out = self.bn(out)
        out = out + x
        out = self.relu(out)

        return out


class CTRGC(nn.Module):
    def __init__(self, in_channels, out_channels, rel_reduction=8, mid_reduction=1):
        super(CTRGC, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels != 64:
            self.rel_channels = 8
            self.mid_channels = 16
        else:
            self.rel_channels = in_channels // rel_reduction
            self.mid_channels = in_channels // mid_reduction
        self.conv1 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)
        self.conv4 = nn.Conv2d(self.rel_channels, self.out_channels, kernel_size=1)
        self.tanh = nn.Tanh()
        # self.soft = nn.Softmax(dim = -2)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x, joint_graph, A=None, alpha=1, beta=1):
        x1, x2, x3 = self.conv1(x), self.conv2(x), self.conv3(x)

        # temporal
        xt = self.tanh(x1.mean(1).unsqueeze(-1) - x2.mean(1).unsqueeze(-2))  # N,T,V,V
        xt = xt * beta + joint_graph.unsqueeze(0).unsqueeze(0)
        # xt = xt * beta + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0)  # N,T,V,V
        xt = torch.einsum('ntuv,nctv->nctu', xt, x3)

        xc = self.tanh(x1.mean(-2).unsqueeze(-1) - x2.mean(-2).unsqueeze(-2))  # N,C,V,V
        xc = self.conv4(xc) * alpha + joint_graph.unsqueeze(0).unsqueeze(0)
        # xc = self.conv4(xc) * alpha + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0)  # N,C,V,V
        xc = torch.einsum('ncuv,nctv->nctu', xc, x3)

        return xt + xc


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, activation='relu', dropout=0):
        super().__init__()
        channels = [in_channels] + out_channels #[12*13,64]
        self.layers = nn.ModuleList()
        for i in range(1, len(channels)):
            if dropout > 0.001:
                self.layers.append(nn.Dropout(p=dropout))
            self.layers.append(nn.Conv2d(channels[i-1], channels[i], kernel_size=1))
            self.layers.append(nn.BatchNorm2d(channels[i]))
            self.layers.append(activation_factory(activation)) #relu

    def forward(self, x):
        # Input shape: (N,C,T,V)
        for layer in self.layers:
            x = layer(x) #CONV+batchnorm+relu
        return x

def activation_factory(name, inplace=True):
    if name == 'relu':
        return nn.ReLU(inplace=inplace)
    elif name == 'leakyrelu':
        return nn.LeakyReLU(0.2, inplace=inplace)
    elif name == 'tanh':
        return nn.Tanh()
    elif name == 'linear' or name is None:
        return nn.Identity()
    else:
        raise ValueError('Not supported activation:', name)


EPS = 1e-4


class unit_gcn(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 ratio=0.125,
                 intra_act='softmax',
                 inter_act='tanh',
                 norm='BN',
                 act='ReLU'):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        num_subsets = 1
        self.num_subsets = num_subsets
        self.ratio = ratio
        mid_channels = int(ratio * out_channels)
        self.mid_channels = mid_channels

        self.norm_cfg = norm if isinstance(norm, dict) else dict(type=norm)
        self.act_cfg = act if isinstance(act, dict) else dict(type=act)
        self.act = nn.ReLU()
        self.intra_act = intra_act
        self.inter_act = inter_act


        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels * num_subsets, 1),
            nn.BatchNorm2d(mid_channels * num_subsets), self.act)
        self.post = nn.Conv2d(mid_channels * num_subsets, out_channels, 1)

        self.tanh = nn.Tanh()
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(-2)
        self.alpha = nn.Parameter(torch.zeros(self.num_subsets))
        self.beta = nn.Parameter(torch.zeros(self.num_subsets))
        self.conv1 = nn.Conv2d(in_channels, mid_channels * num_subsets, 1)
        self.conv2 = nn.Conv2d(in_channels, mid_channels * num_subsets, 1)

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels))
        else:
            self.down = lambda x: x
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, A=None):
        """Defines the computation performed at every call."""

        n, c, t, v = x.shape
        res = self.down(x)
        # K V V
        A = A.clone()

        A = A[None, :, None, None]

        """
        ***********************************
        *** Motion Topology Enhancement ***
        ***********************************
        """
        # The shape of pre_x is N, K, C, T, V
        pre_x = self.pre(x).reshape(n, self.num_subsets, self.mid_channels, t, v)
        x1, x2 = None, None
        # N C T V
        tmp_x = x
        # N K C T V
        x1 = self.conv1(tmp_x).reshape(n, self.num_subsets, self.mid_channels, -1, v)
        x2 = self.conv2(tmp_x).reshape(n, self.num_subsets, self.mid_channels, -1, v)
        # N K C 1 V
        x1 = x1.mean(dim=-2, keepdim=True)
        x2 = x2.mean(dim=-2, keepdim=True)
        graph_list = []
        # N K C 1 V V = N K C 1 V 1 - N K C 1 1 V
        diff = x1.unsqueeze(-1) - x2.unsqueeze(-2)
        # N K C 1 V V
        inter_graph = getattr(self, self.inter_act)(diff)
        inter_graph = inter_graph * self.alpha[0]
        # N K C 1 V V = N K C 1 V V + 1 K 1 1 V V
        A = inter_graph + A
        graph_list.append(inter_graph)
        # N K C 1 V * N K C 1 V = N K 1 1 V V
        intra_graph = torch.einsum('nkctv,nkctw->nktvw', x1, x2)[:, :, None]
        # N K 1 1 V V
        intra_graph = getattr(self, self.intra_act)(intra_graph)
        intra_graph = intra_graph * self.beta[0]
        # N K C 1 V V = N K 1 1 V V + N K C 1 V V
        A = intra_graph + A
        graph_list.append(intra_graph)
        A = A.squeeze(3)
        # N K C T V = N K C T V * N K C V V
        x = torch.einsum('nkctv,nkcvw->nkctw', pre_x, A).contiguous()
        # N K C T V -> N K*C T V
        x = x.reshape(n, -1, t, v)
        x = self.post(x)
        """
        ***********************************
        ***********************************
        ***********************************
        """

        get_gcl_graph = graph_list[0] + graph_list[1]
        # N K C 1 V V -> N K C V V
        get_gcl_graph = get_gcl_graph.squeeze(3)
        # N K C V V -> N K*C V V
        get_gcl_graph = get_gcl_graph.reshape(n, -1, v, v)

        return self.act(self.bn(x) + res), get_gcl_graph



class GCN_Block(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1, residual=True, **kwargs):
        super().__init__()
        common_args = ['act', 'norm', 'g1x1']
        for arg in common_args:
            if arg in kwargs:
                value = kwargs.pop(arg)
                kwargs['tcn_' + arg] = value
                kwargs['gcn_' + arg] = value
        gcn_kwargs = {k[4:]: v for k, v in kwargs.items() if k[:4] == 'gcn_'}
        tcn_kwargs = {k[4:]: v for k, v in kwargs.items() if k[:4] == 'tcn_'}
        kwargs = {k: v for k, v in kwargs.items() if k[1:4] != 'cn_'}
        assert len(kwargs) == 0

        self.gcn = unit_gcn(in_channels, out_channels, **gcn_kwargs)
        self.tcn = mstcn(out_channels, out_channels, stride=stride, **tcn_kwargs)
        self.relu = nn.ReLU()

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x, A=None):
        """Defines the computation performed at every call."""
        res = self.residual(x)
        x, gcl_graph = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x), gcl_graph

# The based unit of graph convolutional networks. ST-GCN: https://github.com/yysijie/st-gcn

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

class ConvFeedForward(nn.Module):
    def __init__(self, A, in_channels, out_channels):
        super(ConvFeedForward, self).__init__()
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, 3)

        self.edge_importance = nn.Parameter(torch.ones(A.size()))

    def _reset_parameters(self):
        constant_(self.layer[0].bias, 0.)

    def forward(self, x, A):
        out, A = self.gcn(x,A * self.edge_importance) #gcn


        return out, A