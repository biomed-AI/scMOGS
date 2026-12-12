"""Heterogeneous graph attention with bidirectional regulatory context."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import glorot, uniform
from torch_geometric.utils import softmax as Softmax
import math
from .bridge import BridgeUpdate
from .checkpoint import remap_legacy_state_dict

class GeneralConv(nn.Module):
    def __init__(self, conv_name, in_hid, out_hid, num_types, num_relations, n_heads, dropout, use_norm=True,
                 bridge_bottleneck=32, bridge_seed=20261103):
        super(GeneralConv, self).__init__()
        self.conv_name = conv_name
        self.attention_logits = None
        if self.conv_name == 'hgt':
            self.base_conv = HGTConv(in_hid, out_hid, num_types, num_relations, n_heads, dropout, use_norm,
                                     bridge_bottleneck=bridge_bottleneck,
                                     bridge_seed=bridge_seed)
        else:
            raise ValueError('scMOGS uses the hgt convolution')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(remap_legacy_state_dict(state_dict), strict=strict, assign=assign)

    def forward(self, node_states, node_type, edge_index, edge_type, bridge=None):
        if self.conv_name == 'hgt':
            a = self.base_conv(node_states, node_type, edge_index, edge_type, bridge=bridge)
            self.attention_logits = self.base_conv.attention_logits
            return a

class HGTConv(MessagePassing):
    def __init__(self, in_dim, out_dim, num_types, num_relations, n_heads, dropout=0.2, use_norm=True, distribution='uniform',
                 bridge_bottleneck=32, bridge_seed=20261103, **kwargs):
        super(HGTConv, self).__init__(node_dim=0, aggr='add', **kwargs)

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_types = num_types
        self.num_relations = num_relations
        self.total_rel = num_types * num_relations * num_types
        self.n_heads = n_heads
        self.d_k = out_dim // n_heads
        self.sqrt_dk = math.sqrt(self.d_k)
        self.use_norm = use_norm
        self.distribution = distribution
        self.attention_weights = None
        self.attention_logits = None
        self.res = None

        self.key_projections = nn.ModuleList()
        self.query_projections = nn.ModuleList()
        self.value_projections = nn.ModuleList()
        self.output_projections = nn.ModuleList()
        self.type_norms = nn.ModuleList()

        for t in range(num_types):
            self.key_projections.append(nn.Linear(in_dim, out_dim))
            self.query_projections.append(nn.Linear(in_dim, out_dim))
            self.value_projections.append(nn.Linear(in_dim, out_dim))
            self.output_projections.append(nn.Linear(out_dim, out_dim))
            if use_norm:
                self.type_norms.append(nn.LayerNorm(out_dim))

        self.relation_attention_scale = nn.Parameter(torch.ones(num_relations, self.n_heads))
        self.relation_key_transforms = nn.Parameter(torch.Tensor(num_relations, n_heads, self.d_k, self.d_k))
        self.relation_value_transforms = nn.Parameter(torch.Tensor(num_relations, n_heads, self.d_k, self.d_k))
        self.residual_logits           = nn.Parameter(torch.ones(num_types))
        self.drop           = nn.Dropout(dropout)

        glorot(self.relation_key_transforms)
        glorot(self.relation_value_transforms)
        if in_dim != out_dim or out_dim % n_heads:
            raise ValueError('Hidden dimensions must match and be divisible by n_heads')
        self.bridge_update = BridgeUpdate(in_dim, n_heads, bridge_bottleneck, seed=bridge_seed)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(remap_legacy_state_dict(state_dict), strict=strict, assign=assign)

    def _initialize_weights(self):
        for m in self.modules():
            print(m)
            if isinstance(m, nn.Linear):
                if self.distribution == 'uniform':
                    torch.nn.init.xavier_uniform_(m.weight, gain=1)
                if self.distribution == 'normal':
                    torch.nn.init.xavier_normal_(m.weight, gain=1)

    def forward(self, node_inp, node_type, edge_index, edge_type, bridge=None):
        if bridge is None:
            raise ValueError('A gene–peak context is required for each subgraph')
        kv, delta = self.bridge_update(node_inp, node_type, bridge)
        return self.propagate(edge_index, node_inp=node_inp, node_type=node_type,
                              node_kv=kv, node_delta=delta, edge_type=edge_type)

    def message(self, edge_index_i, node_inp_i, node_inp_j, node_type_i, node_type_j,
                node_kv_j, node_delta_j, edge_type):
        '''
            j: source, i: target; <j, i>
        '''
        data_size = edge_index_i.size(0)

        self.attention_logits = node_inp_i.new_zeros((data_size, self.n_heads))
        res_msg = node_inp_i.new_zeros((data_size, self.n_heads, self.d_k))

        for source_type in range(self.num_types):
            sb = (node_type_j == int(source_type))
            k_linear = self.key_projections[source_type]
            v_linear = self.value_projections[source_type]
            for target_type in range(self.num_types):
                tb = (node_type_i == int(target_type)) & sb
                q_linear = self.query_projections[target_type]
                for relation_type in range(self.num_relations):
                    idx = (edge_type == int(relation_type)) & tb
                    if idx.sum() == 0:
                        continue

                    target_node_vec = node_inp_i[idx]
                    source_node_vec = node_inp_j[idx]
                    bridge_relation = (target_type == 0 and
                                       ((source_type == 1 and relation_type == 0) or
                                        (source_type == 2 and relation_type == 2)))
                    if bridge_relation:
                        source_node_vec = node_kv_j[idx]

                    q_mat = q_linear(target_node_vec).view(-1, self.n_heads, self.d_k)
                    k_mat = k_linear(source_node_vec).view(-1, self.n_heads, self.d_k)
                    k_mat = torch.bmm(k_mat.transpose(1, 0), self.relation_key_transforms[relation_type]).transpose(1, 0)
                    self.attention_logits[idx] = (q_mat * k_mat).sum(dim=-1) * self.relation_attention_scale[relation_type] / self.sqrt_dk
                    if bridge_relation:
                        self.attention_logits[idx] = self.attention_logits[idx] + self.bridge_update.logits(
                            0 if source_type == 1 else 1, target_node_vec, node_delta_j[idx])

                    v_mat = v_linear(source_node_vec).view(-1, self.n_heads, self.d_k)
                    res_msg[idx] = torch.bmm(v_mat.transpose(1, 0), self.relation_value_transforms[relation_type]).transpose(1, 0)

        self.attention_weights = Softmax(self.attention_logits, edge_index_i)
        res = res_msg * self.attention_weights.view(-1, self.n_heads, 1)

        return res.view(-1, self.out_dim)

    def update(self, aggr_out, node_inp, node_type):
        aggr_out = F.gelu(aggr_out)
        res = node_inp.new_zeros((aggr_out.size(0), self.out_dim))
        for target_type in range(self.num_types):
            idx = (node_type == int(target_type))
            if idx.sum() == 0:
                continue
            trans_out = self.drop(self.output_projections[target_type](aggr_out[idx]))

            alpha = torch.sigmoid(self.residual_logits[target_type])
            if self.use_norm:
                res[idx] = self.type_norms[target_type](trans_out * alpha + node_inp[idx] * (1 - alpha))
            else:
                res[idx] = trans_out * alpha + node_inp[idx] * (1 - alpha)
        self.res = res
        return res

    def __repr__(self):
        return '{}(in_dim={}, out_dim={}, num_types={}, num_types={})'.format(
            self.__class__.__name__, self.in_dim, self.out_dim,
            self.num_types, self.num_relations)
