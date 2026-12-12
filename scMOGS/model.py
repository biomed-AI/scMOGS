"""scMOGS heterogeneous encoder, training objectives and two-stage interface."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import GeneralConv
from .checkpoint import remap_legacy_state_dict
class HGNN(nn.Module):
    def __init__(self, in_dim, n_hid, num_types, num_relations, n_heads, n_layers, dropout=0.2, conv_name='hgt',
                 prev_norm=True, last_norm=True, bridge_bottleneck=32,
                 bridge_seed=20261103):
        super(HGNN, self).__init__()
        self.graph_layers = nn.ModuleList()
        self.num_types = num_types
        self.in_dim = in_dim
        self.n_hid = n_hid
        self.type_projections = nn.ModuleList()
        self.drop = nn.Dropout(dropout)
        self.input_encoders = nn.ModuleList()

        # Initialize MLP weight matrices
        for ti in range(num_types):
            self.input_encoders.append(nn.Linear(in_dim[ti], 256))

        for t in range(num_types):
            self.type_projections.append(nn.Linear(256, n_hid))

        # Initialize graph convolution layers
        for l in range(n_layers - 1):
            self.graph_layers.append(
                GeneralConv(conv_name, n_hid, n_hid, num_types, num_relations, n_heads, dropout, use_norm=prev_norm,
                            bridge_bottleneck=bridge_bottleneck, bridge_seed=bridge_seed+l))
        self.graph_layers.append(
            GeneralConv(conv_name, n_hid, n_hid, num_types, num_relations, n_heads, dropout, use_norm=last_norm,
                        bridge_bottleneck=bridge_bottleneck, bridge_seed=bridge_seed+n_layers-1))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(remap_legacy_state_dict(state_dict), strict=strict, assign=assign)

    def encode(self, x, t_id):
        h1 = F.relu(self.input_encoders[t_id](x))
        return h1

    def forward(self, node_feature, node_type, edge_index, edge_type, bridge=None):
        node_embedding = []
        for t_id in range(self.num_types):
            node_embedding += list(self.encode(node_feature[t_id], t_id))

        node_embedding = torch.stack(node_embedding) 

        res = node_embedding.new_zeros((node_embedding.size(0), self.n_hid))
        # Process each node type
        for t_id in range(self.num_types):
            idx = (node_type == int(t_id))
            if idx.sum() == 0:
                continue
            # Update result matrix
            res[idx] = torch.tanh(self.type_projections[t_id](node_embedding[idx]))

        # Apply dropout to the result matrix
        node_states = self.drop(res) 
        del res

        for gc in self.graph_layers:
            node_states = gc(node_states, node_type, edge_index, edge_type, bridge=bridge)
        return node_states 


def cluster_loss(x,target,smoothing=.1):
    lp=F.log_softmax(x,dim=-1)
    return ((1-smoothing)*(-lp.gather(1,target[:,None]).squeeze())+smoothing*(-lp.mean(-1))).mean()


def regulatory_target(rna,atac,prior,cells):
    """Correct gene-major (g*n_peak+p) ordering without a gene*peak*cell tensor."""
    ng,npk=prior.shape; coords=prior.tocoo()
    target=cells.new_zeros((ng*npk,cells.shape[1]))
    if coords.nnz:
        gi=torch.as_tensor(coords.row,dtype=torch.long,device=cells.device);pi=torch.as_tensor(coords.col,dtype=torch.long,device=cells.device)
        weight=torch.as_tensor(coords.data,dtype=cells.dtype,device=cells.device)
        obs=torch.log1p(rna[gi])*torch.log1p(atac[pi])*weight[:,None]
        target=target.index_add(0,gi*npk+pi,(obs@cells)/10000.)
    return target


def regulatory_loss(decoder,g,p,c,rna,atac,prior):
    # Algebraically identical to decoder(cat([g.repeat_interleave(P),p.repeat(G)]))
    layer=decoder[0]; h=g.shape[1]
    logits=F.relu((g@layer.weight[:,:h].T)[:,None,:]+(p@layer.weight[:,h:].T)[None,:,:]+layer.bias).reshape(-1,h)
    target=regulatory_target(rna,atac,prior,c)
    return F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(target,dim=-1),reduction='mean')


class MultimodalFeatureEncoder(nn.Module):
    """HGNN encoder with node-type-specific reconstruction projections."""
    def __init__(self, in_dim, hidden_dim=104, num_heads=8, num_layers=3,
                 projection_dim=64, dropout=0.3):
        super().__init__()
        if hidden_dim < 1 or num_heads < 1 or hidden_dim % num_heads:
            raise ValueError('hidden_dim must be positive and divisible by num_heads')
        if num_layers < 1 or projection_dim < 1:
            raise ValueError('num_layers and projection_dim must be positive')
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.backbone = HGNN(in_dim, hidden_dim, 3, 4, num_heads, num_layers,
                             dropout=dropout)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, projection_dim, bias=False)
                                   for _ in range(3)])

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(remap_legacy_state_dict(state_dict), strict=strict, assign=assign)

    def forward(self, features, types, edges, relations, bridge):
        h = self.backbone(features, types, edges, relations, bridge=bridge)
        states = [h[types == i] for i in range(3)]
        return states, [head(x) for head, x in zip(self.heads, states)]

    def train_model(self, data, **kwargs):
        """Train both stages and return the trainer, history and fitted model."""
        trainer = IntegratedOmicTrainer(self, **kwargs)
        trainer.train_model(data)
        return trainer


class IntegratedOmicTrainer:
    """Two-stage optimization with reconstruction, clustering and regulatory losses."""
    def __init__(self, gnn_backbone, device='cpu', lr_rate=0.0005, weight_decay=0.1,
                 label_smooth_rate=0.1, epochs_p1=100, epochs_p2=50, save_path=None):
        from pathlib import Path
        self.device = torch.device(device)
        self.gnn_extractor = gnn_backbone.to(self.device)
        hidden = gnn_backbone.hidden_dim
        self.interaction_decoder = nn.Sequential(nn.Linear(2*hidden, hidden), nn.ReLU()).to(self.device)
        self.lr_rate, self.weight_decay = lr_rate, weight_decay
        self.label_smoothing = label_smooth_rate
        self.phases = [epochs_p1, epochs_p2]
        self.save_path = Path(save_path) if save_path is not None else None
        self.history = []

    def train_model(self, data):
        import math
        import time
        import numpy as np
        import pandas as pd
        from .data import tensors
        start = time.monotonic()
        for phase, epochs in enumerate(self.phases, 1):
            # Reinitialize AdamW state at the start of each training stage.
            opt = torch.optim.AdamW(self.gnn_extractor.parameters(), lr=self.lr_rate,
                                    weight_decay=self.weight_decay)
            decopt = torch.optim.AdamW(self.interaction_decoder.parameters(), lr=0.01)
            for epoch in range(epochs):
                self.gnn_extractor.train()
                self.interaction_decoder.train()
                values = []
                for batch in data['batches']:
                    ci, gi, pi = [batch[key] for key in ['cell_index', 'gene_index', 'peak_index']]
                    raw, projected = self.gnn_extractor(*tensors(data, batch, self.device))
                    ec, eg, ep = raw
                    pc, pg, pp = projected
                    rt = torch.as_tensor(data['rz'][ci][:, gi].T, device=self.device)
                    at = torch.as_tensor(data['pz'][ci][:, pi].T, device=self.device)
                    scale = math.sqrt(self.gnn_extractor.projection_dim)
                    rl, al = F.mse_loss(pg @ pc.T / scale, rt), F.mse_loss(pp @ pc.T / scale, at)
                    lc = cluster_loss(ec, torch.as_tensor(data['labels'][ci], dtype=torch.long,
                                                         device=self.device), self.label_smoothing)
                    reg = ec.new_tensor(0.)
                    if phase == 2:
                        rr = torch.as_tensor(data['rx'][ci][:, gi].T.toarray(),
                                             dtype=torch.float32, device=self.device)
                        aa = torch.as_tensor(data['ax'][ci][:, pi].T.toarray(),
                                             dtype=torch.float32, device=self.device)
                        reg = regulatory_loss(self.interaction_decoder, eg, ep, ec, rr, aa,
                                              data['prior'][gi][:, pi])
                    loss = (rl + al)/2 + lc + reg
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite scMOGS training loss')
                    opt.zero_grad()
                    decopt.zero_grad()
                    loss.backward()
                    opt.step()
                    if phase == 2:
                        decopt.step()
                    values.append([float(x.detach().cpu()) for x in [loss, rl, al, lc, reg]])
                means = np.mean(values, axis=0)
                row = dict(phase=phase, epoch=epoch+1, global_epoch=len(self.history)+1,
                           **dict(zip(['loss', 'RNA_MSE', 'ATAC_MSE', 'cluster_loss', 'regulatory_loss'],
                                      map(float, means))), elapsed_seconds=time.monotonic()-start)
                self.history.append(row)
                if self.save_path is not None:
                    pd.DataFrame(self.history).to_csv(self.save_path/'training_history.csv', index=False)
                print('Stage %d epoch %d/%d: loss=%.6f (%.1fs)' %
                      (phase, epoch+1, epochs, row['loss'], row['elapsed_seconds']), flush=True)
        return self.gnn_extractor


def OmicTrainerPred(data, model, device='cpu'):
    """Export averaged projections in original input order using the training graphs."""
    import numpy as np
    from .data import tensors
    model.eval()
    device = torch.device(device)
    embeddings = [np.zeros((len(x), model.projection_dim), dtype=np.float32) for x in data['features']]
    labels = np.zeros(len(embeddings[0]), dtype=np.int64)
    with torch.no_grad():
        for batch in data['batches']:
            raw, projected = model(*tensors(data, batch, device))
            labels[batch['cell_index']] = raw[0].argmax(dim=1).cpu().numpy()
            for out, key, x in zip(embeddings, ['cell_index', 'gene_index', 'peak_index'], projected):
                out[batch[key]] += x.cpu().numpy()
    for x, counts in zip(embeddings, data['sampling_counts']):
        x /= np.maximum(counts[:, None], 1)
    return dict(pred_label=labels, cell_embedding=embeddings[0],
                gene_embedding=embeddings[1], peak_embedding=embeddings[2])
