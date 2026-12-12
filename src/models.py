#------------------------------------------------------------------------------#
# models.py -- the proposed layer-wise cross-modal fusion GNN and baselines.    #
#                                                                              #
# Model names (used on the command line):                                       #
#   fusion       proposed model: two streams, fused at EVERY layer (Fig. 7)     #
#   fusion-gate  same, with a learned gate instead of the average (ablation)    #
#   late         same two streams, fused only at the output (late fusion)       #
#   fusion-first / fusion-last  fused only before the first / the last layer   #
#   sage, gcn, gat   early fusion: one GNN on the concatenated features         #
#   gcn-sl, gat-sl   GCN / GAT with self-loops, as in their original papers     #
#   mmgcn, mgat  published late-fusion multimodal GNNs, ported from the         #
#                MM-Graph node-classification code (see MultimodalBaselineGNN)  #
# Author: Tayyab Ur Rehman Rathore                                              #
#------------------------------------------------------------------------------#
"""Model definitions."""
import dgl
import dgl.function as fn
import dgl.nn as dglnn
import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.dataloading import DataLoader, MultiLayerFullNeighborSampler
from dgl.nn.functional import edge_softmax

MODEL_NAMES = ("fusion", "fusion-gate", "late", "sage", "gcn", "gat", "mmgcn", "mgat",
               "mmgcn-noid", "mgat-noid", "fusion-id", "fusion-idl",
               "fusion-first", "fusion-last", "gcn-sl", "gat-sl",
               "fusion-xgate", "fusion-a25", "fusion-a50", "fusion-a75",
               "fusion-q10", "fusion-q25", "fusion-q50")
# How each stream receives the other modality (Dec 11, suggested by Prof. Akilan):
#   fusion-xgate   directional cross-modal gating: text gates how much image information
#                  it takes in, and image gates how much text it takes in (two gates,
#                  two different messages) instead of one shared fused vector
#   fusion-aXX     fusion strength: only XX% of the fused vector is injected
#                  (100% = fusion, 0% = late)
#   fusion-qXX     node-selective fusion: a learned score per node; only the top XX%
#                  of the nodes in each block receive the fused vector
# Fusion-position variants (where should the modalities meet?), identical architecture:
#   fusion        fused before EVERY layer      late          never (only at the output)
#   fusion-first  fused before the FIRST layer only
#   fusion-last   fused before the LAST layer only
# Self-loop variants: our graphs have no self-loops, so DGL's GraphConv / GATConv never
# see a node's own features (SAGEConv has a separate self weight). gcn-sl / gat-sl add a
# self-loop to every node inside each sampled block, as GCN and GAT are defined.
# Node-id embedding variants (a fairness control; see MultimodalBaselineGNN):
#   mmgcn / mgat            as published: a trained per-node embedding at every layer
#   mmgcn-noid / mgat-noid  the same models without it (architecture vs. architecture)
#   fusion-id               the proposed model WITH a per-node embedding, added once
#                           at the input, to measure how much of a gain comes from it
#   fusion-idl              the same embedding added again before EVERY layer, as
#                           MMGCN/MGAT do; one shared table, so no extra parameters


def _with_self_loops(block):
    """The same block with exactly one self-loop per destination node.

    In a DGL block the destination nodes are the first ``num_dst_nodes`` source
    nodes, so local edge (i, i) is the node's edge to itself.
    """
    src, dst = block.edges()
    keep = src != dst                                        # drop any existing self-loops
    loops = torch.arange(block.num_dst_nodes(), device=src.device)
    return dgl.create_block((torch.cat([src[keep], loops]), torch.cat([dst[keep], loops])),
                            num_src_nodes=block.num_src_nodes(), num_dst_nodes=block.num_dst_nodes(),
                            device=src.device)


def _full_neighbor_loader(g, device, batch_size: int):
    """Loader over ALL nodes with their full one-hop neighborhood.

    Used for layer-wise inference: each layer is computed for every node
    using all of its neighbors, without sampling.
    """
    sampler = MultiLayerFullNeighborSampler(1)
    nodes = torch.arange(g.num_nodes(), device=g.device)
    return DataLoader(g, nodes, sampler, device=device, batch_size=batch_size,
                      shuffle=False, drop_last=False, num_workers=0)


class LayerwiseFusionGNN(nn.Module):
    """Two-stream GNN with cross-modal fusion before every message-passing layer.

    Implements Eqs. (1)-(5) of the report:
      (1) each modality is projected to ``hidden_dim`` (inputs are already
          L2-normalized per modality in ``data.py``);
      (2) at layer l the fused vector f = phi(h_text, h_image) is computed;
      (3) f is added to each stream, and each stream aggregates its sampled
          neighbors with its own GraphSAGE layer, followed by
          LayerNorm -> ReLU -> Dropout;
      (5) after the last layer the two streams are concatenated and a linear
          classifier gives the class scores.

    With ``fusion="none"`` no information is exchanged during message passing,
    which gives the late-fusion variant with otherwise identical architecture.
    """

    def __init__(self, in_dim: int, text_dim: int, hidden_dim: int, num_classes: int,
                 num_layers: int = 3, dropout: float = 0.5, fusion: str = "mean",
                 use_layer_norm: bool = True, num_nodes: int = None, id_mode: str = None,
                 fuse_at: str = "all", alpha: float = 1.0, select_q: float = None):
        """Create the model.

        Args:
            in_dim: total feature width (text + image).
            text_dim: width of the text half; the image half is ``in_dim - text_dim``.
            hidden_dim: size d of every stream representation.
            num_classes: number of output classes.
            num_layers: number of message-passing layers L.
            dropout: dropout probability after each layer.
            fusion: ``"mean"`` (average of the streams), ``"gate"`` (learned
                per-dimension gate) or ``"none"`` (late fusion).
            use_layer_norm: apply LayerNorm after every layer.
            num_nodes: number of nodes, needed only with ``id_mode``.
            id_mode: ``None`` (no node-id embedding), ``"input"`` (one trained
                per-node embedding added to both streams after the projection,
                the ``fusion-id`` control) or ``"layer"`` (the same single
                embedding added to both streams before every layer, as in
                MMGCN/MGAT, the ``fusion-idl`` control).
            fuse_at: before which layers the streams are fused: ``"all"``,
                ``"first"`` or ``"last"`` (fusion-position study).
            alpha: fusion strength, the share of the fused vector that is injected.
            select_q: if set, only this share of the nodes in each block (those with
                the highest learned score) receive the fused vector.
        """
        super().__init__()
        assert fusion in ("mean", "gate", "none", "xgate")
        assert 0.0 <= alpha <= 1.0 and (select_q is None or 0.0 < select_q <= 1.0)
        self.alpha, self.select_q = alpha, select_q
        assert id_mode in (None, "input", "layer")
        assert fuse_at in ("all", "first", "last")
        self.fuse_at = fuse_at
        assert id_mode is None or num_nodes, "id_mode needs num_nodes"
        self.id_mode = id_mode
        self.id_emb = nn.Embedding(num_nodes, hidden_dim) if id_mode else None
        if self.id_emb is not None:
            nn.init.xavier_normal_(self.id_emb.weight)
        self.text_dim, self.fusion, self.num_layers = text_dim, fusion, num_layers
        self.hidden_dim, self.num_classes = hidden_dim, num_classes

        # Eq. (1): one projection per modality
        self.proj_txt = nn.Linear(text_dim, hidden_dim)
        self.proj_img = nn.Linear(in_dim - text_dim, hidden_dim)
        # Eq. (3): one GraphSAGE layer per stream and per layer
        self.sage_txt = nn.ModuleList(dglnn.SAGEConv(hidden_dim, hidden_dim, "mean") for _ in range(num_layers))
        self.sage_img = nn.ModuleList(dglnn.SAGEConv(hidden_dim, hidden_dim, "mean") for _ in range(num_layers))
        self.norm_txt = nn.ModuleList(
            nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity() for _ in range(num_layers))
        self.norm_img = nn.ModuleList(
            nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity() for _ in range(num_layers))
        # Eq. (2), gated variant: g = sigmoid(W [h_txt || h_img])
        if fusion == "gate":
            self.gates = nn.ModuleList(nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(num_layers))
        # directional cross-modal gating: a message and a gate per direction and layer
        if fusion == "xgate":
            lin = lambda i, o: nn.ModuleList(nn.Linear(i, o) for _ in range(num_layers))
            self.msg_img2txt, self.msg_txt2img = lin(hidden_dim, hidden_dim), lin(hidden_dim, hidden_dim)
            self.gate_txt, self.gate_img = lin(2 * hidden_dim, hidden_dim), lin(2 * hidden_dim, hidden_dim)
        # node-selective fusion: one learned score per node and layer
        if select_q is not None:
            self.node_score = nn.ModuleList(nn.Linear(2 * hidden_dim, 1) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        # Eq. (5): classifier on the concatenated final streams
        self.classifier = nn.Linear(2 * hidden_dim, num_classes)

    def fuse(self, layer: int, h_txt: torch.Tensor, h_img: torch.Tensor) -> torch.Tensor:
        """Eq. (2): the fused vector f of every node at one layer."""
        if self.fusion == "mean":
            return 0.5 * (h_txt + h_img)
        if self.fusion == "gate":
            g = torch.sigmoid(self.gates[layer](torch.cat([h_txt, h_img], dim=1)))
            return g * h_txt + (1.0 - g) * h_img
        return torch.zeros_like(h_txt)                        # "none": late fusion

    def messages(self, layer: int, h_txt: torch.Tensor, h_img: torch.Tensor):
        """What each stream receives from the other modality at one layer.

        Returns (to_txt, to_img). For mean and gate both streams receive the same
        fused vector; for xgate each direction has its own message and gate.
        Fusion strength and node selection are applied on top.
        """
        if self.fusion == "xgate":
            both = torch.cat([h_txt, h_img], dim=1)
            g_txt = torch.sigmoid(self.gate_txt[layer](both))                       # text decides
            g_img = torch.sigmoid(self.gate_img[layer](torch.cat([h_img, h_txt], dim=1)))
            to_txt = g_txt * self.msg_img2txt[layer](h_img)
            to_img = g_img * self.msg_txt2img[layer](h_txt)
        else:
            to_txt = to_img = self.fuse(layer, h_txt, h_img)
        if self.alpha != 1.0:
            to_txt, to_img = self.alpha * to_txt, self.alpha * to_img
        if self.select_q is not None:
            # hard top-q mask in the forward pass; the score learns through a
            # straight-through estimator (mask + s - s.detach())
            s = torch.sigmoid(self.node_score[layer](torch.cat([h_txt, h_img], dim=1))).squeeze(1)
            k = max(1, int(round(self.select_q * s.numel())))
            hard = torch.zeros_like(s)
            hard[torch.topk(s.detach(), k).indices] = 1.0
            m = (hard + s - s.detach()).unsqueeze(1)
            to_txt, to_img = m * to_txt, m * to_img
        return to_txt, to_img

    def layer(self, l: int, block, h_txt: torch.Tensor, h_img: torch.Tensor):
        """Eq. (3): one fusion + message-passing layer for both streams.

        Args:
            l: layer index.
            block: DGL block whose source nodes are the rows of the inputs.
            h_txt, h_img: stream representations of the block's source nodes.

        Returns:
            The updated representations of the block's destination nodes.
        """
        if self.id_mode == "layer":                           # fusion-idl: node ids before every layer
            idv = self.id_emb(block.srcdata[dgl.NID])
            h_txt, h_img = h_txt + idv, h_img + idv
        fused_here = (self.fuse_at == "all" or (self.fuse_at == "first" and l == 0)
                      or (self.fuse_at == "last" and l == self.num_layers - 1))
        if fused_here:
            to_txt, to_img = self.messages(l, h_txt, h_img)
        else:
            to_txt = to_img = torch.zeros_like(h_txt)
        out_txt = self.sage_txt[l](block, h_txt + to_txt)     # residual injection + aggregation
        out_img = self.sage_img[l](block, h_img + to_img)
        out_txt = self.dropout(F.relu(self.norm_txt[l](out_txt)))
        out_img = self.dropout(F.relu(self.norm_img[l](out_img)))
        return out_txt, out_img

    def forward(self, blocks, x: torch.Tensor) -> torch.Tensor:
        """Class scores of the target nodes of a sampled mini-batch.

        Args:
            blocks: L sampled message-flow blocks (from DGL's NeighborSampler).
            x: features of the source nodes of the first block.

        Returns:
            Class scores of the destination nodes of the last block.
        """
        x = x.float()                                         # features may be stored as fp16
        h_txt = self.proj_txt(x[:, :self.text_dim])           # Eq. (1)
        h_img = self.proj_img(x[:, self.text_dim:])
        if self.id_mode == "input":                           # fusion-id control only
            idv = self.id_emb(blocks[0].srcdata[dgl.NID])
            h_txt, h_img = h_txt + idv, h_img + idv
        for l, block in enumerate(blocks):
            h_txt, h_img = self.layer(l, block, h_txt, h_img)
        return self.classifier(torch.cat([h_txt, h_img], dim=1))   # Eq. (5)

    @torch.no_grad()
    def inference(self, g, device, batch_size: int) -> torch.Tensor:
        """Class scores of ALL nodes using full neighborhoods, one layer at a time.

        Used for evaluation: every node uses all of its neighbors (no sampling),
        and intermediate results are kept on the CPU to save GPU memory.
        """
        feat, n = g.ndata["feat"], g.num_nodes()
        h_txt = torch.empty(n, self.hidden_dim)
        h_img = torch.empty(n, self.hidden_dim)
        for s in range(0, n, 65536):                          # projection in chunks
            x = feat[s:s + 65536].to(device).float()
            t, i = self.proj_txt(x[:, :self.text_dim]), self.proj_img(x[:, self.text_dim:])
            if self.id_mode == "input":                       # node ids of this chunk are s .. s+len-1
                idv = self.id_emb(torch.arange(s, s + x.shape[0], device=device))
                t, i = t + idv, i + idv
            h_txt[s:s + 65536], h_img[s:s + 65536] = t.cpu(), i.cpu()
        loader = _full_neighbor_loader(g, device, batch_size)
        for l in range(self.num_layers):
            new_txt, new_img = torch.empty(n, self.hidden_dim), torch.empty(n, self.hidden_dim)
            t_dev, i_dev = h_txt.to(device), h_img.to(device)
            for input_nodes, output_nodes, blocks in loader:
                o_txt, o_img = self.layer(l, blocks[0], t_dev[input_nodes], i_dev[input_nodes])
                new_txt[output_nodes.cpu()] = o_txt.cpu()
                new_img[output_nodes.cpu()] = o_img.cpu()
            h_txt, h_img = new_txt, new_img
            del t_dev, i_dev
        scores = torch.empty(n, self.num_classes)
        for s in range(0, n, 65536):
            scores[s:s + 65536] = self.classifier(
                torch.cat([h_txt[s:s + 65536], h_img[s:s + 65536]], dim=1).to(device)).cpu()
        return scores


class EarlyFusionGNN(nn.Module):
    """Baseline: one GNN on the concatenated text + image features (early fusion).

    Supports GraphSAGE, GCN and GAT layers with the same depth, width,
    normalization and dropout as the proposed model.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, num_layers: int = 3,
                 dropout: float = 0.5, conv: str = "sage", use_layer_norm: bool = True, gat_heads: int = 4,
                 self_loops: bool = False):
        """Create the baseline.

        Args:
            in_dim: feature width (text + image, concatenated).
            hidden_dim: size of every hidden representation.
            num_classes: number of output classes.
            num_layers: number of message-passing layers.
            dropout: dropout probability after each layer.
            conv: ``"sage"``, ``"gcn"`` or ``"gat"``.
            use_layer_norm: apply LayerNorm after every layer.
            gat_heads: number of attention heads for GAT.
            self_loops: give every node a self-loop in each block (GCN / GAT as defined).
        """
        super().__init__()
        assert conv in ("sage", "gcn", "gat")
        self.self_loops = self_loops
        self.conv, self.num_layers, self.hidden_dim, self.num_classes = conv, num_layers, hidden_dim, num_classes
        dims = [in_dim] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList()
        for l in range(num_layers):
            if conv == "sage":
                self.convs.append(dglnn.SAGEConv(dims[l], dims[l + 1], "mean"))
            elif conv == "gcn":
                self.convs.append(dglnn.GraphConv(dims[l], dims[l + 1], norm="both", allow_zero_in_degree=True))
            else:   # GAT: heads are concatenated, so each head outputs hidden_dim / heads
                self.convs.append(dglnn.GATConv(dims[l], hidden_dim // gat_heads, num_heads=gat_heads,
                                                allow_zero_in_degree=True))
        self.norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity() for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def layer(self, l: int, block, h: torch.Tensor) -> torch.Tensor:
        """One message-passing layer followed by LayerNorm -> ReLU -> Dropout."""
        if self.self_loops:
            block = _with_self_loops(block)
        h = self.convs[l](block, h)
        if self.conv == "gat":
            h = h.flatten(1)                                  # concatenate the heads
        return self.dropout(F.relu(self.norms[l](h)))

    def forward(self, blocks, x: torch.Tensor) -> torch.Tensor:
        """Class scores of the target nodes of a sampled mini-batch."""
        h = x.float()
        for l, block in enumerate(blocks):
            h = self.layer(l, block, h)
        return self.classifier(h)

    @torch.no_grad()
    def inference(self, g, device, batch_size: int) -> torch.Tensor:
        """Class scores of ALL nodes using full neighborhoods, one layer at a time."""
        h, n = g.ndata["feat"], g.num_nodes()
        loader = _full_neighbor_loader(g, device, batch_size)
        for l in range(self.num_layers):
            out = torch.empty(n, self.hidden_dim)
            h_dev = h.to(device)
            for input_nodes, output_nodes, blocks in loader:
                out[output_nodes.cpu()] = self.layer(l, blocks[0], h_dev[input_nodes].float()).cpu()
            h = out
            del h_dev
        scores = torch.empty(n, self.num_classes)
        for s in range(0, n, 65536):
            scores[s:s + 65536] = self.classifier(h[s:s + 65536].to(device)).cpu()
        return scores


class MultimodalBaselineGNN(nn.Module):
    """MMGCN and MGAT for node classification, ported from the MM-Graph benchmark code.

    Both are late-fusion models: one GNN stream per modality, the two stream
    outputs averaged only at the end, then a 3-layer MLP head. Per layer l and
    modality m (MM-Graph's MMGCN/MGAT ``GCN``/``GNN`` modules):

        h      = LeakyReLU(conv_l(x))                      message passing
        x_hat  = LeakyReLU(W_l x) + id_embedding           self path + node id
        x_next = LeakyReLU(G_l h + x_hat)

    ``conv`` is a mean of linearly transformed neighbors (MMGCN), or a gated
    attention (MGAT): inner product <x_i, LeakyReLU(x_j)>, gated by
    sigmoid(deg_j^-1/2 * inner), softmax over each node's neighbors, summed,
    plus a bias, then L2-normalized. MMGCN reads out the last layer; MGAT
    concatenates all layers.

    Changes from the MM-Graph code, all needed to run it fairly in our pipeline:
      * the output size is the dataset's number of classes (hard-coded 12 there);
      * the node-id embedding is a trained ``nn.Embedding`` (MM-Graph's MMGCN
        created a plain tensor that was never trained; its MGAT already used
        ``nn.Embedding``);
      * MGAT's third layer has its own weights (MM-Graph reused layer 2's);
      * both modalities are projected to ``hidden_dim`` first (MM-Graph used
        256 for images and the raw width for MMGCN's text, which for 4096-wide
        LLM features would cost tens of millions of parameters);
      * text and image are split at ``text_dim``, not at half the width;
      * training uses our neighbor sampler, schedule and dropout, like every model.
    """

    def __init__(self, in_dim: int, text_dim: int, hidden_dim: int, num_classes: int, num_nodes: int,
                 degrees: torch.Tensor, num_layers: int = 3, dropout: float = 0.5, kind: str = "mmgcn",
                 use_id_embedding: bool = True):
        """Create the model.

        Args:
            in_dim: total feature width (text + image); ``text_dim``: width of the text part.
            hidden_dim: size d of every representation.
            num_classes: number of output classes.
            num_nodes: number of nodes (size of the node-id embedding).
            degrees: degree of every node in the full graph (MGAT's normalization).
            num_layers: number of message-passing layers.
            dropout: dropout probability after each layer.
            kind: ``"mmgcn"`` or ``"mgat"``.
            use_id_embedding: add a trained per-node embedding at every layer, as published.
        """
        super().__init__()
        assert kind in ("mmgcn", "mgat")
        self.kind, self.text_dim, self.num_layers = kind, text_dim, num_layers
        self.hidden_dim, self.num_classes = hidden_dim, num_classes
        d, L = hidden_dim, num_layers
        self.proj = nn.ModuleList([nn.Linear(text_dim, d), nn.Linear(in_dim - text_dim, d)])
        # per modality m and layer l: conv weight, self-path weight, combination weight
        self.conv_w = nn.ModuleList(nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(L)) for _ in range(2))
        self.self_w = nn.ModuleList(nn.ModuleList(nn.Linear(d, d) for _ in range(L)) for _ in range(2))
        self.comb_w = nn.ModuleList(nn.ModuleList(nn.Linear(d, d) for _ in range(L)) for _ in range(2))
        if kind == "mgat":
            self.att_bias = nn.ParameterList(nn.Parameter(torch.zeros(d)) for _ in range(2 * L))
        self.id_emb = nn.Embedding(num_nodes, d) if use_id_embedding else None
        if self.id_emb is not None:
            nn.init.xavier_normal_(self.id_emb.weight)
        self.register_buffer("deg", degrees.float().clamp(min=1))
        self.dropout = nn.Dropout(dropout)
        out_dim = d * L if kind == "mgat" else d
        self.head = nn.Sequential(nn.Linear(out_dim, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, num_classes))

    def inputs(self, x: torch.Tensor):
        """Project text and image to ``hidden_dim`` and L2-normalize them (tanh first for MGAT)."""
        out = []
        for m, part in enumerate((x[:, :self.text_dim], x[:, self.text_dim:])):
            z = self.proj[m](part)
            if self.kind == "mgat":
                z = torch.tanh(z)
            out.append(F.normalize(z, dim=1))
        return out

    def conv(self, m: int, l: int, block, h_src: torch.Tensor) -> torch.Tensor:
        """Message passing of modality ``m`` at layer ``l`` (MMGCN mean or MGAT gated attention)."""
        z = self.conv_w[m][l](h_src)
        with block.local_scope():
            block.srcdata["z"] = z
            if self.kind == "mmgcn":
                block.update_all(fn.copy_u("z", "msg"), fn.mean("msg", "h"))
                return block.dstdata["h"]
            block.dstdata["zd"] = z[:block.num_dst_nodes()]
            block.srcdata["dinv"] = self.deg[block.srcdata[dgl.NID]].pow(-0.5)
            block.apply_edges(lambda e: {"inner": (e.dst["zd"] * F.leaky_relu(e.src["z"])).sum(-1),
                                         "dinv": e.src["dinv"]})
            inner = block.edata["inner"]
            score = inner * torch.sigmoid(block.edata["dinv"] * inner)       # gate
            block.edata["a"] = edge_softmax(block, score).unsqueeze(1)       # attention over neighbors
            block.update_all(fn.u_mul_e("z", "a", "msg"), fn.sum("msg", "h"))
            return F.normalize(block.dstdata["h"] + self.att_bias[m * self.num_layers + l], dim=1)

    def layer(self, l: int, block, hs):
        """One layer for both modality streams; returns the destination nodes' representations."""
        n_dst = block.num_dst_nodes()
        idv = self.id_emb(block.dstdata[dgl.NID]) if self.id_emb is not None else 0.0
        out = []
        for m in (0, 1):
            h = F.leaky_relu(self.conv(m, l, block, hs[m]))
            x_hat = F.leaky_relu(self.self_w[m][l](hs[m][:n_dst])) + idv
            out.append(self.dropout(F.leaky_relu(self.comb_w[m][l](h) + x_hat)))
        return out

    def readout(self, per_layer, n: int) -> torch.Tensor:
        """Late fusion: average the two streams (MGAT: all layers concatenated), then the MLP head."""
        if self.kind == "mgat":
            t = torch.cat([o[0][:n] for o in per_layer], dim=1)
            i = torch.cat([o[1][:n] for o in per_layer], dim=1)
        else:
            t, i = per_layer[-1][0][:n], per_layer[-1][1][:n]
        return self.head((t + i) / 2)

    def forward(self, blocks, x: torch.Tensor) -> torch.Tensor:
        """Class scores of the target nodes of a sampled mini-batch."""
        hs, per_layer = self.inputs(x.float()), []
        for l, block in enumerate(blocks):
            hs = self.layer(l, block, hs)
            per_layer.append(hs)
        # the last block's destination nodes come first in every earlier layer's output
        return self.readout(per_layer, blocks[-1].num_dst_nodes())

    @torch.no_grad()
    def inference(self, g, device, batch_size: int) -> torch.Tensor:
        """Class scores of ALL nodes using full neighborhoods, one layer at a time."""
        feat, n, d = g.ndata["feat"], g.num_nodes(), self.hidden_dim
        hs = [torch.empty(n, d), torch.empty(n, d)]
        for s in range(0, n, 65536):
            parts = self.inputs(feat[s:s + 65536].to(device).float())
            hs[0][s:s + 65536], hs[1][s:s + 65536] = parts[0].cpu(), parts[1].cpu()
        loader = _full_neighbor_loader(g, device, batch_size)
        per_layer = []
        for l in range(self.num_layers):
            new = [torch.empty(n, d), torch.empty(n, d)]
            dev = [hs[0].to(device), hs[1].to(device)]
            for input_nodes, output_nodes, blocks in loader:
                o = self.layer(l, blocks[0], [dev[0][input_nodes], dev[1][input_nodes]])
                new[0][output_nodes.cpu()], new[1][output_nodes.cpu()] = o[0].cpu(), o[1].cpu()
            hs = new
            per_layer.append(new)
            del dev
        scores = torch.empty(n, self.num_classes)
        for s in range(0, n, 65536):
            chunk = [[o[0][s:s + 65536].to(device), o[1][s:s + 65536].to(device)] for o in per_layer]
            scores[s:s + 65536] = self.readout(chunk, chunk[0][0].shape[0]).cpu()
        return scores


def build_model(name: str, in_dim: int, text_dim: int, num_classes: int, cfg, graph=None) -> nn.Module:
    """Create a model by name with the shared settings from the configuration.

    Args:
        name: one of ``MODEL_NAMES``.
        in_dim: feature width; ``text_dim``: width of its text part.
        num_classes: number of output classes.
        cfg: :class:`src.config.Config`.
        graph: the dataset's graph; needed by ``mmgcn`` and ``mgat`` (node count
            for the id embedding, degrees for MGAT).
    """
    common = dict(hidden_dim=cfg.hidden_dim, num_classes=num_classes, num_layers=cfg.num_layers,
                  dropout=cfg.dropout, use_layer_norm=cfg.use_layer_norm)
    needs_graph = name in ("fusion-id", "fusion-idl", "mmgcn", "mgat", "mmgcn-noid", "mgat-noid")
    if needs_graph and graph is None:
        raise ValueError(f"model '{name}' needs the graph (pass graph=data.graph)")
    if name in ("fusion", "fusion-gate", "late", "fusion-id", "fusion-idl", "fusion-first", "fusion-last",
                "fusion-xgate", "fusion-a25", "fusion-a50", "fusion-a75",
                "fusion-q10", "fusion-q25", "fusion-q50"):
        fusion = {"fusion-gate": "gate", "late": "none", "fusion-xgate": "xgate"}.get(name, "mean")
        alpha = {"fusion-a25": 0.25, "fusion-a50": 0.5, "fusion-a75": 0.75}.get(name, 1.0)
        select_q = {"fusion-q10": 0.10, "fusion-q25": 0.25, "fusion-q50": 0.5}.get(name)
        id_mode = {"fusion-id": "input", "fusion-idl": "layer"}.get(name)
        fuse_at = {"fusion-first": "first", "fusion-last": "last"}.get(name, "all")
        num_nodes = graph.num_nodes() if id_mode else None
        return LayerwiseFusionGNN(in_dim, text_dim, fusion=fusion, num_nodes=num_nodes, id_mode=id_mode,
                                  fuse_at=fuse_at, alpha=alpha, select_q=select_q, **common)
    if name in ("sage", "gcn", "gat", "gcn-sl", "gat-sl"):
        return EarlyFusionGNN(in_dim, conv=name.split("-")[0], gat_heads=cfg.gat_heads,
                              self_loops=name.endswith("-sl"), **common)
    if name in ("mmgcn", "mgat", "mmgcn-noid", "mgat-noid"):
        return MultimodalBaselineGNN(in_dim, text_dim, cfg.hidden_dim, num_classes, graph.num_nodes(),
                                     graph.in_degrees(), num_layers=cfg.num_layers, dropout=cfg.dropout,
                                     kind=name.split("-")[0], use_id_embedding=not name.endswith("-noid"))
    raise ValueError(f"unknown model '{name}', choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
