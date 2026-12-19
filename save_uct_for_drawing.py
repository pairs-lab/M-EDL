import numpy as np
import torch
from torch import nn
from torch.nn.utils import spectral_norm
import torch.nn.functional as F
import math

from models.backbone_factory import build_backbone
from models.ModifiedEvidentialN import ModifiedEvidentialNet


def _normalize_feature_name(feature):
    if feature is None:
        return None
    token = str(feature).strip().replace(' ', '')
    aliases = {
        'none': None,
        'null': None,
        'H(b)': 'H_b',
        'H_b': 'H_b',
        'h_b': 'H_b',
        'Dissonance(b)': 'D_b',
        'D_b': 'D_b',
        'dissonance_b': 'D_b',
        'top1_top2_gap': 'top2_gap',
        'top1-minus-top2': 'top2_gap',
        'top1_minus_top2': 'top2_gap',
        'top_gap': 'top2_gap',
        'top2_gap': 'top2_gap',
        'FIM': 'FIM',
        'fim': 'FIM',
        'I': 'FIM',
        'I_k': 'FIM',
        'I_k_fisher': 'FIM',
        'fisher_info': 'FIM',
    }
    return aliases.get(token, token)


def _compute_belief_dissonance(b):
    # b: (..., K)
    b = torch.clamp(b, min=1e-12)
    K = b.shape[-1]
    if K <= 1:
        return torch.zeros(b.shape[:-1], device=b.device, dtype=b.dtype)
    score = torch.zeros(b.shape[:-1], device=b.device, dtype=b.dtype)
    for k in range(K):
        bk = b[..., k]
        mask = torch.ones_like(b, dtype=torch.bool)
        mask[..., k] = False
        delta = torch.abs(bk.unsqueeze(-1) - b)
        denom = bk.unsqueeze(-1) + b + 1e-12
        bal = 1.0 - delta / denom
        bal = torch.where(mask, bal, torch.zeros_like(bal))
        sum_j = (b * bal).sum(dim=-1)
        score += bk * sum_j
    return score


def _compute_fim_descriptor(alpha):
    """Return I_k = psi^(1)(alpha_k) for each class."""
    return torch.polygamma(1, torch.clamp(alpha, min=1e-8))


class FixedStandardizer1d(nn.Module):
    """F
    Fixed per-feature standardization layer.
    Requires external precomputation of mean and std over the dataset.
    Once set, applies a fixed affine transform `(x - mean) / (std + 1e-5)`
    identically in both train and eval modes.
    """
    def __init__(self, num_features):
        super().__init__()
        self.register_buffer('mean', torch.zeros(num_features))
        self.register_buffer('std', torch.ones(num_features))

    def forward(self, x):
        return (x - self.mean) / (self.std + 1e-5)


def _build_mixing_net(input_dim: int, num_heads: int, norm_type: str = 'bn', use_sp: bool = False) -> nn.Sequential:
    """Factory for the mixing/routing network.

    Args:
        input_dim:  num_heads * num_feat
        num_heads:  number of output logits (one per head)
        norm_type:  'bn' (BatchNorm1d, default), 'ln' (LayerNorm), or 'fixed' (FixedStandardizer1d)
        use_sp:     bool, whether to apply spectral normalization to linears (default: False)
    """
    norm_str = str(norm_type).lower() if norm_type else 'bn'

    if norm_str == 'ln':
        norm_layer = nn.LayerNorm(input_dim)
    elif norm_str == 'fixed':
        norm_layer = FixedStandardizer1d(input_dim)
    elif norm_str == 'none':
        norm_layer = nn.Identity()
    else:  # 'bn' (default)
        norm_layer = nn.BatchNorm1d(input_dim)

    def wrap_linear(in_f, out_f):
        layer = nn.Linear(in_f, out_f)
        return spectral_norm(layer) if use_sp else layer

    return nn.Sequential(
        norm_layer,
        wrap_linear(input_dim, 64),
        nn.ReLU(inplace=True),
        wrap_linear(64, num_heads),
        nn.Softmax(dim=1),
    )


class MEDLNet(ModifiedEvidentialNet):
    def __init__(self,
                 input_dims, output_dim, hidden_dims=[64, 64, 64],
                 kernel_dim=None, architecture='linear', k_lipschitz=None,
                 batch_size=64, lr=1e-3, loss='IEDL', clf_type='softplus',
                 fisher_c=1.0, kl_c=-1.0, lamb1=1.0, lamb2=1.0, seed=123,
                 num_heads=5, prior_lambdas=None, lambda_min=0.01, lambda_max=10.0,
                 active_features=['u', 'H', 'P', 'delta_b', 'intra_var_P', 'inter_var_P', 'C_intra', 'E', 'b', 'H_b', 'Dissonance'],
                 pretrained_backbone_path=None, freeze_backbone=False, entropy_c=0.0,
                 warmup_epochs=0, use_new_mixing_net=None, norm_type='bn', use_sp=False,
                 use_range_e=False, p_drop=None, rb_c=0.0):
        backbone = build_backbone(
            architecture=architecture,
            input_dims=input_dims,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            kernel_dim=kernel_dim,
            k_lipschitz=k_lipschitz,
            p_drop=p_drop,
        )
        super().__init__(input_dims, output_dim, hidden_dims, kernel_dim,
                         architecture, k_lipschitz, batch_size, lr, loss,
                         clf_type, fisher_c, kl_c, lamb1, lamb2, seed,
                         backbone=backbone)

        # Handle legacy use_new_mixing_net values for backward compatibility
        if use_new_mixing_net is not None:
            if isinstance(use_new_mixing_net, str):
                val = use_new_mixing_net.lower()
                if val == 'bn+sp':
                    norm_type, use_sp = 'bn', True
                elif val == 'ln+sp':
                    norm_type, use_sp = 'ln', True
                elif val == 'ln':
                    norm_type, use_sp = 'ln', False
                elif val == 'fixed':
                    norm_type, use_sp = 'fixed', False
                elif val == 'bn':
                    norm_type, use_sp = 'bn', False
            elif use_new_mixing_net is True:
                norm_type, use_sp = 'bn', True
            elif use_new_mixing_net is False:
                norm_type, use_sp = 'bn', False

        self.norm_type = norm_type
        self.use_sp = use_sp

        if pretrained_backbone_path is not None:
            print(f"Loading pretrained backbone from {pretrained_backbone_path}")
            map_location = "cuda" if torch.cuda.is_available() else "cpu"
            state_dict = torch.load(pretrained_backbone_path, map_location=map_location)['model_state_dict']
            filtered_dict = {k: v for k, v in state_dict.items() if k.startswith('sequential.')}
            self.load_state_dict(filtered_dict, strict=False)

        if freeze_backbone:
            print("Freezing backbone parameters.")
            for param in self.sequential.parameters():
                param.requires_grad = False

        self.entropy_c = entropy_c
        self.rb_c = rb_c
        self.loss_rb = torch.tensor(0.0)
        self.warmup_epochs = warmup_epochs
        self.num_heads = num_heads
        self.active_features = [
            _normalize_feature_name(feature)
            for feature in (active_features or [])
            if _normalize_feature_name(feature) is not None
        ]
        self.active_features = list(dict.fromkeys(self.active_features))
        self.num_classes = output_dim
        self.use_range_e = use_range_e

        if use_range_e:
            # Dynamic mode: lambdas are computed per-sample from backbone evidence at forward time.
            # prior_lambdas and log_lambdas_list are not used.
            self.num_heads = num_heads  # default 11 heads for range-E mode
            self.prior_lambdas = None
            self.log_lambdas_list = None
            print(f"MEDLNet initialized with {self.num_heads} heads in use_range_e mode "
                  f"(norm_type='{self.norm_type}', use_sp={self.use_sp}). "
                  f"Lambdas are computed dynamically per-sample from backbone evidence.")
        else:
            # Static mode: log-space symmetric grid for lambda
            if prior_lambdas is not None:
                self.prior_lambdas = prior_lambdas
                log_lambdas = torch.log(torch.tensor(self.prior_lambdas))
                self.num_heads = len(self.prior_lambdas)
            else:
                log_lam_min = math.log(lambda_min)
                log_lam_max = math.log(lambda_max)
                log_lambdas = torch.linspace(log_lam_min, log_lam_max, num_heads)
                self.prior_lambdas = torch.exp(log_lambdas).tolist()
            self.log_lambdas_list = log_lambdas.tolist()
            print(f"MEDLNet initialized with {self.num_heads} heads (norm_type='{self.norm_type}', use_sp={self.use_sp}). "
                  f"Prior Lambdas: {np.round(self.prior_lambdas, 4)}")

        num_heads = self.num_heads

        feature_width = sum(self.num_classes if feature in {'P', 'b', 'FIM', 'q'} else 1
                           for feature in self.active_features)
        if feature_width == 0:
            feature_width = 1
        num_feat = feature_width

        self.router = _build_mixing_net(
            input_dim=num_heads * num_feat,
            num_heads=num_heads,
            norm_type=self.norm_type,
            use_sp=self.use_sp,
        )

        # Fix optimizer to include router and handle frozen backbone
        if freeze_backbone:
            self.optimizer = torch.optim.Adam(self.router.parameters(), lr=lr)
        else:
            self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        if architecture == 'conv':
            if freeze_backbone:
                # Router-only training: keep LR constant (scheduler designed for full backbone)
                self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda _: 1.0)
            else:
                self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=15, gamma=0.1)

    def precompute_fixed_standardization(self, train_loader, device):
        """
        Runs a single pass over the training data to compute exact global mean and std
        for the mixing net inputs. Freezes these statistics into the FixedStandardizer1d layer.
        Not supported in use_range_e mode (dynamic lambdas produce sample-dependent feature distributions).
        """
        if self.use_range_e:
            print("Notice: precompute_fixed_standardization is not supported in use_range_e mode. Skipping.")
            return

        # Ensure we have a FixedStandardizer1d
        if not isinstance(self.router[0], FixedStandardizer1d):
            print("Notice: Mixing net does not use FixedStandardizer1d. Skipping precomputation.")
            return

        print("Precomputing fixed standardization statistics over the training set...")
        self.eval()

        all_features = []
        with torch.no_grad():
            for X, Y in train_loader:
                X = X.to(device)
                # Run through frozen backbone
                logits = self.sequential(X)
                evidence = F.softplus(logits)

                # Compute features
                Ps, us, Hs, bs, var_Ps, fim_s = [], [], [], [], [], []
                for lam in self.prior_lambdas:
                    alpha = evidence + lam
                    S = alpha.sum(dim=-1, keepdim=True)
                    b = evidence / S
                    u = (self.num_classes * lam) / S.squeeze(-1)
                    P = b + (u / self.num_classes).unsqueeze(-1)
                    H = - (P * torch.log(P + 1e-7)).sum(dim=-1)
                    var_p = (1.0 - (P ** 2).sum(dim=-1)) / (S.squeeze(-1) + 1.0)
                    fim = _compute_fim_descriptor(alpha)

                    Ps.append(P)
                    us.append(u)
                    Hs.append(H)
                    bs.append(b)
                    var_Ps.append(var_p)
                    fim_s.append(fim)

                b_stack = torch.stack(bs, dim=1) # (N, M, K)
                q_stack = (
                    evidence / evidence.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                ).unsqueeze(1).expand(-1, self.num_heads, -1)

                feat_tensors = []
                if 'u' in self.active_features:
                    feat_tensors.append(torch.stack(us, dim=1).unsqueeze(-1))
                if 'H' in self.active_features:
                    feat_tensors.append(torch.stack(Hs, dim=1).unsqueeze(-1))
                if 'q' in self.active_features:
                    feat_tensors.append(q_stack)
                if 'E' in self.active_features:
                    E_heads = [torch.sum(evidence + lam, dim=-1) for lam in self.prior_lambdas]
                    feat_tensors.append(torch.stack(E_heads, dim=1).unsqueeze(-1))
                if 'b' in self.active_features:
                    feat_tensors.append(b_stack)
                if 'H_b' in self.active_features:
                    H_b_heads = []
                    for i in range(self.num_heads):
                        b_i = b_stack[:, i, :]
                        H_b_i = -(b_i * torch.log(b_i + 1e-8)).sum(dim=-1)
                        H_b_heads.append(H_b_i)
                    feat_tensors.append(torch.stack(H_b_heads, dim=1).unsqueeze(-1))
                if 'D_b' in self.active_features:
                    D_b_heads = []
                    for i in range(self.num_heads):
                        D_b_i = _compute_belief_dissonance(b_stack[:, i, :]).unsqueeze(-1)
                        D_b_heads.append(D_b_i)
                    feat_tensors.append(torch.stack(D_b_heads, dim=1).unsqueeze(-1))
                if 'top2_gap' in self.active_features:
                    top_gap_heads = []
                    for i in range(self.num_heads):
                        ev_i = evidence + self.prior_lambdas[i]
                        top2 = torch.topk(ev_i, k=2, dim=-1).values
                        top_gap_i = (top2[..., 0] - top2[..., 1])
                        top_gap_heads.append(top_gap_i)
                    feat_tensors.append(torch.stack(top_gap_heads, dim=1).unsqueeze(-1))
                if 'delta_b' in self.active_features:
                    delta_bs = []
                    for i in range(self.num_heads):
                        dists = torch.norm(b_stack[:, i:i+1, :] - b_stack, p=1, dim=-1)
                        dists = dists.sum(dim=-1) / (self.num_heads - 1)
                        delta_bs.append(dists)
                    feat_tensors.append(torch.stack(delta_bs, dim=1).unsqueeze(-1))
                if 'intra_var_P' in self.active_features:
                    feat_tensors.append(torch.stack(var_Ps, dim=1).unsqueeze(-1))
                if 'inter_var_P' in self.active_features:
                    inter_vars = []
                    for i in range(self.num_heads):
                        diffs = b_stack[:, i:i+1, :] - b_stack
                        var = (diffs ** 2).sum(dim=-1) / (self.num_heads - 1)
                        inter_vars.append(var.sum(dim=-1))
                    feat_tensors.append(torch.stack(inter_vars, dim=1).unsqueeze(-1))
                if 'C_intra' in self.active_features:
                    C_intras = []
                    for i in range(self.num_heads):
                        C_i = 1 - (b_stack[:, i, :].max(dim=-1)[0])
                        C_intras.append(C_i)
                    feat_tensors.append(torch.stack(C_intras, dim=1).unsqueeze(-1))
                if 'P' in self.active_features:
                    feat_tensors.append(torch.stack(Ps, dim=1))
                if 'FIM' in self.active_features:
                    feat_tensors.append(torch.stack(fim_s, dim=1))

                if len(feat_tensors) == 0:
                    feat = torch.zeros(evidence.size(0), self.num_heads, device=evidence.device)
                else:
                    feat = torch.cat(feat_tensors, dim=-1)
                    feat_flat = feat.view(feat.size(0), -1)
                    all_features.append(feat_flat)
                    continue
                feat_flat = feat.view(feat.size(0), -1)
                all_features.append(feat_flat)

        # Compute global mean and std
        all_features = torch.cat(all_features, dim=0) # (Total_N, router_in_features)
        global_mean = all_features.mean(dim=0)
        global_std = all_features.std(dim=0, unbiased=False)

        # Inject into module
        self.router[0].mean.copy_(global_mean)
        self.router[0].std.copy_(global_std)

        print(f"Fixed standardization precomputed for {all_features.shape[1]} features over {all_features.shape[0]} samples.")
        print(f"Mean (first 5): {global_mean[:5].cpu().numpy()}")
        print(f"Std (first 5):  {global_std[:5].cpu().numpy()}")

        self.train()

    def forward(self, input, labels_=None, return_output='alpha', compute_loss=False, epoch=10., max_epochs=200.0):
        assert not (labels_ is None and compute_loss)

        logits = self.sequential(input)
        evidence = F.softplus(logits)

        Ps, alphas, us, bs, Hs, var_Ps, fims = [], [], [], [], [], [], []

        if self.use_range_e:
            # Dynamic per-sample lambda grid: log-spaced in [0.001*E/k, 99*E/k]
            E = evidence.sum(dim=-1, keepdim=True)              # (N, 1)
            k = float(self.num_classes)
            log_min = torch.log(0.001 * E / k + 1e-8)          # (N, 1)
            log_max = torch.log(99.0  * E / k + 1e-8)          # (N, 1)
            t = torch.linspace(0, 1, self.num_heads, device=input.device)  # (M,)
            # (N, 1) + t * (N, 1) → broadcast → (N, M)
            log_lams = log_min + t * (log_max - log_min)        # (N, M)
            lambdas_list = [torch.exp(log_lams[:, i]) for i in range(self.num_heads)]  # list of (N,)
        else:
            log_lams = None
            lambdas_list = self.prior_lambdas                   # list of floats

        for i, lam in enumerate(lambdas_list):
            # lam: (N,) tensor for use_range_e, float scalar otherwise
            lam_bc = lam.unsqueeze(-1) if self.use_range_e else lam  # (N,1) or float
            alpha = evidence + lam_bc
            S = alpha.sum(dim=-1, keepdim=True)
            b = evidence / S
            # u = k * lam / S  — keep as (N,) for both cases
            lam_1d = lam if self.use_range_e else torch.full((evidence.size(0),), lam, device=input.device)
            u = (self.num_classes * lam_1d) / S.squeeze(-1)
            P = b + (u / self.num_classes).unsqueeze(-1)

            # Entropy
            H = - (P * torch.log(P + 1e-7)).sum(dim=-1)

            # Dirichlet Posterior Variance Trace
            var_p = (1.0 - (P ** 2).sum(dim=-1)) / (S.squeeze(-1) + 1.0)

            # Candidate-specific Fisher-information descriptor: I_k = psi^(1)(e_k + lambda_i)
            fim = _compute_fim_descriptor(alpha)

            Ps.append(P)
            alphas.append(alpha)
            us.append(u)
            bs.append(b)
            Hs.append(H)
            var_Ps.append(var_p)
            fims.append(fim)

        P_stack = torch.stack(Ps, dim=1) # (N, M, K)
        b_stack = torch.stack(bs, dim=1) # (N, M, K)
        alpha_stack = torch.stack(alphas, dim=1) # (N, M, K)
        q_stack = (
            evidence / evidence.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ).unsqueeze(1).expand(-1, self.num_heads, -1)

        feat_tensors = []

        if 'u' in self.active_features:
            feat_tensors.append(torch.stack(us, dim=1).unsqueeze(-1))

        if 'H' in self.active_features:
            feat_tensors.append(torch.stack(Hs, dim=1).unsqueeze(-1))

        if 'q' in self.active_features:
            feat_tensors.append(q_stack)

        if 'E' in self.active_features:
            E_heads = [torch.sum(alpha, dim=-1) for alpha in alphas]
            feat_tensors.append(torch.stack(E_heads, dim=1).unsqueeze(-1))

        if 'b' in self.active_features:
            feat_tensors.append(b_stack)

        if 'H_b' in self.active_features:
            H_b_heads = []
            for i in range(self.num_heads):
                b_i = b_stack[:, i, :]
                H_b_i = -(b_i * torch.log(b_i + 1e-8)).sum(dim=-1)
                H_b_heads.append(H_b_i)
            feat_tensors.append(torch.stack(H_b_heads, dim=1).unsqueeze(-1))

        if 'D_b' in self.active_features:
            D_b_heads = []
            for i in range(self.num_heads):
                D_b_i = _compute_belief_dissonance(b_stack[:, i, :])
                D_b_heads.append(D_b_i)
            feat_tensors.append(torch.stack(D_b_heads, dim=1).unsqueeze(-1))

        if 'top2_gap' in self.active_features:
            top_gap_heads = []
            for i in range(self.num_heads):
                ev_i = alphas[i]
                top2 = torch.topk(ev_i, k=2, dim=-1).values
                top_gap_i = (top2[..., 0] - top2[..., 1])
                top_gap_heads.append(top_gap_i)
            feat_tensors.append(torch.stack(top_gap_heads, dim=1).unsqueeze(-1))

        if 'delta_b' in self.active_features:
            # Mean pairwise L1 belief distance
            delta_bs = []
            for i in range(self.num_heads):
                dists = torch.norm(b_stack[:, i:i+1, :] - b_stack, p=1, dim=-1)
                dists = dists.sum(dim=-1) / (self.num_heads - 1)
                delta_bs.append(dists)
            feat_tensors.append(torch.stack(delta_bs, dim=1).unsqueeze(-1))

        if 'intra_var_P' in self.active_features:
            # Theoretical Dirichlet posterior variance for each head
            feat_tensors.append(torch.stack(var_Ps, dim=1).unsqueeze(-1))

        if 'inter_var_P' in self.active_features:
            # Variance of predictive probabilities across heads
            var_p_inter = P_stack.var(dim=1).mean(dim=-1, keepdim=True) # (N, 1)
            var_p_inter_expanded = var_p_inter.expand(-1, self.num_heads)
            feat_tensors.append(var_p_inter_expanded.unsqueeze(-1))

        if 'C_intra' in self.active_features:
            # Normalized dispersion of Dirichlet parameters across heads
            std_alpha = alpha_stack.std(dim=1) # (N, K)
            mean_alpha = alpha_stack.mean(dim=1) # (N, K)
            c_intra = (std_alpha / (mean_alpha + 1e-7)).mean(dim=-1, keepdim=True) # (N, 1)
            c_intra_expanded = c_intra.expand(-1, self.num_heads)
            feat_tensors.append(c_intra_expanded.unsqueeze(-1))

        if 'P' in self.active_features:
            feat_tensors.append(torch.stack(Ps, dim=1))

        if 'FIM' in self.active_features:
            feat_tensors.append(torch.stack(fims, dim=1))

        if len(feat_tensors) > 0:
            features = torch.cat(feat_tensors, dim=-1) # (N, M, feature_width)
            features = features.reshape(features.size(0), -1) # (N, M * feature_width)
        else:
            feature_width = sum(self.num_classes if feature in {'P', 'b', 'FIM', 'q'} else 1
                                for feature in self.active_features)
            features = torch.zeros(input.size(0), self.num_heads * max(1, feature_width), device=input.device)

        if epoch < self.warmup_epochs:
            # Bypass mixing_net during warm-up: forcefully use center head
            pi = torch.zeros(input.size(0), self.num_heads, device=input.device)
            center_idx = self.num_heads // 2
            pi[:, center_idx] = 1.0

            # To ensure complete alignment with Re-EDL, we could also directly set lambda_fused
            # but setting pi to one-hot on the center head and using geometric fusion naturally results in exactly center_lambda!
            self.pi_mean = pi.mean(dim=0).detach()
        else:
            # Detach to prevent gating gradients from updating the backbone
            pi = self.router(features.detach())  # (N, M)
            self.pi_mean = pi.mean(dim=0).detach()

        # Geometric Mean Fusion of lambda
        if self.use_range_e:
            # log_lams already computed above: (N, M)
            log_lam_tensor = log_lams
        else:
            log_lam_tensor = torch.tensor(self.log_lambdas_list, device=input.device).unsqueeze(0)  # (1, M)
        ell = (pi * log_lam_tensor).sum(dim=1, keepdim=True)  # (N, 1)
        lambda_fused = torch.exp(ell)
        self.lambda_fused_mean = lambda_fused.mean(dim=0).detach().squeeze()

        alpha_fused = evidence + lambda_fused
        S_fused = alpha_fused.sum(dim=-1, keepdim=True)
        P_fused = alpha_fused / S_fused

        self.grad_loss = 0.0

        if compute_loss:
            labels_1hot = torch.zeros_like(logits).scatter_(-1, labels_.unsqueeze(-1), 1)
            if self.loss == 'Re-EDL' or self.loss == 'Re-EDL+KL':
                self.loss_mse = self.compute_mse(labels_1hot, evidence, lambda_fused)
                self.grad_loss = self.loss_mse
            elif self.loss == 'CE':
                self.loss_ce = self.compute_ce(labels_1hot, evidence, lambda_fused)
                self.grad_loss = self.loss_ce
            elif self.loss == 'EDL':
                self.loss_mse, self.loss_var = self.compute_vanilla_mse(labels_1hot, alpha_fused)
                self.grad_loss = self.loss_mse + self.loss_var
            elif self.loss == 'IEDL':
                self.loss_mse, self.loss_var, self.loss_fisher = self.compute_fisher_mse(labels_1hot, alpha_fused)
                self.grad_loss = self.loss_mse + self.loss_var + self.fisher_c * self.loss_fisher
            elif self.loss in ['I-Re-EDL', 'FIM-Re-EDL']:
                # I-EDL Fisher-weighted MSE only: no Dirichlet variance term, no KL.
                self.loss_fim = self.compute_fim_mse(labels_1hot, evidence, lambda_fused)
                self.grad_loss = self.loss_fim
            elif self.loss == 'MSE-softmax':
                prob = torch.softmax(logits, dim=1)
                self.grad_loss = F.mse_loss(prob, labels_1hot)
            elif self.loss == 'CE-softmax':
                labels = torch.argmax(labels_1hot, dim=1)
                self.grad_loss = F.cross_entropy(logits, labels)

            # I-Re-EDL/FIM-Re-EDL intentionally has no KL term.
            add_kl_loss = (self.loss in ['Re-EDL+KL', 'EDL', 'IEDL'])
            if add_kl_loss:
                kl_alpha = evidence * (1 - labels_1hot) + lambda_fused
                self.loss_kl = self.compute_kl_loss(kl_alpha, lambda_fused)
                if self.kl_c == -1:
                    regr = min(1.0, epoch / max_epochs)
                    self.grad_loss += regr * self.loss_kl
                else:
                    self.grad_loss += self.kl_c * self.loss_kl

            if self.entropy_c > 0.0 and epoch >= self.warmup_epochs:
                # Entropy penalty to force diverse mixing weights
                entropy_loss = (pi * torch.log(pi + 1e-8)).sum(dim=-1).mean()
                self.grad_loss += self.entropy_c * entropy_loss

            if self.rb_c != 0.0 and epoch >= self.warmup_epochs:
                head_brier = (P_stack - labels_1hot.unsqueeze(1)).pow(2).sum(dim=-1)
                self.loss_rb = (pi * head_brier).sum(dim=1).mean()
                self.grad_loss += self.rb_c * self.loss_rb

        if return_output == 'hard':
            return self.predict(P_fused)
        elif return_output == 'soft':
            return P_fused
        elif return_output == 'router_uncertainty':
            return {
                'u': torch.stack(us, dim=1),
                'P': P_stack,
                'P_fused': P_fused,
                'pi': pi,
                'log_lambda': log_lam_tensor.expand(input.size(0), -1),
                'lambda': torch.exp(log_lam_tensor).expand(input.size(0), -1),
                'FIM': torch.stack(fims, dim=1),
            }
        elif return_output == 'alpha':
            return torch.cat([alpha_fused, lambda_fused, pi], dim=-1)
        elif return_output == 'evidence':
            return evidence
        else:
            raise AssertionError

    def compute_ce(self, labels_1hot, evidence, lambda_fused):
        num_classes = evidence.shape[-1]
        prob = (evidence + lambda_fused) / \
               (torch.sum(evidence, dim=-1, keepdim=True) + lambda_fused * num_classes)
        ce_loss = - (labels_1hot * torch.log(prob + 1e-7)).sum(-1)
        return ce_loss.mean()

    def compute_mse(self, labels_1hot, evidence, lambda_fused):
        num_classes = evidence.shape[-1]
        gap = labels_1hot - (evidence + lambda_fused) / \
              (evidence + self.lamb1 * (torch.sum(evidence, dim=-1, keepdim=True) - evidence) + lambda_fused * num_classes)
        loss_mse = gap.pow(2).sum(-1)
        return loss_mse.mean()

    def compute_fim_mse(self, labels_1hot, evidence, lambda_fused):
        """FIM-weighted Re-EDL MSE used for the weighting network.

        I_k = psi^(1)(alpha_k), alpha_k = e_k + lambda_fused.
        This deliberately excludes the Dirichlet variance and KL terms.
        """
        alpha = evidence + lambda_fused
        S = alpha.sum(dim=-1, keepdim=True)
        prob = alpha / S
        fim = _compute_fim_descriptor(alpha)
        return (fim * (labels_1hot - prob).pow(2)).sum(dim=-1).mean()

    def compute_kl_loss(self, alphas, target_concentration, epsilon=1e-8):
        target_alphas = torch.ones_like(alphas) * target_concentration

        alp0 = torch.sum(alphas, dim=-1, keepdim=True)
        target_alp0 = torch.sum(target_alphas, dim=-1, keepdim=True)

        alp0_term = torch.lgamma(alp0 + epsilon) - torch.lgamma(target_alp0 + epsilon)
        alp0_term = torch.where(torch.isfinite(alp0_term), alp0_term, torch.zeros_like(alp0_term))
        assert torch.all(torch.isfinite(alp0_term)).item()

        alphas_term = torch.sum(torch.lgamma(target_alphas + epsilon) - torch.lgamma(alphas + epsilon)
                                + (alphas - target_alphas) * (torch.digamma(alphas + epsilon) -
                                                              torch.digamma(alp0 + epsilon)), dim=-1, keepdim=True)
        alphas_term = torch.where(torch.isfinite(alphas_term), alphas_term, torch.zeros_like(alphas_term))
        assert torch.all(torch.isfinite(alphas_term)).item()

        loss = torch.squeeze(alp0_term + alphas_term).mean()

        return loss