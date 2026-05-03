import torch
import torch.nn as nn
import torch.nn.functional as F
from .rssm import RSSM, RSSMState
from ..utils.math_utils import symlog, symexp


class CNNEncoder(nn.Module):
    def __init__(self, obs_channels=3, embed_dim=1536, depths=(48, 96, 192, 384)):
        super().__init__()
        layers = []
        in_ch = obs_channels
        for out_ch in depths:
            layers += [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1), nn.SiLU()]
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(depths[-1] * 4 * 4, embed_dim)

    def forward(self, obs):
        B = obs.shape[0]
        h = self.conv(obs)
        return self.proj(h.reshape(B, -1))


class CNNDecoder(nn.Module):
    def __init__(self, feat_dim, obs_channels=3, depths=(384, 192, 96, 48)):
        super().__init__()
        self.proj = nn.Linear(feat_dim, depths[0] * 4 * 4)
        layers = []
        in_ch = depths[0]
        for out_ch in depths[1:]:
            layers += [nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1), nn.SiLU()]
            in_ch = out_ch
        layers.append(nn.ConvTranspose2d(in_ch, obs_channels, 4, stride=2, padding=1))
        self.deconv = nn.Sequential(*layers)

    def forward(self, feat):
        B = feat.shape[0]
        h = self.proj(feat).reshape(B, -1, 4, 4)
        return self.deconv(h)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=1024, layers=4):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * layers + [out_dim]
        net = []
        for i in range(len(dims) - 2):
            net += [nn.Linear(dims[i], dims[i+1]), nn.LayerNorm(dims[i+1]), nn.SiLU()]
        net.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)


class WorldModel(nn.Module):
    """Full DreamerV3-style world model combining RSSM with encoder/decoder/predictors."""

    def __init__(self, obs_shape=(3, 64, 64), action_dim=12,
                 deter_dim=4096, stoch_dim=32, stoch_classes=32, embed_dim=1536):
        super().__init__()
        self.rssm = RSSM(deter_dim, stoch_dim, stoch_classes, embed_dim, action_dim)
        feat_dim = self.rssm.feat_dim

        if len(obs_shape) == 3:
            self.encoder = CNNEncoder(obs_shape[0], embed_dim)
            self.decoder = CNNDecoder(feat_dim, obs_shape[0])
            self.obs_type = 'image'
        else:
            self.encoder = MLP(obs_shape[0], embed_dim, hidden_dim=512, layers=2)
            self.decoder = MLP(feat_dim, obs_shape[0], hidden_dim=512, layers=2)
            self.obs_type = 'vector'

        self.reward_head = MLP(feat_dim, 255)     # two-hot bins
        self.continue_head = MLP(feat_dim, 1)     # termination probability

    def encode(self, obs):
        if self.obs_type == 'image':
            obs = obs / 255.0 - 0.5
        return self.encoder(obs)

    def observe_sequence(self, obs_seq, action_seq, init_state=None):
        """
        Process a sequence of (obs, action) pairs.
        obs_seq:    (T, B, *obs_shape)
        action_seq: (T, B, action_dim)
        """
        T, B = obs_seq.shape[:2]
        device = obs_seq.device
        if init_state is None:
            init_state = self.rssm.initial_state(B, device)

        priors, posteriors = [], []
        state = init_state
        for t in range(T):
            embed = self.encode(obs_seq[t])
            prior, post = self.rssm.observe(embed, action_seq[t], state)
            priors.append(prior)
            posteriors.append(post)
            state = post
        return priors, posteriors, state

    def imagine_trajectory(self, actor, init_state, horizon):
        return self.rssm.imagine_trajectory(actor, init_state, horizon)

    def decode(self, feat):
        recon = self.decoder(feat)
        if self.obs_type == 'image':
            recon = (recon + 0.5) * 255.0
        return recon

    def predict_reward(self, feat):
        logits = self.reward_head(feat)
        # Two-hot decoding: symexp of expected value
        bins = torch.linspace(-20, 20, 255, device=feat.device)
        return (logits.softmax(-1) * bins).sum(-1)

    def predict_continue(self, feat):
        return torch.sigmoid(self.continue_head(feat).squeeze(-1))

    def loss(self, obs_seq, action_seq, reward_seq, done_seq, kl_scale=1.0):
        priors, posteriors, _ = self.observe_sequence(obs_seq, action_seq)
        feats = torch.stack([self.rssm.get_feat(p) for p in posteriors])  # (T, B, feat_dim)

        # Reconstruction loss
        recon = self.decode(feats)
        if self.obs_type == 'image':
            rec_loss = F.mse_loss(recon, obs_seq.float())
        else:
            rec_loss = F.mse_loss(recon, obs_seq)

        # KL loss
        kl = sum(self.rssm.kl_loss(pr, po) for pr, po in zip(priors, posteriors)) / len(priors)

        # Reward prediction loss (symlog targets)
        reward_pred = self.predict_reward(feats)
        reward_loss = F.mse_loss(reward_pred, symlog(reward_seq))

        # Continue prediction loss
        cont_pred = self.predict_continue(feats)
        cont_loss = F.binary_cross_entropy(cont_pred, (1.0 - done_seq.float()))

        total = rec_loss + kl_scale * kl + reward_loss + cont_loss
        return total, {'rec': rec_loss.item(), 'kl': kl.item(),
                       'reward': reward_loss.item(), 'cont': cont_loss.item()}
