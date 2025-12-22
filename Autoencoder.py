import torch
import torch.nn as nn


class TransformerEncoderBlock(nn.Module):
    def __init__(self, dim, heads=8, ff_dim=2048, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))

        return x

class TransformerVAE(nn.Module):
    def __init__(self, seq_len=77, embed_dim=768, latent_dim=128, num_layers=2):
        super().__init__()
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim

        # Positional Encoding (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, embed_dim))

        # Transformer Encoder
        self.encoder_blocks = nn.Sequential(*[
            TransformerEncoderBlock(embed_dim) for _ in range(num_layers)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # [CLS] 기반 latent
        self.to_mu = nn.Linear(embed_dim, latent_dim)
        self.to_logvar = nn.Linear(embed_dim, latent_dim)

        # Decoder input projection
        self.fc_decode = nn.Linear(latent_dim, seq_len * embed_dim)

        # Transformer Decoder
        self.decoder_blocks = nn.Sequential(*[
            TransformerEncoderBlock(embed_dim) for _ in range(num_layers)
        ])
        self.decoder_norm = nn.LayerNorm(embed_dim)

    def encode(self, x):

        x = x + self.pos_embed  # [B, 77, 768]
        x = self.encoder_blocks(x)  # Transformer encoder
        x = self.encoder_norm(x)
        cls_token = x[:, 0, :]  # [CLS] 위치 사용
        mu = self.to_mu(cls_token)
        logvar = self.to_logvar(cls_token)

        return mu, logvar

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std

    def decode(self, z):

        # [B, latent_dim] → [B, 77, 768]
        x = self.fc_decode(z).view(-1, self.seq_len, self.embed_dim)
        x = x + self.pos_embed
        x = self.decoder_blocks(x)
        x = self.decoder_norm(x)

        return x

    def forward(self, x):

        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)

        return recon_x, mu, logvar