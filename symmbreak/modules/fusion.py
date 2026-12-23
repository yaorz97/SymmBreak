import torch
import torch.nn as nn

from symmbreak.modules.geometry.knn_interpolate import knn_interpolate


class CoarseToFineFusion(nn.Module):
    def __init__(self, c_dim, f_dim, out_dim):
        """point dual matching"""
        super(CoarseToFineFusion, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(c_dim + f_dim, out_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim * 2, out_dim),
            nn.ReLU(inplace=True),
        )
        self.proj1 = nn.Linear(out_dim, out_dim, True)

    def forward(self, points_c, points_f, feats_c, feats_f):
        feats_c2f = knn_interpolate(points_f, points_c, feats_c, k=3, distance_limit=0.2)
        fusion_feats = torch.cat([feats_c2f, feats_f], -1)
        fusion_feats = self.mlp(fusion_feats)
        output_feats = self.proj1(fusion_feats)
        return output_feats

    def __repr__(self):
        format_string = self.__class__.__name__
        return format_string
