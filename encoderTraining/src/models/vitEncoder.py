# import timm

# from torch import nn

# class vitEncoder(nn.Module):
#     """
#         Vision Transformer encoder with a projection head.

#         The projection head maps features from VIT backbone into embedding space.
#     """
#     def __init__(self, hiddenShape, embeddingDim):
#         super().__init__()

#         self.backbone = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes = 0)

#         for param in self.backbone.parameters():
#             param.requires_grad = False

#         self.projectionHead = nn.Sequential(
#             nn.Linear(384, hiddenShape),
#             nn.LayerNorm(hiddenShape),
#             nn.GELU(),
#             nn.Linear(hiddenShape, embeddingDim))
        
    
#     def forward(self, x):
#         features = self.backbone(x)
#         z = self.projectionHead(features)

#         return z