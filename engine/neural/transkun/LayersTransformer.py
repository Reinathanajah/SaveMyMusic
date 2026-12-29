import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class RMSNorm(nn.Module):
    def __init__(self, eps = 1e-6):
        super().__init__()
        if eps <= 0:
            raise ValueError(f"RMSNorm eps must be > 0, got {eps}")
        self.eps = eps

    def forward(self, x):
        if x.dtype == torch.float16 or x.dtype == torch.bfloat16:
            xF = x.float()
            var = xF.pow(2).mean(dim = -1, keepdim=True)
            return (xF * torch.rsqrt(var + self.eps)).to(x.dtype)
        var = x.pow(2).mean(dim = -1, keepdim=True)
        return x * torch.rsqrt(var + self.eps)


class TiedDropout(nn.Module):
    def __init__(self, dropoutProb, axis):
        super().__init__()
        self.dropout = nn.Dropout(dropoutProb)
        self.axis = axis

    def forward(self, x):
        if self.training:
            dropShape = list(x.shape)
            dropShape[self.axis] = 1
            mask = torch.ones(*dropShape, device = x.device, dtype = x.dtype)
            return self.dropout(mask) * x
        return x


class LearnableSpatialPositionEmbedding(nn.Module):
    def __init__(self, embedSize, coordDim, gamma = 10.0, dropoutProb = 0.0):
        super().__init__()
        if gamma <= 0:
            raise ValueError(f"LearnableSpatialPositionEmbedding gamma must be > 0, got {gamma}")

        self.gamma = gamma
        self.proj = nn.Linear(coordDim, embedSize)
        self.mlp = nn.Sequential(
            nn.Linear(embedSize, 4 * embedSize),
            nn.GELU(),
            nn.Dropout(dropoutProb),
            nn.Linear(4 * embedSize, embedSize),
        )
        self.dropout = nn.Dropout(dropoutProb)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.proj.weight, std = 1 / self.gamma)
        nn.init.uniform_(self.proj.bias, a = -math.pi, b = math.pi)

    def forward(self, *coords):
        device = self.proj.weight.device
        dtype = self.proj.weight.dtype
        grid = torch.meshgrid([c.to(device = device) for c in coords], indexing="ij")
        coord = torch.stack(grid, dim = -1).to(dtype = dtype)
        phi = self.proj(coord)
        z = torch.cos(phi) / math.sqrt(phi.shape[-1] / 2)
        return self.mlp(z)

    def forwardWithCoordVec(self, coord):
        coord = coord.to(device = self.proj.weight.device, dtype = self.proj.weight.dtype)
        phi = self.proj(coord)
        z = torch.cos(phi) / math.sqrt(phi.shape[-1] / 2)
        return self.mlp(z)


class ResBlock(nn.Module):
    def __init__(self, module, size, prenorm = True, dropoutProb = 0.0):
        super().__init__()
        self.module = module
        self.norm = RMSNorm()
        self.scale = nn.Parameter(torch.ones(size) * 1e-2)
        self.dropout = nn.Dropout(dropoutProb)

    def forward(self, x, *args):
        return x + self.dropout(self.module(self.norm(x), *args)) * self.scale


class SelfAttnWrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        if x.ndim <= 2:
            result, _ = self.module(x, x, x)
            return result
        shape = x.shape
        xFlat = x.reshape(-1, shape[-2], shape[-1])
        if getattr(self.module, "batch_first", False):
            result, _ = self.module(xFlat, xFlat, xFlat)
            return result.reshape(shape)
        xSeq = xFlat.transpose(0, 1)
        result, _ = self.module(xSeq, xSeq, xSeq)
        return result.transpose(0, 1).reshape(shape)


class MultiHeadAttentionKernel(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout = 0., k_dim = None, v_dim = None, fourierSize = 32, kernel = "fourier", hiddenFactor = 1):
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.kernel = kernel

        hiddenSize = math.ceil(hiddenFactor * embed_dim)
        self.head_dim = int(math.ceil(hiddenSize / num_heads))
        hiddenSize = self.head_dim * num_heads

        if k_dim is None:
            k_dim = embed_dim
        if v_dim is None:
            v_dim = embed_dim

        self.fourierSize = fourierSize
        self.q_proj_weight = nn.Parameter(torch.empty((embed_dim, hiddenSize)))
        self.k_proj_weight = nn.Parameter(torch.empty((k_dim, hiddenSize)))
        self.v_proj_weight = nn.Parameter(torch.empty((v_dim, hiddenSize)))
        self.out_proj = nn.Linear(hiddenSize, embed_dim)

        if kernel is not None:
            self.gamma = nn.Parameter(torch.tensor(1.0))
            self.norm = RMSNorm()

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.k_proj_weight)
        nn.init.xavier_uniform_(self.q_proj_weight)
        nn.init.xavier_uniform_(self.v_proj_weight)

    def _effectiveWeight(self, name: str):
        w = getattr(self, name)
        adapters = getattr(self, "loraAdapters", None)
        if adapters is None or name not in adapters:
            return w
        return adapters[name](w)

    def forward(self, query, key = None, value = None):
        if key is None:
            key = query
        if value is None:
            value = key

        q = query @ self._effectiveWeight("q_proj_weight")
        k = key @ self._effectiveWeight("k_proj_weight")
        v = value @ self._effectiveWeight("v_proj_weight")

        q = q.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-2, -3)
        k = k.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-2, -3)
        v = v.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-2, -3)

        if self.kernel is not None:
            raise NotImplementedError
        fetched = F.scaled_dot_product_attention(q, k, v)
        fetched = fetched.transpose(-2, -3).flatten(-2, -1)
        return self.out_proj(fetched)


def _makeFnnResBlock(inputSize, fnnHiddenSize, dropoutProb):
    return ResBlock(
        nn.Sequential(
            nn.Linear(inputSize, fnnHiddenSize),
            nn.GELU(),
            nn.Dropout(dropoutProb),
            nn.Linear(fnnHiddenSize, inputSize),
        ),
        size = inputSize,
        dropoutProb = dropoutProb,
    )


class BasicBlock(nn.Module):
    def __init__(
        self,
        inputSize,
        num_heads,
        fourierSize,
        hiddenFactor = 2,
        hiddenFactorAttn = 1,
        approxKernels = (None, None, None, None),
        enabled = ("F", "T", "All0", "0All"),
        dropoutProb = 0.0,
    ):
        super().__init__()
        fnnHiddenSize = int(math.ceil(inputSize * hiddenFactor))
        kernels = tuple(approxKernels)
        self.enabled = tuple(enabled)

        if "F" in self.enabled:
            self.mhaBlockF = ResBlock(
                MultiHeadAttentionKernel(inputSize, num_heads=num_heads, fourierSize=fourierSize, kernel=kernels[0], hiddenFactor=hiddenFactorAttn),
                size = inputSize,
                dropoutProb = dropoutProb,
            )
            self.fnnBlockF = _makeFnnResBlock(inputSize, fnnHiddenSize, dropoutProb)

        if "T" in self.enabled:
            self.mhaBlockT = ResBlock(
                MultiHeadAttentionKernel(inputSize, num_heads=num_heads, fourierSize=fourierSize, kernel=kernels[1], hiddenFactor=hiddenFactorAttn),
                size = inputSize,
                dropoutProb = dropoutProb,
            )
            self.fnnBlockT = _makeFnnResBlock(inputSize, fnnHiddenSize, dropoutProb)

        if "All0" in self.enabled or "0All" in self.enabled:
            self.mhaBlockAll0 = ResBlock(
                MultiHeadAttentionKernel(inputSize, num_heads=num_heads, fourierSize=fourierSize, kernel=kernels[2], hiddenFactor=hiddenFactorAttn),
                size = inputSize,
                dropoutProb = dropoutProb,
            )
            self.fnnBlockAll0 = _makeFnnResBlock(inputSize, fnnHiddenSize, dropoutProb)

        if "FT" in self.enabled:
            self.mhaBlockFT = ResBlock(
                MultiHeadAttentionKernel(inputSize, num_heads=num_heads, fourierSize=64, kernel="positive", hiddenFactor=hiddenFactorAttn),
                size = inputSize,
                dropoutProb = dropoutProb,
            )
            self.fnnBlockFT = _makeFnnResBlock(inputSize, fnnHiddenSize, dropoutProb)

    def forward(self, x, mem = None, crossAttn = False):
        # x: [N, T, F, D]
        nT = x.shape[-3]
        nF = x.shape[-2]
        inShape = x.shape

        if mem is None:
            mem = x

        h = x
        if "F" in self.enabled:
            h = self.mhaBlockF(h, mem)
            h = self.fnnBlockF(h)

        # [N, F, T, D]
        h = h.transpose(-3, -2)
        mem = mem.transpose(-3, -2)

        if "T" in self.enabled:
            h = self.mhaBlockT(h, mem)
            h = self.fnnBlockT(h)

        if "All0" in self.enabled or "0All" in self.enabled:
            h0, h1 = h.split([1, h.shape[-3] - 1], dim = -3)
            if "All0" in self.enabled:
                h1 = self.mhaBlockAll0(h1, mem[..., 0:1, :, :])
            if "0All" in self.enabled:
                h0 = self.mhaBlockAll0(h0, mem.flatten(-3, -2).unsqueeze(-3))
            h = torch.cat([h0, h1], dim = -3)
            h = self.fnnBlockAll0(h)

        if "FT" in self.enabled:
            h = h.flatten(-3, -2)
            mem = mem.flatten(-3, -2)
            h = self.mhaBlockFT(h, mem)
            h = self.fnnBlockFT(h)
            h = h.unflatten(-2, (nF, nT))

        h = h.transpose(-3, -2)
        if inShape != h.shape:
            raise RuntimeError(f"BasicBlock output shape {h.shape} != input shape {inShape}")
        return h


class ScaledInnerProductIntervalScorer(nn.Module):
    def __init__(self, size, expansionFactor = 1, dropoutProb = 0.0, withScoreEps = False, lengthScaling = "linear"):
        super().__init__()
        if size <= 0 or expansionFactor <= 0:
            raise ValueError(f"size ({size}) and expansionFactor ({expansionFactor}) must be > 0")
        innerDim = int(round(size * expansionFactor))
        if innerDim < 1 or abs(size * expansionFactor - innerDim) > 1e-6:
            raise ValueError(f"size * expansionFactor must be a positive integer, got {size * expansionFactor}")

        self.size = size
        self._innerDim = innerDim
        self.withScoreEps = bool(withScoreEps)
        outDim = 2 * innerDim + (2 if self.withScoreEps else 1)
        self.map = nn.Sequential(nn.Linear(size, outDim))
        self.dropout = nn.Dropout(dropoutProb)
        self.expansionFactor = expansionFactor
        self.lengthScaling = lengthScaling

    def forward(self, ctx):
        # ctx: [N, P, T, D]
        mapped = self.map(ctx)
        if self.withScoreEps:
            q, k, diag, epsScore = mapped.split([self._innerDim, self._innerDim, 1, 1], dim = -1)
        else:
            q, k, diag = mapped.split([self._innerDim, self._innerDim, 1], dim = -1)
            epsScore = None

        q = q / math.sqrt(q.shape[-1])
        # Materialize contiguous [T, T, N, P] once, then apply length scaling & in-place diagonal add (saves peak VRAM)
        S = torch.einsum("iped, ipbd->ebip", q, k).contiguous()

        T = S.shape[0]
        idx = torch.arange(T, device = S.device)
        len_eb = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        if self.lengthScaling == "linear":
            S = S * len_eb.to(dtype = S.dtype).unsqueeze(-1).unsqueeze(-1)
        elif self.lengthScaling == "sqrt":
            S = S * len_eb.to(dtype = S.dtype).sqrt().unsqueeze(-1).unsqueeze(-1)
        elif self.lengthScaling != "none":
            raise ValueError(f"Unrecognized lengthScaling: {self.lengthScaling!r}")

        S.diagonal(dim1 = 0, dim2 = 1).add_(diag.squeeze(-1))

        bRaw = epsScore if epsScore is not None else (diag * 0.0)
        b = bRaw[..., 1:, 0].permute(2, 0, 1).contiguous()
        return S, b


class Backbone(nn.Module):
    def __init__(
        self,
        inputSize,
        baseSize,
        posEmbedInitGamma,
        nHead,
        fourierSize = 16,
        hiddenFactor = 2,
        hiddenFactorAttn = 1,
        expansionFactor = 1,
        dropoutProb = 0.0,
        nLayers = 4,
        enabledAttn = ("F", "T"),
        useGradientCheckpoint = True,
        downsampleF = True,
        upsampleProjOnly = True,
    ):
        super().__init__()
        self.posEmbedBuilder = LearnableSpatialPositionEmbedding(
            baseSize, coordDim = 1, gamma = posEmbedInitGamma, dropoutProb = dropoutProb
        )
        self.inputConv = nn.Conv2d(inputSize, baseSize, kernel_size = 3, padding = 1)
        self.dropoutTied = TiedDropout(dropoutProb, axis = -3)

        # Temporal patch of size 8 (stride 8x1 or 8x4)
        padSpec = (2, 1, 4, 3) if downsampleF else (0, 0, 4, 3)
        fStride = 2 if downsampleF else 1
        self.downConv = nn.Sequential(
            nn.ConstantPad2d(padSpec, value = 0.0),
            nn.Conv2d(baseSize, baseSize * 2, 3, padding = 1, stride = (2, 1)),
            nn.GroupNorm(4, baseSize * 2),
            nn.GELU(),
            nn.Dropout2d(dropoutProb),
            nn.Conv2d(baseSize * 2, baseSize * 4, 3, padding = 1, stride = (2, fStride)),
            nn.GroupNorm(4, baseSize * 4),
            nn.GELU(),
            nn.Dropout2d(dropoutProb),
            nn.Conv2d(baseSize * 4, baseSize * 4, 3, padding = 1, stride = (2, fStride)),
            nn.GroupNorm(4, baseSize * 4),
            nn.GELU(),
            nn.Dropout2d(dropoutProb),
            nn.Conv2d(baseSize * 4, baseSize * 4, 3, padding = 1),
            nn.GroupNorm(4, baseSize * 4),
        )

        outCh = int(round(baseSize * expansionFactor))
        self.upConv1dSkip = nn.ConvTranspose1d(baseSize * 4, outCh, 8, stride = 8)
        if not upsampleProjOnly:
            self.upConv1d = nn.Sequential(
                nn.ConvTranspose1d(baseSize * 4, baseSize * 4, 2, stride = 2),
                nn.Conv1d(baseSize * 4, baseSize * 4, 3, padding = 1),
                nn.GroupNorm(4, baseSize * 4),
                nn.GELU(),
                nn.ConvTranspose1d(baseSize * 4, baseSize * 2, 2, stride = 2),
                nn.Conv1d(baseSize * 2, baseSize * 2, 3, padding = 1),
                nn.GroupNorm(4, baseSize * 2),
                nn.GELU(),
                nn.ConvTranspose1d(baseSize * 2, outCh, 2, stride = 2),
                nn.Conv1d(outCh, outCh, 3, padding = 1),
            )
        self.upsampleProjOnly = upsampleProjOnly

        self.posEmbedBuilderAttnTF = LearnableSpatialPositionEmbedding(
            baseSize * 4, coordDim = 2, gamma = posEmbedInitGamma, dropoutProb = dropoutProb
        )
        self.posEmbedBuilderAttnTE = LearnableSpatialPositionEmbedding(
            baseSize * 4, coordDim = 2, gamma = posEmbedInitGamma, dropoutProb = dropoutProb
        )

        enabledTuple = tuple(enabledAttn)
        self.encoderLayers = nn.ModuleList(
            [
                BasicBlock(
                    inputSize = baseSize * 4,
                    num_heads = nHead,
                    fourierSize = fourierSize,
                    dropoutProb = dropoutProb,
                    hiddenFactor = hiddenFactor,
                    hiddenFactorAttn = hiddenFactorAttn,
                    enabled = enabledTuple,
                )
                for _ in range(nLayers)
            ]
        )
        self.normEncoder = nn.Identity()
        self.useGradientCheckpoint = useGradientCheckpoint
        self.dropout = nn.Dropout(dropoutProb)

    def _applyDownConvSkip(self, downSkip, hIn, tDown: int, fDown: int):
        padLayer = self.downConv[0]
        pL, pR, pT, pB = (int(v) for v in padLayer.padding)
        sT, sF = (int(v) for v in downSkip.stride)
        kT, kF = (int(v) for v in downSkip.kernel_size)
        cT, cF = (kT - 1) // 2, (kF - 1) // 2
        needT = max(0, (int(tDown) - 1) * sT + kT)
        needF = max(0, (int(fDown) - 1) * sF + kF)
        extraT = max(0, needT - (int(hIn.shape[-2]) + pT + cT + pB))
        extraF = max(0, needF - (int(hIn.shape[-1]) + pL + cF + pR))
        hPad = F.pad(hIn, (pL + cF, pR + extraF, pT + cT, pB + extraT))
        return downSkip(hPad)[..., :tDown, :fDown]

    def forward(self, x, outputIndices):
        # x: [N, T, F, D] -> [N, D, T, F]
        x = x.permute(0, 3, 1, 2)
        nT = x.shape[-2]

        coord_F = torch.arange(x.shape[-1], device = x.device, dtype = x.dtype)
        posEmbedInputConv = self.posEmbedBuilder(coord_F).transpose(-1, -2).unsqueeze(-2)

        hIn = self.inputConv(x) + posEmbedInputConv
        h = self.downConv(hIn)
        downSkip = getattr(self, "downConvSkip", None)
        if downSkip is not None:
            h = h + self._applyDownConvSkip(downSkip, hIn, int(h.shape[-2]), int(h.shape[-1]))

        # [N, T_down, F_down, D] + 1 time & 1 frequency aggregation track
        h = h.permute(0, 2, 3, 1)
        h = F.pad(h, (0, 0, 1, 0, 1, 0))

        coord_F = torch.arange(h.shape[-2], device = x.device, dtype = x.dtype)
        coord_T = torch.arange(h.shape[-3], device = x.device, dtype = x.dtype)
        outIdx = outputIndices.to(device = x.device, dtype = x.dtype)

        posEmbed = self.posEmbedBuilderAttnTF(coord_T, coord_F)
        posEmbedTgt = self.posEmbedBuilderAttnTE(coord_T, outIdx).unsqueeze(0).repeat(h.shape[0], 1, 1, 1)

        h = h + posEmbed
        hTarget = posEmbedTgt
        hAll = torch.cat([h, hTarget], dim = -2)

        for layer in self.encoderLayers:
            if self.useGradientCheckpoint and torch.is_grad_enabled():
                hAll = torch.utils.checkpoint.checkpoint(layer, hAll, use_reentrant=False)
            else:
                hAll = layer(hAll)

        h, hTarget = hAll.split([h.shape[-2], hTarget.shape[-2]], dim = -2)

        # Remove t=0 pooling track and perform 1D upsampling: [N*P, D, T_down]
        hTarget = hTarget[..., 1:, :, :].permute(0, 2, 3, 1).flatten(0, 1)
        if not self.upsampleProjOnly:
            hTarget = self.upConv1d(hTarget) + self.upConv1dSkip(hTarget)
        else:
            hTarget = self.upConv1dSkip(hTarget)

        hTarget = hTarget.unflatten(0, (x.shape[0], len(outIdx)))[..., :nT].permute(0, 1, 3, 2)
        return hTarget
