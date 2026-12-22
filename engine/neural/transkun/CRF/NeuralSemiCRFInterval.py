from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

"""
The neural semiCRF module for handling multiple tracks of non-overlapping intervals.
Author: Yujia Yan
"""


def _validateShapes(score: torch.Tensor, noiseScore: torch.Tensor) -> Tuple[int, int]:
    if score.ndim != 3 or score.shape[0] != score.shape[1]:
        raise ValueError("score must have shape [T, T, nBatch]")
    T = int(score.shape[0])
    nBatch = int(score.shape[2])
    if T < 1:
        raise ValueError("score sequence length T must be >= 1")
    if noiseScore.ndim != 2 or int(noiseScore.shape[0]) != T - 1 or int(noiseScore.shape[1]) != nBatch:
        raise ValueError("noiseScore must have shape [T-1, nBatch]")
    return T, nBatch


def _validateForcedPos(forcedStartPos: Optional[List[int]], nBatch: int, lo: int, hi: int) -> Optional[List[int]]:
    if forcedStartPos is None:
        return None
    if len(forcedStartPos) != nBatch:
        raise ValueError("forcedStartPos length must equal nBatch")
    out = [int(p) for p in forcedStartPos]
    for p in out:
        if p < lo or p > hi:
            raise ValueError(f"forcedStartPos out of bounds [{lo}, {hi}]: {p}")
    return out


@torch.jit.script
def _viterbiBackwardCore(score, noiseScore, forcedStartPos: Optional[List[int]] = None):
    T = score.shape[0]
    nBatch = score.shape[2]
    if score.dtype == torch.float16 or score.dtype == torch.bfloat16:
        score = score.float()
        noiseScore = noiseScore.float()

    negInfS = torch.full_like(score, float("-inf"))
    score = torch.where(torch.isnan(score), negInfS, score)
    negInfN = torch.full_like(noiseScore, float("-inf"))
    noiseScore = torch.where(torch.isnan(noiseScore), negInfN, noiseScore)

    q = torch.zeros(T, nBatch, device=score.device, dtype=score.dtype)
    zeroDiag = torch.zeros(nBatch, device=score.device, dtype=score.dtype)
    ptr: List[torch.Tensor] = []
    scoreT = score.transpose(0, 1).contiguous()

    diagLast = score[T - 1, T - 1, :]
    q[T - 1] = torch.where(diagLast > 0, diagLast, zeroDiag)

    for i in range(1, T):
        subScore = scoreT[T - i - 1, T - i :, :]
        tmp = torch.cat(
            [
                q[T - i : T - i + 1, :] + noiseScore[T - i - 1, :],
                q[T - i :, :] + subScore,
            ],
            dim=0,
        )
        curV, selection = tmp.max(dim=0)
        ptr.append(selection - 1)
        diagCur = score[T - i - 1, T - i - 1, :]
        q[T - i - 1] = curV + torch.where(diagCur > 0, diagCur, zeroDiag)

    ptrStack = torch.stack(ptr, dim=0).cpu() if T > 1 else torch.zeros((0, nBatch), dtype=torch.long)
    scoreDiagInclusion = (torch.diagonal(score, dim1=0, dim2=1) > 0).cpu()

    starts = [0] * nBatch if forcedStartPos is None else forcedStartPos
    result: List[List[Tuple[int, int]]] = []
    for idx in range(nBatch):
        j = starts[idx]
        curResult: List[Tuple[int, int]] = []
        if j == T:
            result.append(curResult)
            continue
        curDiag = scoreDiagInclusion[idx]
        while j < T - 1:
            curSelection = int(ptrStack[T - j - 2][idx])
            if bool(curDiag[j]):
                curResult.append((j, j))
            if curSelection < 0:
                j += 1
            else:
                i = curSelection + j + 1
                curResult.append((j, i))
                j = i
        if bool(curDiag[T - 1]):
            curResult.append((T - 1, T - 1))
        result.append(curResult)

    return result


def viterbiBackward(score, noiseScore, forcedStartPos: Optional[List[int]] = None):
    T, nBatch = _validateShapes(score, noiseScore)
    validated = _validateForcedPos(forcedStartPos, nBatch, 0, T)
    return _viterbiBackwardCore(score, noiseScore, validated)


@torch.jit.script
def _viterbiCore(score, noiseScore, forcedStartPos: Optional[List[int]] = None):
    T = score.shape[0]
    nBatch = score.shape[2]
    if score.dtype == torch.float16 or score.dtype == torch.bfloat16:
        score = score.float()
        noiseScore = noiseScore.float()

    negInfS = torch.full_like(score, float("-inf"))
    score = torch.where(torch.isnan(score), negInfS, score)
    negInfN = torch.full_like(noiseScore, float("-inf"))
    noiseScore = torch.where(torch.isnan(noiseScore), negInfN, noiseScore)

    v = torch.zeros(T, nBatch, device=score.device, dtype=score.dtype)
    zeroDiag = torch.zeros(nBatch, device=score.device, dtype=score.dtype)
    ptr: List[torch.Tensor] = []

    diag0 = score[0, 0, :]
    v[0] = torch.where(diag0 > 0, diag0, zeroDiag)

    for i in range(1, T):
        subScore = score[i, :i, :]
        tmp = torch.cat(
            [
                v[i - 1 : i, :] + noiseScore[i - 1, :],
                v[:i, :] + subScore,
            ],
            dim=0,
        )
        curV, selection = tmp.max(dim=0)
        ptr.append(selection - 1)
        diagCur = score[i, i, :]
        v[i] = curV + torch.where(diagCur > 0, diagCur, zeroDiag)

    ptrStack = torch.stack(ptr, dim=0).cpu() if T > 1 else torch.zeros((0, nBatch), dtype=torch.long)
    scoreDiagInclusion = (torch.diagonal(score, dim1=0, dim2=1) > 0).cpu()

    ends = [T - 1] * nBatch if forcedStartPos is None else forcedStartPos
    result: List[List[Tuple[int, int]]] = []
    for idx in range(nBatch):
        j = ends[idx]
        curResult: List[Tuple[int, int]] = []
        if j < 0:
            result.append(curResult)
            continue
        curDiag = scoreDiagInclusion[idx]
        while j > 0:
            curSelection = int(ptrStack[j - 1][idx])
            if bool(curDiag[j]):
                curResult.append((j, j))
            if curSelection < 0:
                j = j - 1
            else:
                i = curSelection
                curResult.append((i, j))
                j = i
        if bool(curDiag[0]):
            curResult.append((0, 0))
        curResult.reverse()
        result.append(curResult)

    return result


def viterbi(score, noiseScore, forcedStartPos: Optional[List[int]] = None):
    T, nBatch = _validateShapes(score, noiseScore)
    validated = _validateForcedPos(forcedStartPos, nBatch, -1, T - 1)
    return _viterbiCore(score, noiseScore, validated)


@torch.jit.script
def _computeLogZCore(score, noiseScore):
    T = score.shape[0]
    nBatch = score.shape[2]
    origDtype = score.dtype
    if origDtype == torch.float16 or origDtype == torch.bfloat16:
        scoreWork = score.float()
        noiseWork = noiseScore.float()
    else:
        scoreWork = score
        noiseWork = noiseScore

    singleScoreSP = F.softplus(torch.diagonal(scoreWork, dim1=0, dim2=1)).transpose(-1, -2)
    v = scoreWork.new_zeros(T, nBatch)
    v[0] = singleScoreSP[0, :]

    for i in range(1, T):
        subScore = scoreWork[i, :i, :]
        v[i] = (
            torch.logaddexp(
                v[i - 1, :] + noiseWork[i - 1, :],
                torch.logsumexp(v[:i, :] + subScore, dim=0),
            )
            + singleScoreSP[i, :]
        )

    return v[-1].to(origDtype)


def computeLogZ(score, noiseScore):
    _validateShapes(score, noiseScore)
    return _computeLogZCore(score, noiseScore)


@torch.jit.script
def _forwardBackwardOldCore(score, noiseScore):
    T = score.shape[0]
    nBatch = score.shape[2]
    origDtype = score.dtype
    if origDtype == torch.float16 or origDtype == torch.bfloat16:
        scoreWork = score.float()
        noiseWork = noiseScore.float()
    else:
        scoreWork = score
        noiseWork = noiseScore

    singleScoreSP = F.softplus(torch.diagonal(scoreWork, dim1=0, dim2=1)).transpose(-1, -2)
    v = scoreWork.new_zeros(T, nBatch)
    v[0] = singleScoreSP[0, :]
    for i in range(1, T):
        subScore = scoreWork[i, :i, :]
        v[i] = (
            torch.logaddexp(
                v[i - 1, :] + noiseWork[i - 1, :],
                torch.logsumexp(v[:i, :] + subScore, dim=0),
            )
            + singleScoreSP[i, :]
        )
    logZ = v[-1]

    scoreT = scoreWork.transpose(0, 1).contiguous()
    q = scoreWork.new_zeros(T, nBatch)
    q[T - 1] = singleScoreSP[T - 1, :]
    for i in range(1, T):
        subScore = scoreT[T - i - 1, T - i :, :]
        q[T - i - 1] = (
            torch.logaddexp(
                q[T - i, :] + noiseWork[T - i - 1, :],
                torch.logsumexp(q[T - i :] + subScore, dim=0),
            )
            + singleScoreSP[T - i - 1, :]
        )

    grad = v.unsqueeze(0) + q.unsqueeze(1) - logZ + scoreWork
    grad = grad - 2 * torch.diag_embed(F.softplus(torch.diagonal(scoreWork, dim1=0, dim2=1)), dim1=0, dim2=1)
    trilMask = torch.ones((T, T), dtype=torch.bool, device=grad.device).tril().unsqueeze(-1)
    zeroGrad = torch.zeros_like(grad)
    grad = torch.where(trilMask, torch.clamp(grad, max=0.0), zeroGrad).exp()
    grad = torch.where(trilMask, grad, zeroGrad)
    gradNoise = torch.clamp(v[:-1] + q[1:] + noiseWork - logZ, max=0.0).exp()

    return logZ.to(origDtype), grad.to(origDtype), gradNoise.to(origDtype)


def forward_backwardOld(score, noiseScore):
    _validateShapes(score, noiseScore)
    return _forwardBackwardOldCore(score, noiseScore)


@torch.jit.script
def _forwardBackwardCore(score, noiseScore):
    T = score.shape[0]
    nBatch = score.shape[2]
    origDtype = score.dtype
    if origDtype == torch.float16 or origDtype == torch.bfloat16:
        scoreWork = score.float()
        noiseWork = noiseScore.float()
    else:
        scoreWork = score
        noiseWork = noiseScore

    scoreFlip = torch.flip(scoreWork, dims=[0, 1]).transpose(0, 1)
    noiseScoreFlip = torch.flip(noiseWork, (0,))
    scoreFB = torch.cat([scoreWork, scoreFlip], dim=-1)
    noiseScoreFB = torch.cat([noiseWork, noiseScoreFlip], dim=-1)

    singleScoreSP = F.softplus(torch.diagonal(scoreFB, dim1=0, dim2=1)).transpose(-1, -2)
    v = scoreWork.new_zeros(T, nBatch * 2)
    v[0] = singleScoreSP[0, :]
    for i in range(1, T):
        subScore = scoreFB[i, :i, :]
        v[i] = (
            torch.logaddexp(
                v[i - 1, :] + noiseScoreFB[i - 1, :],
                torch.logsumexp(v[:i, :] + subScore, dim=0),
            )
            + singleScoreSP[i, :]
        )

    v, q = torch.chunk(v, 2, dim=-1)
    q = torch.flip(q, (0,))
    logZ = v[-1]

    grad = v.unsqueeze(0) + ((q.unsqueeze(1) - logZ) + scoreWork)
    grad = grad - 2 * torch.diag_embed(F.softplus(torch.diagonal(scoreWork, dim1=0, dim2=1)), dim1=0, dim2=1)
    trilMask = torch.ones((T, T), dtype=torch.bool, device=grad.device).tril().unsqueeze(-1)
    zeroGrad = torch.zeros_like(grad)
    grad = torch.where(trilMask, torch.clamp(grad, max=0.0), zeroGrad).exp()
    grad = torch.where(trilMask, grad, zeroGrad)
    gradNoise = torch.clamp(v[:-1] + q[1:] + noiseWork - logZ, max=0.0).exp()

    return logZ.to(origDtype), grad.to(origDtype), gradNoise.to(origDtype)


def forward_backward(score, noiseScore):
    _validateShapes(score, noiseScore)
    return _forwardBackwardCore(score, noiseScore)


class ComputeLogZFasterGrad(torch.autograd.Function):

    @staticmethod
    def forward(ctx, score, noiseScore):
        logz, grad, gradNoise = forward_backward(score, noiseScore)
        ctx.save_for_backward(grad, gradNoise)
        return logz

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        grad, gradNoise = ctx.saved_tensors
        if grad_output.ndim > 0 and grad_output.shape[-1] != grad.shape[-1]:
            raise ValueError("grad_output last dim must match nBatch")
        return grad * grad_output, gradNoise * grad_output


computeLogZFasterGrad = ComputeLogZFasterGrad.apply


def _validateTrackIntervals(curList: List[Tuple[int, int]], T: int) -> None:
    spans: List[Tuple[int, int]] = []
    singletons: set[int] = set()
    for b, e in curList:
        if b < 0 or e >= T or b > e:
            raise ValueError(f"Illegal Semi-CRF interval ({b}, {e}) for T={T}")
        if b == e:
            if b in singletons:
                raise ValueError(f"Duplicate singleton interval ({b}, {b})")
            singletons.add(b)
        else:
            spans.append((b, e))
    spans.sort()
    for k in range(1, len(spans)):
        if spans[k][0] < spans[k - 1][1]:
            raise ValueError(f"Overlapping intervals {spans[k - 1]} and {spans[k]}")
    for s in singletons:
        if any(b < s < e for b, e in spans):
            raise ValueError(f"Singleton ({s}, {s}) overlaps an active interval")


def evalPath(intervals: List[List[Tuple[int, int]]], score, noiseScore):
    # score: [endpos, beginPos, nBatch], closed intervals (begin, end) with 0 <= begin <= end < T
    T, nBatch = _validateShapes(score, noiseScore)
    if len(intervals) > nBatch:
        raise ValueError("intervals length exceeds nBatch")
    for curList in intervals:
        _validateTrackIntervals(curList, T)

    device = score.device
    noisePadded = F.pad(noiseScore, (0, 0, 1, 0))
    noiseScoreCum = torch.cumsum(noisePadded, dim=0)

    indices = [idx + i * nBatch + j * nBatch * T for idx, curList in enumerate(intervals) for i, j in curList]
    if not indices:
        return noiseScoreCum[-1, :].clone()

    batchIndices = [idx for idx, curList in enumerate(intervals) for _ in curList]
    indicesNeg = [idx + i * nBatch for idx, curList in enumerate(intervals) for i, j in curList]
    indicesPos = [idx + j * nBatch for idx, curList in enumerate(intervals) for i, j in curList]

    idxT = torch.tensor(indices, device=device, dtype=torch.long)
    batchIdxT = torch.tensor(batchIndices, device=device, dtype=torch.long)
    posT = torch.tensor(indicesPos, device=device, dtype=torch.long)
    negT = torch.tensor(indicesNeg, device=device, dtype=torch.long)

    noiseFlat = noiseScoreCum.reshape(-1)
    gatheredPos = noiseFlat.gather(0, posT)
    gatheredNeg = noiseFlat.gather(0, negT)
    gathered = score.reshape(-1).gather(0, idxT) - (gatheredPos - gatheredNeg)

    result = gathered.new_zeros(nBatch, device=device)
    result = result.scatter_add(-1, batchIdxT, gathered)
    return result + noiseScoreCum[-1, :]


class NeuralSemiCRFInterval:
    def __init__(self, score, noiseScore):
        """Output layer for multiple tracks of non-overlapping intervals.

        score: [T, T, nBatch] score matrix for all [begin, end] pairs.
        noiseScore: [T-1, nBatch] non-event score for each [t, t+1] step.
        """
        _validateShapes(score, noiseScore)
        self.score = score
        self.noiseScore = noiseScore

    def decode(self, forcedStartPos=None, forward=False):
        if not forward:
            return viterbiBackward(self.score, self.noiseScore, forcedStartPos)
        if forcedStartPos is None:
            return viterbi(self.score, self.noiseScore, None)
        T, nBatch = int(self.score.shape[0]), int(self.score.shape[2])
        starts = _validateForcedPos(forcedStartPos, nBatch, 0, T) or []
        groups: dict[int, list[int]] = {}
        for idx, sInt in enumerate(starts):
            groups.setdefault(sInt, []).append(idx)
        out: List[List[Tuple[int, int]]] = [[] for _ in range(nBatch)]
        for sInt, idxs in groups.items():
            if sInt == T:
                continue
            subPaths = _viterbiCore(self.score[sInt:, sInt:, idxs], self.noiseScore[sInt:, idxs], None)
            for locIdx, batchIdx in enumerate(idxs):
                out[batchIdx] = [(b + sInt, e + sInt) for b, e in subPaths[locIdx]]
        return out

    def evalPath(self, intervals):
        """Compute the unnormalized path score."""
        return evalPath(intervals, self.score, self.noiseScore)

    def computeLogZ(self, noBackward=False):
        """Compute log partition function; avoids backward tensor allocation under no_grad."""
        needsGrad = torch.is_grad_enabled() and (self.score.requires_grad or self.noiseScore.requires_grad)
        if noBackward or not needsGrad:
            return computeLogZ(self.score, self.noiseScore)
        return computeLogZFasterGrad(self.score, self.noiseScore)

    def logProb(self, intervals, noBackward=False):
        return self.evalPath(intervals) - self.computeLogZ(noBackward=noBackward)
