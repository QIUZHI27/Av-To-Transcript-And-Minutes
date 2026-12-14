"""community-1 CUDA 声纹提取。保留 FP32、逐窗重采样边界和各说话人的独立掩码。

覆盖 pyannote.audio 4.x SpeakerDiarization.get_embeddings 的推理子集。
只在本地 Pipeline 实例上生效，模型或输入格式不匹配时仍由上游处理。
"""
import math
import sys
from contextlib import contextmanager

import numpy as np


def turn_batches(lengths, sr, limit=16):
    """按长度相近原则拼批，最长片段超过 90 秒时单独处理。"""
    groups = []
    for idx in sorted(lengths, key=lengths.get, reverse=True):
        if (not groups or len(groups[-1]) >= limit
                or lengths[groups[-1][0]] * (len(groups[-1]) + 1) > 90 * sr):
            groups.append([])
        groups[-1].append(idx)
    return groups


def available(pipe, device):
    """保留显存余量，较小显卡、无兼容分步接口、上游契约变化时使用旧路径。"""
    import torch
    model = getattr(getattr(pipe, "_embedding", None), "model_", None)
    if (type(model).__name__ != "WeSpeakerResNet34" or model.training
            or getattr(getattr(model, "hparams", None), "dither", None) != 0
            or getattr(getattr(model, "resnet", None), "two_emb_layer", True)
            or not callable(getattr(model, "forward_frames", None))
            or not callable(getattr(model, "forward_embedding", None))
            or not callable(getattr(pipe, "get_embeddings", None))
            or not hasattr(pipe, "segmentation_batch_size") or getattr(pipe, "training", True)):
        return False
    try:
        free, total = torch.cuda.mem_get_info(device)
    except (AttributeError, RuntimeError) as exc:
        print(f"[降级] 无法探测声纹显存（{type(exc).__name__}），沿用原分批路径", file=sys.stderr)
        return False
    return total >= 14 * 2**30 and free >= 5 * 2**30


def _turn_vectors(model, features):
    """仅在卷积阶段补零。每层 BN 后裁掉填充区，避免偏置经下一层卷积传入有效区。"""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    lengths = [len(f) for f in features]
    batch = pad_sequence(features, batch_first=True)
    if len(features) == 1:
        return model.forward_embedding(model.resnet.forward_frames(batch))
    # WeSpeaker ResNet34 的四个 stage 时间步长分别为 1/2/4/8。
    # 投影捷径也含 BN，需一同屏蔽。相同 stage 内复用同一布尔掩码。
    masks = {}
    sizes = torch.tensor(lengths, device=batch.device)
    for stride in (1, 2, 4, 8):
        width = (batch.shape[1] + stride - 1) // stride
        valid = torch.arange(width, device=batch.device) * stride
        masks[width] = (valid[None, :] >= sizes[:, None])[:, None, None, :]

    def trim(module, inputs, output):
        output.masked_fill_(masks[output.shape[-1]], 0)

    handles = []
    try:
        for layer in model.resnet.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                handles.append(layer.register_forward_hook(trim))
        frames = model.resnet.forward_frames(batch)
    finally:
        for handle in handles:
            handle.remove()
    # 按各段真实帧数独立池化，保持原有均值和无偏标准差口径。
    return torch.cat([model.forward_embedding(frames[i:i + 1, ..., :(length + 7) // 8])
                      for i, length in enumerate(lengths)])


def _filterbanks(model, parts, sr, device, resample):
    """仅用于 16k、25ms/10ms、snip_edges 的 Kaldi 前端，先裁有效帧再按段去均值。"""
    import torch
    from torch.nn.utils.rnn import pad_sequence
    padded = pad_sequence([torch.from_numpy(p) for p in parts], batch_first=True)
    signals = padded[:, None].to(device)
    if resample is not None:
        signals = resample(signals)
    # 用模型自身的 Kaldi 参数。snip_edges=True 时完整窗的特征不受右边补零影响。
    banks = torch.vmap(model._fbank)(signals * (1 << 15))
    features = []
    for bank, part in zip(banks, parts):
        samples = math.ceil(len(part) * 16000 / sr)
        count = 1 + (samples - 400) // 160
        if not 0 < count <= len(bank):
            raise ValueError("声纹特征帧数异常")
        valid = bank[:count]
        features.append(valid - valid.mean(dim=0, keepdim=True))
    return features


def turn_embeddings(infer, waveform, sr, segments, stats, min_ms=500):
    """跨块匹配用的 whole-window WeSpeaker 声纹，失败交还逐段实现。"""
    import torch
    from torchaudio.transforms import Resample
    model = getattr(infer, "model", None)
    if (type(model).__name__ != "WeSpeakerResNet34" or model.training
            or getattr(model.hparams, "dither", None) != 0
            or not isinstance(infer.conversion, torch.nn.Identity)
            or sr not in (16000, 44100, 48000)
            or model.hparams.sample_rate != 16000 or not model.hparams.snip_edges
            or model.hparams.frame_length != 25 or model.hparams.frame_shift != 10
            or model.hparams.fbank_centering_span is not None
            or infer.window != "whole" or infer.device.type != "cuda"
            or not callable(getattr(model.resnet, "forward_frames", None))
            or sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.resnet.modules()) != 36):
        return None
    clips = {}
    for i, (s, e, *_) in enumerate(segments):
        if e - s < min_ms:
            continue
        part = waveform[int(s * sr / 1000): int(e * sr / 1000)]
        if len(part) >= int(sr * min_ms / 1000):
            clips[i] = part
    vectors = {}
    groups = turn_batches({i: len(w) for i, w in clips.items()}, sr)
    with torch.inference_mode():
        resample = Resample(sr, 16000, dtype=torch.float32).to(infer.device) if sr != 16000 else None
        for group in groups:
            features = _filterbanks(model, [clips[i] for i in group], sr, infer.device, resample)
            values = _turn_vectors(model, features).cpu().numpy()
            if len(values) != len(group) or not np.isfinite(values).all():
                raise ValueError("跨块声纹输出异常")
            for i, vec in zip(group, values):
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vectors[i] = vec / norm
    stats["turn_batches"] = stats.get("turn_batches", 0) + len(groups)
    stats["embedded_turns"] = stats.get("embedded_turns", 0) + len(clips)
    return vectors


def speaker_masks(data, min_frames):
    """每个窗口优先取非重叠帧，干净语音不足时使用该说话人的完整掩码。"""
    full = np.nan_to_num(data, nan=0.0).astype(np.float32, copy=False)
    if min_frames is not None:
        clean = np.where(data.sum(axis=2, keepdims=True) < 2, full, 0.0)
        full = np.where(clean.sum(axis=1, keepdims=True) > min_frames, clean, full)
    return np.ascontiguousarray(full.transpose(0, 2, 1))


def window_layout(window, sample_rate, count, samples):
    """只接受可按整数采样点展开的标准窗口，末窗按原裁剪方式补零。"""
    width = window.duration * sample_rate
    hop = window.step * sample_rate
    if (window.start != 0 or min(width, hop) < 1 or not float(width).is_integer()
            or not float(hop).is_integer() or count < 1):
        return None
    width, hop = int(width), int(hop)
    needed = (count - 1) * hop + width
    if needed < samples or needed - samples >= width:
        return None
    return width, hop, needed - samples


def _embeddings(backend, file, segments, exclude_overlap, batch):
    import torch
    from torchaudio.transforms import Resample

    data, window = segments.data, segments.sliding_window
    audio, sr = file["waveform"], file["sample_rate"]
    count, frames, speakers = data.shape
    layout = window_layout(window, sr, count, audio.shape[-1])
    if (layout is None or audio.ndim != 2 or audio.shape[0] != 1 or audio.dtype != torch.float32
            or window.duration != 10 or backend.sample_rate != 16000
            or speakers != 3 or sr not in (16000, 44100, 48000)):
        return None
    width, hop, pad = layout
    target = backend.sample_rate
    minimum = (math.ceil(frames * backend.min_num_samples / (window.duration * target))
               if exclude_overlap else None)
    masks = torch.from_numpy(speaker_masks(data, minimum)).to(backend.device)
    # 先切窗口再重采样。整段重采样后切片会改变窗口边缘的滤波结果。
    waveform = audio.to(backend.device)
    if pad:
        waveform = torch.nn.functional.pad(waveform, (0, pad))
    windows = waveform.unfold(1, width, hop).transpose(0, 1)
    resample = Resample(sr, target, dtype=audio.dtype).to(backend.device) if sr != target else None
    model = backend.model_
    outputs = []
    for start in range(0, count, batch):
        waves = windows[start:start + batch].contiguous()
        if resample is not None:
            waves = resample(waves)
        features = model.forward_frames(waves)
        outputs.append(model.forward_embedding(features, weights=masks[start:start + batch]))
    # 每块只回传一次，避免每个小批次都等 CPU 取回结果。
    result = torch.cat(outputs).cpu().numpy()
    if result.shape != (count, speakers, backend.dimension) or not np.isfinite(result).all():
        raise ValueError("声纹维度或数值异常")
    return result


@contextmanager
def cuda_windows(pipe, stats):
    """仅在本次调用中接管兼容的 WeSpeaker 推理，异常时退回原有共享帧路径。"""
    if stats is None or stats.get("cuda_windows_fallback"):
        yield
        return
    import torch
    backend = pipe._embedding
    original = pipe.get_embeddings

    def extract(file, binary_segmentations, exclude_overlap=False, hook=None):
        try:
            with torch.inference_mode():
                result = _embeddings(backend, file, binary_segmentations, exclude_overlap, 32)
            if result is not None:
                stats["cuda_windows"] = stats.get("cuda_windows", 0) + len(result)
                stats["shared_windows"] = stats.get("shared_windows", 0) + len(result) * 2
                return result
        except (AttributeError, TypeError, ValueError, RuntimeError, KeyError, MemoryError) as exc:
            stats["cuda_windows_fallback"] = type(exc).__name__
            print(f"[降级] CUDA 声纹窗口处理失败（{type(exc).__name__}），改用原分批路径", file=sys.stderr)
        return original(file, binary_segmentations, exclude_overlap=exclude_overlap, hook=hook)

    old_batch = pipe.segmentation_batch_size
    local_method = vars(pipe).get("get_embeddings")
    pipe.get_embeddings = extract
    try:
        pipe.segmentation_batch_size = 64
        yield
    finally:
        pipe.segmentation_batch_size = old_batch
        if local_method is None:
            del pipe.get_embeddings
        else:
            pipe.get_embeddings = local_method
