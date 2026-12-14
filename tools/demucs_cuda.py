"""独立子进程，仅加速 Demucs 4.1 默认 HTDemucs 双轨导出。

保持原模型、FP32、单次随机平移、训练窗、25% 重叠及 PCM16 量化。
固定形状的网络用 CUDA Graph 回放，频谱变换仍调用模型本身。
"""
import argparse
import json
import random
import time
import wave
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import torch
from demucs import separate, transformer
from demucs.apply import TensorChunk
from demucs.htdemucs import HTDemucs
from demucs.utils import center_trim
from tqdm import tqdm

GRAPH_MIN_WINDOWS = 32


class Replay:
    """图持有输入、频谱和两个位置编码的地址，整个回放期都要保留引用。"""

    def __init__(self, model, sample):
        self.model = model
        self.audio = sample.clone()
        self.spectrum = model._spec(sample)
        encoder = model.crosstransformer
        position = transformer.create_2d_sin_embedding
        self.freq_pos = lru_cache(1)(position)
        self.time_pos = lru_cache(1)(encoder._get_pos_embedding)
        self.graph = torch.cuda.CUDAGraph()
        # pad1d 的断言和 ISTFT 的同步检查留在图外。仅捕获期间替换入口，
        # 用 0 占位取出时域输出，图外再加上原模型反变换的频域输出。
        try:
            model._spec = lambda _: self.spectrum
            model._ispec = self._save_spectrum
            transformer.create_2d_sin_embedding = self.freq_pos
            encoder._get_pos_embedding = self.time_pos
            for _ in range(3):
                model(self.audio)
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.temporal = model(self.audio)
        finally:
            transformer.create_2d_sin_embedding = position
            del encoder._get_pos_embedding, model._spec, model._ispec

    def _save_spectrum(self, spectrum, length):
        self.prediction = spectrum
        return 0.

    def __call__(self, audio):
        self.audio.copy_(audio)
        self.spectrum.copy_(self.model._spec(audio))
        self.graph.replay()
        return self.temporal + self.model._ispec(self.prediction, audio.shape[-1])


def separate_stems(model, wav, device):
    """按上游 TensorChunk 的上下文补齐尾窗。每 8 步合并一次，仅回传两条成品轨。"""
    ref = wav.mean(0)
    mean = ref.mean()
    std = ref.std() + 1e-8
    del ref
    length = wav.shape[-1]
    shift = model.samplerate // 2
    offset = random.randint(0, shift)
    trim = shift - offset
    padded = TensorChunk(((wav - mean) / std)[None]).padded(length + 2 * shift)
    mix = TensorChunk(padded, offset, length + trim)
    size = int(model.segment * model.samplerate)
    stride = int(0.75 * size)
    tail = size - stride
    steps = 8
    capacity = steps * stride
    triangle = torch.cat((torch.arange(1, size // 2 + 1, device=device),
                          torch.arange(size - size // 2, 0, -1, device=device)))
    weight = triangle / triangle.max()
    sums = torch.zeros(capacity + tail, device=device)
    acc = torch.zeros(4, 2, capacity + tail, device=device)
    tracks = torch.empty(2, length, 2, device="cpu")
    peaks = torch.zeros(2, device=device)
    forward = model
    offsets = range(0, mix.length, stride)
    for i, start in enumerate(tqdm(offsets, unit="window")):
        chunk = TensorChunk(mix, start, size)
        audio = chunk.padded(size).to(device)
        if i == 0 and len(offsets) >= GRAPH_MIN_WINDOWS:
            forward = Replay(model, audio)
        prediction = forward(audio)
        if i < 2 and forward is not model:
            if not torch.equal(prediction, model(audio)):
                raise RuntimeError("CUDA Graph 与原模型输出不一致")
            if i == 1:
                print("[Demucs] CUDA Graph 双窗逐值校验通过", flush=True)
        pos = (i % steps) * stride
        end = pos + chunk.length
        acc[..., pos:end].add_(center_trim(prediction[0], chunk.length) * weight[:chunk.length])
        sums[pos:end].add_(weight[:chunk.length])
        last = i == len(offsets) - 1
        if not last and (i + 1) % steps:
            continue

        # 未收到下一窗的尾部不能提前归一化。第一组裁去随机平移引入的前缀。
        base = start - pos
        first = trim if base == 0 else 0
        stop = min(capacity, mix.length - base)
        stems = acc[..., first:stop] / sums[first:stop]
        stems = stems * std + mean
        background = stems[0] + stems[1] + stems[2]
        pair = torch.stack((stems[3], background)).transpose(1, 2).contiguous()
        peaks = torch.maximum(peaks, pair.abs().amax(dim=(1, 2)))
        tracks[:, base + first - trim:base + stop - trim].copy_(pair)
        if not last:
            acc[..., :tail].copy_(acc[..., capacity:])
            sums[:tail].copy_(sums[capacity:])
            acc[..., tail:].zero_()
            sums[tail:].zero_()
    if not torch.isfinite(peaks).all():
        raise RuntimeError("分离结果含非有限值")
    return tracks, peaks.cpu(), len(offsets)


def write_pcm(path, frames, rate, peak):
    """沿用 Demucs 全轨防削波和截断规则，交错帧分批写出，避免整轨 bytes 副本。"""
    scale = max(1.01 * peak, 1)
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, rate, len(frames), "NONE", "not compressed"))
        for part in frames.split(2 ** 20):
            pcm = ((part / scale).clamp_(-1, 1).mul_(32767)).to(torch.int16)
            out.writeframesraw(memoryview(pcm.numpy()).cast("B"))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", dest="name", choices=["htdemucs"], required=True)
    parser.add_argument("--device", choices=["cuda:0"], required=True)
    parser.add_argument("--two-stems", choices=["vocals"], required=True)
    parser.add_argument("-o", dest="out", type=Path, required=True)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    if version("demucs") != "4.1.0":
        raise RuntimeError("仅支持 Demucs 4.1.0")
    source = args.source
    separator = separate.Separator(model=args.name, device=args.device)
    bag = separator.model
    if len(bag.models) != 1 or bag.weights != [[1.] * 4]:
        raise RuntimeError("不支持多模型或自定义权重")
    model = bag.models[0].to(args.device).eval()
    if (not isinstance(model, HTDemucs) or not model.use_train_segment
            or model.sources != ["drums", "bass", "other", "vocals"]
            or model.crosstransformer.emb != "sin" or model.crosstransformer.sin_random_shift):
        raise RuntimeError("模型结构与 CUDA Graph 不兼容")
    wav = separator._load_audio(source)
    start = time.perf_counter()
    stream = torch.cuda.Stream(device=args.device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tracks, peaks, windows = separate_stems(model, wav, args.device)
    mid = time.perf_counter()
    target = args.out / args.name / source.stem
    target.mkdir(parents=True, exist_ok=True)
    for name, frames, peak in zip(("vocals", "no_vocals"), tracks, peaks):
        write_pcm(target / f"{name}.wav", frames, model.samplerate, peak)
    write_s = time.perf_counter() - mid
    peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    stats = {"demucs_backend": "cuda_graph" if windows >= GRAPH_MIN_WINDOWS else "cuda",
             "demucs_windows": windows, "demucs_peak_mib": peak_mib,
             "demucs_inference_s": round(mid - start, 3), "demucs_write_s": round(write_s, 3)}
    (args.out / "demucs.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[Demucs] {args.device} FP32 分离含合并 {mid - start:.3f}s，"
          f"写出 {write_s:.3f}s，峰值 {peak_mib} MiB")


if __name__ == "__main__":
    main()
