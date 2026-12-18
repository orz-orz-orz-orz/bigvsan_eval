import argparse
import auraloss
import functools
import json
import librosa
import math
import numpy as np
import os
import pysptk
import pyworld
import torch
from torch.nn.modules.loss import _WeightedLoss
import torchaudio as ta


from pathlib import Path

# from cargan.evaluate.objective.metrics import Pitch
# from cargan.preprocess.pitch import from_audio
# from fastdtw import fastdtw
from pesq import pesq
from scipy.io.wavfile import read
from scipy.spatial.distance import euclidean
from tqdm import tqdm

try:
    import utmosv2
except ImportError:
    utmosv2 = None

try:
    from speechmos import dnsmos
except ImportError:
    dnsmos = None

SR_TARGET = 24000
MAX_WAV_VALUE = 32767.0


class Harvest:
    def __init__(self, sample_rate, hop_size, f0_min=50, f0_max=1000):
        self.fs = sample_rate
        self.frame_period = hop_size * 1000 / sample_rate
        self.f0_floor = float(f0_min)
        self.f0_ceil = float(f0_max)

    def __call__(self, x):
        # convert to numpy
        x = x.double().numpy()
        f0, _ = pyworld.harvest(
            x,
            fs=self.fs,
            f0_floor=self.f0_floor,
            f0_ceil=self.f0_ceil,
            frame_period=self.frame_period,
        )
        # convert to f32
        f0 = f0.astype(np.float32)

        f0 = torch.from_numpy(f0)
        return f0


class ScalarMetric:
    """
    Calculate the mean and variance by Welford's Algorithm.
    """

    def __init__(self):
        self.mean = 0.0
        self.population = 0
        self.sum_of_squares = 0.0

    def update(self, sample):
        assert isinstance(sample, (float, int))
        self.population += 1
        old_mean = self.mean
        self.mean += (sample - self.mean) / self.population
        self.sum_of_squares += (sample - old_mean) * (sample - self.mean)

    @property
    def average(self):
        return self.mean

    @property
    def std(self):
        return math.sqrt(self.sum_of_squares / (self.population - 1))


class PitchMetric:
    def __init__(self, log=True):
        self._accuracy = ScalarMetric()
        self._precision = ScalarMetric()
        self._recall = ScalarMetric()
        self._f1_score = ScalarMetric()

        self._rmse = ScalarMetric()
        self._log = log

    def update(self, ref_f0, syn_f0):
        # check length
        if ref_f0.shape[0] != syn_f0.shape[0]:
            raise ValueError("wrong length")

        # get voiced frame
        ref_v_mask = ref_f0 > 0
        syn_v_mask = syn_f0 > 0

        # calculate the tp, fp, tn, fn
        tp = (ref_v_mask & syn_v_mask).sum().item()
        fp = (~ref_v_mask & syn_v_mask).sum().item()
        tn = (~ref_v_mask & ~syn_v_mask).sum().item()
        fn = (ref_v_mask & ~syn_v_mask).sum().item()

        # calculate the accuracy
        accuracy = safe_div(tp + tn, tp + tn + fp + fn, default=None)
        precision = safe_div(tp, tp + fp, default=None)
        recall = safe_div(tp, tp + fn, default=None)
        f1_score = safe_div(2 * tp, 2 * tp + fp + fn, default=None)

        if accuracy:
            self._accuracy.update(accuracy)
        if precision:
            self._precision.update(precision)
        if recall:
            self._recall.update(recall)
        if f1_score:
            self._f1_score.update(f1_score)

        # select the true positive and calculate the sse
        tp_mask = ref_v_mask & syn_v_mask
        ref_f0 = ref_f0[tp_mask]
        syn_f0 = syn_f0[tp_mask]

        if self._log:
            rmse = math.sqrt((ref_f0.log() - syn_f0.log()).pow(2).mean().item())
        else:
            rmse = math.sqrt((ref_f0 - syn_f0).pow(2).mean().item())

        # update the population
        self._rmse.update(rmse)

    @property
    def rmse(self):
        return {"mean": self._rmse.average, "std": self._rmse.std}

    @property
    def accuracy(self):
        return {"mean": self._accuracy.average, "std": self._accuracy.std}

    @property
    def precision(self):
        return {"mean": self._precision.average, "std": self._precision.std}

    @property
    def recall(self):
        return {"mean": self._recall.average, "std": self._recall.std}

    @property
    def f1_score(self):
        return {"mean": self._f1_score.average, "std": self._f1_score.std}


def safe_div(a, b, default=None):
    if b == 0:
        return default
    return a / b


def mel_cepstral_distortion(ori, syn):
    alpha = 10.0 * math.sqrt(2.0) / math.log(10.0)
    mcd = alpha * (ori - syn).pow(2).sum(dim=-1).sqrt().mean().item()
    return mcd


def load_wav(full_path):
    wav, sampling_rate = ta.load(full_path)

    if sampling_rate != SR_TARGET:
        raise IOError(
            f"Sampling rate of the file {full_path} is {sampling_rate} Hz, but the model requires {SR_TARGET} Hz"
        )

    # audio = audio / MAX_WAV_VALUE

    # audio = torch.FloatTensor(audio)
    # audio = audio.unsqueeze(0)

    wav = wav[0]

    return wav


def readmgc(x):
    is_tensor = torch.is_tensor(x)

    if is_tensor:
        x = x.numpy()

    frame_length = 1024
    hop_length = 256
    # Windowing
    frames = (
        librosa.util.frame(x, frame_length=frame_length, hop_length=hop_length)
        .astype(np.float64)
        .T
    )
    frames += np.random.randn(*frames.shape) * 0.001

    frames *= pysptk.blackman(frame_length)
    assert frames.shape[1] == frame_length
    # Order of mel-cepstrum
    order = 25
    alpha = 0.41
    stage = 5
    gamma = -1.0 / stage

    mgc = pysptk.mgcep(frames, order, alpha, gamma)
    mgc = mgc.reshape(-1, order + 1)

    if is_tensor:
        mgc = torch.from_numpy(mgc)

    return mgc


def world_analysis(x):
    is_tensor = torch.is_tensor(x)
    if is_tensor:
        x = x.double().numpy()

    f0, timeline = pyworld.harvest(
        x, fs=24000, f0_floor=50, f0_ceil=1000, frame_period=5
    )
    sp = pyworld.cheaptrick(x, f0, timeline, 24000, fft_size=1024)
    mgc = pysptk.sp2mc(sp, order=25, alpha=0.466)

    if is_tensor:
        f0 = torch.from_numpy(f0)
        mgc = torch.from_numpy(mgc)

    return f0, mgc


def trim(*tensors):
    min_len = min([x.shape[0] for x in tensors])

    return [x[:min_len] for x in tensors]


def evaluate_new(wav_dir, keys=[0.0], utmos_model=None, dnsmos_enabled=True):
    # 個別指標
    # - STFT: 原本的音檔 和 原音高的音檔
    # - MGC:  原本的音檔  和 原音高的音檔
    # - PESQ:  原本的音檔 和 原音高的音檔
    # - F0[+/-]\d: 原本的音檔和 音高 ±n 的音檔
    # - UV[+/-]\d

    # 找目標音檔和對應的 semi-tones

    files = list(wav_dir.glob("**/*_ori.wav"))

    # 參數抽取函數

    resampler_16k = ta.transforms.Resample(SR_TARGET, 16000)
    # resampler_22k = ta.transforms.Resample(SR_TARGET, 22050)
    # harvest = Harvest(SR_TARGET, hop_size=120, f0_min=60, f0_max=1000)
    loss_mrstft = auraloss.freq.MultiResolutionSTFTLoss()

    # 統計的指標
    stft_metric = ScalarMetric()
    mcd_metrics = {key: ScalarMetric() for key in keys}
    pesq_metric = ScalarMetric()
    pitch_metrics = {key: PitchMetric(log=True) for key in keys}
    utmos_metric = ScalarMetric()
    dnsmos_metrics = {
        name: ScalarMetric() for name in ("ovrl_mos", "sig_mos", "bak_mos", "p808_mos")
    }

    # 檢查檔案
    for ori_path in files:
        for key in keys:
            factor = 2 ** (key / 12)
            filename = ori_path.stem.replace("_ori", f"_{factor:.2f}") + ".wav"
            syn_path = ori_path.parent / filename
            if not syn_path.exists():
                raise FileNotFoundError(str(syn_path))

    with torch.inference_mode():
        iterator = tqdm(files, dynamic_ncols=True, desc=f"Evaluating {wav_dir}")
        # 先抽取原音檔
        for ori_path in iterator:
            # 讀取 wav
            x = load_wav(ori_path)
            # f0_x = harvest(x)
            f0_x, mgc_x = world_analysis(x)

            for key in keys:
                factor = 2 ** (key / 12)
                filename = ori_path.stem.replace("_ori", f"_{factor:.2f}") + ".wav"
                syn_path = ori_path.parent / filename

                # 讀取合成的音檔
                y = load_wav(syn_path)
                # f0_y = harvest(y)
                f0_y, mgc_y = world_analysis(y)

                # 確保長度相同
                _f0_x, _f0_y = trim(f0_x, f0_y)
                _mgc_x, _mgc_y = trim(mgc_x, mgc_y)

                pitch_metrics[key].update(_f0_x * factor, _f0_y)
                mcd_metrics[key].update(mel_cepstral_distortion(_mgc_x, _mgc_y))

                if key == 0:
                    # MRSTFT calculation
                    _x, _y = trim(x, y)
                    loss = loss_mrstft(_y.view(1, 1, -1), _x.view(1, 1, -1)).item()
                    stft_metric.update(loss)

                    # PESQ
                    x_16k = resampler_16k(x).clamp(-1.0, 1.0)
                    y_16k = resampler_16k(y).clamp(-1.0, 1.0)
                    x_16k_i16 = (x_16k * MAX_WAV_VALUE).short()
                    y_16k_i16 = (y_16k * MAX_WAV_VALUE).short()

                    _x, _y = trim(x_16k_i16, y_16k_i16)

                    try:
                        loss = pesq(16000, _x.numpy(), _y.numpy(), "wb")
                        pesq_metric.update(loss)
                    except Exception as err:
                        print(f"pesq error @ {syn_path}")

                    # Non-intrusive TTS naturalness metrics use synthesized audio only.
                    if utmos_model is not None:
                        # UTMOSv2 accepts a waveform directly; its API expects 16 kHz audio.
                        prediction = utmos_model.predict(
                            data=y_16k, sr=16000, verbose=False
                        )
                        if torch.is_tensor(prediction):
                            score = prediction.reshape(-1)[0].item()
                        else:
                            score = np.asarray(prediction).reshape(-1)[0]
                        utmos_metric.update(float(score))

                    if dnsmos_enabled:
                        # DNSMOS expects mono 16 kHz audio; score the synthesized clip.
                        with no_print():
                            prediction = dnsmos.run(
                                y_16k.cpu().numpy(), sr=16000, return_df=False
                            )
                        if isinstance(prediction, list):
                            prediction = prediction[0]
                        for name in dnsmos_metrics:
                            dnsmos_metrics[name].update(float(prediction[name]))

                    # MCD calculation
                    # x_22k = resampler_22k(x)
                    # y_22k = resampler_22k(y)
                    # x_22k_f64 = (x_22k * MAX_WAV_VALUE).double()
                    # y_22k_f64 = (y_22k * MAX_WAV_VALUE).double()

                    # _x, _y = trim(x_22k_f64, y_22k_f64)

                    # x_mgc = readmgc(_x)
                    # y_mgc = readmgc(_y)

                    # mcd_metric.update(x_mgc, y_mgc)

    result = {
        "STFT": {"mean": stft_metric.average, "std": stft_metric.std},
        "MCD": {
            f"{key:+.2f}": {
                "mean": mcd_metrics[key].average,
                "std": mcd_metrics[key].std,
            }
            for key in keys
        },
        "PESQ": {"mean": pesq_metric.average, "std": pesq_metric.std},
        "RMSE(LF0)": {f"{key:+.2f}": pitch_metrics[key].rmse for key in keys},
        "F1Score(UV)": {f"{key:+.2f}": pitch_metrics[key].f1_score for key in keys},
        "Accuracy(UV)": {f"{key:+.2f}": pitch_metrics[key].accuracy for key in keys},
        "UTMOSv2": {"mean": utmos_metric.average, "std": utmos_metric.std},
        "DNSMOS": {
            name: {"mean": metric.average, "std": metric.std}
            for name, metric in dnsmos_metrics.items()
        },
    }

    return result


# 下面的要改成單一的資料夾
# 找出下面所有 _ori.wav, 和對應的目標


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+", type=Path, help="輸入的資料夾。")
    parser.add_argument(
        "--keys", nargs="+", type=float, required=True, help="輸入多個浮點數值"
    )
    parser.add_argument("--output_file", default=None)
    parser.add_argument(
        "--disable_dnsmos", action="store_true", help="Skip DNSMOS scoring"
    )
    parser.add_argument(
        "--disable_utmosv2", action="store_true", help="Skip UTMOSv2 scoring"
    )

    args = parser.parse_args()
    keys = list(set(args.keys))

    results = {}

    utmos_model = None
    if not args.disable_utmosv2:
        if utmosv2 is None:
            parser.error(
                "UTMOSv2 is required; install the dependencies or pass --disable_utmosv2"
            )
        utmos_model = utmosv2.create_model()
    if not args.disable_dnsmos and dnsmos is None:
        parser.error("DNSMOS is required; install speechmos or pass --disable_dnsmos")

    for wav_dir in set(args.dirs):
        result = evaluate_new(wav_dir, args.keys, utmos_model, not args.disable_dnsmos)
        results[str(wav_dir)] = result
        print(f"finish {wav_dir}\nresult:\n{result}")

    print(results)

    if args.output_file:
        # Write results
        with open(args.output_file, "w") as file:
            json.dump(results, fp=file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
