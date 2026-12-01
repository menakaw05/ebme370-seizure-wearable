"""Model size, inference memory and per-window compute time for a trained model.

Usage: python compute_model_metrics.py            (uses the config in main_full.py)
Writes net/save_dir/results/<name>_model_metrics.json

Runs inference on the CPU with batch size 1 (one 2 s window at a time), which is how a
wearable would process the stream. Detection delay (onset -> first alarm) is computed by
main_func.evaluate(); total latency = detection delay + per-window compute time.
"""
import os
import sys
import json
import time
import resource

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ['CUDA_VISIBLE_DEVICES'] = ''          # CPU only, like an embedded device

import numpy as np
import tensorflow as tf

from main_full import config                      # same experiment settings as the training run

name = config.get_name()
model_dir = os.path.join(config.save_dir, 'models', name)
weights_path = os.path.join(model_dir, 'Weights', name + '.h5')
config.load_config(config_path=os.path.join(model_dir, 'configs'), config_name=name + '.cfg')

if config.model == 'ChronoNet':
    from net.ChronoNet import net
elif config.model == 'EEGnet':
    from net.EEGnet import net
else:
    from net.DeepConv_Net import net

try:   # single core, closer to a wearable processor (must happen before TF starts its runtime)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
except RuntimeError:
    print('warning: TF already initialised, could not restrict to 1 thread')

RSS_TO_MB = 1 / (1024 * 1024) if sys.platform == 'darwin' else 1 / 1024   # ru_maxrss: bytes on macOS, KB on Linux
rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

model = net(config)
model.load_weights(weights_path)

n_params = int(model.count_params())
n_trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))

x = np.random.randn(1, int(config.frame * config.fs), config.CH).astype('float32')
infer = tf.function(lambda inp: model(inp, training=False))
for _ in range(20):                               # warm-up (graph tracing)
    infer(x)

times = []
for _ in range(500):
    t0 = time.perf_counter()
    infer(x).numpy()
    times.append((time.perf_counter() - t0) * 1000)
times = np.array(times)

rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

out = {
    'model': config.model,
    'experiment': name,
    'n_parameters': n_params,
    'n_trainable_parameters': n_trainable,
    'weights_file_MB': os.path.getsize(weights_path) / 1e6,
    'params_float32_MB': n_params * 4 / 1e6,
    'params_int8_MB_if_quantized': n_params / 1e6,
    'inference_ms_per_window_median': float(np.median(times)),
    'inference_ms_per_window_p95': float(np.percentile(times, 95)),
    'inference_setting': 'CPU, 1 thread, batch 1 (one %g s window, %d ch @ %d Hz)' % (config.frame, config.CH, config.fs),
    'peak_RAM_process_MB': rss_peak * RSS_TO_MB,
    'RAM_added_by_model_and_inference_MB': (rss_peak - rss_before) * RSS_TO_MB,
    'cpu': os.popen("lscpu 2>/dev/null | grep 'Model name' | sed 's/.*: *//'").read().strip(),
}

os.makedirs(os.path.join(config.save_dir, 'results'), exist_ok=True)
with open(os.path.join(config.save_dir, 'results', name + '_model_metrics.json'), 'w') as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
