#!/usr/bin/env python3
"""Write the FP16 copy of a model, <model>_fp16.onnx, which TensorRT 11 needs.

TensorRT 10 is given the normal model and picks FP16 by itself. TensorRT 11 uses exactly
the types in the ONNX file, so the conversion has to be done beforehand. The inputs and
outputs stay 32 bit floats, so the C++ code is the same for both.

Run this again each time the model changes, and commit both files:
    pip install 'nvidia-modelopt[onnx]'
    ./make_fp16_onnx.py apriltag_decoder_mono.onnx [more.onnx ...]
"""
import argparse
import os

import modelopt.onnx.autocast as autocast
import numpy as np
import onnx
import onnxruntime as ort


def run(path, inputs):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(path, options, providers=['CPUExecutionProvider']).run(None, inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('onnx_files', nargs='+')
    for path in parser.parse_args().onnx_files:
        out_path = os.path.splitext(path)[0] + '_fp16.onnx'
        model = autocast.convert_to_mixed_precision(onnx_path=path, low_precision_type='fp16', keep_io_types=True)
        onnx.checker.check_model(model)
        onnx.save(model, out_path)

        # Compare the two on random input. Sizes which aren't fixed in the model are set to
        # something every one of our models accepts
        rng = np.random.default_rng(0)
        inputs = {}
        for i in onnx.load(path).graph.input:
            dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
            inputs[i.name] = rng.random([d or default for d, default in zip(dims, (1, 3, 640, 1088))], np.float32)
        differences = [float(np.abs(a - b).max()) for a, b in zip(run(path, inputs), run(out_path, inputs))]
        print(f'{out_path}: largest difference of each output {[round(d, 4) for d in differences]}')


if __name__ == '__main__':
    main()
