# For TensorRT 10. With TensorRT 11 the code builds its engines from <model>_fp16.onnx, made by
# deeptag_ros/models/make_fp16_onnx.py, and these commands don't apply
# Build the engine files for the DeepTag decoder. The code also does this by itself the first time it runs
# usage: ./create_engine.sh <GPU name>    as it is in the "Searching for engine file with name" messages the code prints,
#        e.g. NVIDIAGeForceRTX3080Ti

# Write <engine>.onnxcrc, the CRC-32 of the ONNX file the engine was built from.
# The C++ code uses it to detect an engine which is stale because the model has changed.
write_onnxcrc() { # onnx_file engine_file
    python3 -c 'import sys, zlib; print("%08x" % zlib.crc32(open(sys.argv[1], "rb").read()))' "$1" > "$2.onnxcrc"
}

python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py apriltag_decoder_mono_2026.onnx --output apriltag_decoder_mono_2026.engine.$1.fp16.1.1 --fp16 --batch-size-min=1 --batch-size-max=1 --batch-size=1 --max-workspace-size=1073741824 && write_onnxcrc apriltag_decoder_mono_2026.onnx apriltag_decoder_mono_2026.engine.$1.fp16.1.1
python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py apriltag_decoder_mono_2026.onnx --output apriltag_decoder_mono_2026.engine.$1.fp16.2.2 --fp16 --batch-size-min=2 --batch-size-max=2 --batch-size=2 --max-workspace-size=1073741824 && write_onnxcrc apriltag_decoder_mono_2026.onnx apriltag_decoder_mono_2026.engine.$1.fp16.2.2
python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py apriltag_decoder_mono_2026.onnx --output apriltag_decoder_mono_2026.engine.$1.fp16.3.3 --fp16 --batch-size-min=3 --batch-size-max=3 --batch-size=3 --max-workspace-size=1073741824 && write_onnxcrc apriltag_decoder_mono_2026.onnx apriltag_decoder_mono_2026.engine.$1.fp16.3.3
