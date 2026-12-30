# To generate engine files, run this script
# Then run deeptag_ros and see what specific int8 file name it wants (e.g. Searching for engine file with name: /home/ubuntu/.900RobotCode.readonly/zebROS_ws/src/deeptag_ros/models/arucotag_roi_detector.engine.NVIDIAGeForceRTX4060LaptopGPU.int8.4.4)
# ln -s arucotag_roi_detector_int8_batch4.engine aruco_roi_detector.engine.NVIDIAGeForceRTX4060LaptopGPU.int8.4.4

# Write <engine>.onnxcrc, the CRC-32 of the ONNX file the engine was built from.
# The C++ code uses it to detect an engine which is stale because the model has changed.
write_onnxcrc() { # onnx_file engine_file
    python3 -c 'import sys, zlib; print("%08x" % zlib.crc32(open(sys.argv[1], "rb").read()))' "$1" > "$2.onnxcrc"
}

# python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py arucotag_decoder.onnx --output arucotag_decoder.engine.$1.fp16.1.1 --fp16 --batch-size-min=1 --batch-size-max=1 --batch-size=1 --max-workspace-size=1073741824 
# python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py arucotag_decoder.onnx --output arucotag_decoder.engine.$1.fp16.2.2 --fp16 --batch-size-min=2 --batch-size-max=2 --batch-size=3 --max-workspace-size=1073741824
# python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py arucotag_decoder.onnx --output arucotag_decoder.engine.$1.fp16.3.3 --fp16 --batch-size-min=3 --batch-size-max=3 --batch-size=3 --max-workspace-size=1073741824
python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py arucotag_decoder.onnx --output arucotag_decoder.engine.$1.int8.1.1 --int8 --fp16 --batch-size-min=1 --batch-size-max=1 --batch-size=1 --max-workspace-size=1073741824 --calibration-file arucotag_decoder.calib && write_onnxcrc arucotag_decoder.onnx arucotag_decoder.engine.$1.int8.1.1
python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py arucotag_decoder.onnx --output arucotag_decoder.engine.$1.int8.2.2 --int8 --fp16 --batch-size-min=2 --batch-size-max=2 --batch-size=2 --max-workspace-size=1073741824 --calibration-file arucotag_decoder.calib && write_onnxcrc arucotag_decoder.onnx arucotag_decoder.engine.$1.int8.2.2
python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py arucotag_decoder.onnx --output arucotag_decoder.engine.$1.int8.3.3 --int8 --fp16 --batch-size-min=3 --batch-size-max=3 --batch-size=3 --max-workspace-size=1073741824 --calibration-file arucotag_decoder.calib && write_onnxcrc arucotag_decoder.onnx arucotag_decoder.engine.$1.int8.3.3
#python3 ~/900RobotCode/zebROS_ws/src/tf_object_detection/src/onnx_to_tensorrt.py arucotag_decoder.onnx --output arucotag_decoder_int8.engine --fp16 --int8 --batch-size-min=1 --batch-size-max=4 --batch-size=4 --max-workspace-size=1073741824 --dataset-path /home/ubuntu/tensorflow_workspace/2023Game/data/combined_88_test --calibration-file arucotag_decoder.calib
