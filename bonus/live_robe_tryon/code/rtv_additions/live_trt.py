"""TensorRT for our own full-body garment models (RTV's recurrent pix2pixHD, RNNGenerator): one frame's step, with the
ConvLSTM's memory as explicit inputs and outputs, built into a 16-bit TensorRT engine.

- build(): exports the step to ONNX and builds the engine (a few minutes; the file is specific to the GPU model and
  the TensorRT version). The engine holds the weights, so each trained model needs its own:
      python live_trt.py <checkpoint name in rtv_ckpts> [--height 576 --width 432]
  writes rtv_ckpts/<name>/trt_step_<h>x<w>_fp16.engine.
- TrtStep: runs it; reset() clears the memory (as RNNGenerator.reset), __call__(x) does one frame and returns the
  network's output (1, 4, h, w), as RNNGenerator.inference_forward.
- use_tensorrt(viton_model, engine_path): makes an RTV InferenceModel run on the engine (forward and reset).

The memory stays in float32 between frames (as in RTV's eager inference, where the zero-initialised float32 state
promotes the cell's arithmetic to float32). Needs the TensorRT 10 Python packages in the rtv environment
(tensorrt-cu12-bindings, tensorrt-cu12-libs; module tensorrt_bindings).
"""
import argparse
import logging
import os

import torch
import torch.nn as nn

log = logging.getLogger("rtv-live")
INPUTS = ["x", "h0", "c0", "h1", "c1"]
OUTPUTS = ["out", "h0n", "c0n", "h1n", "c1n"]


class Step(nn.Module):
    """RNNGenerator.inference_forward for one frame, the ConvLSTM's two layers' memory passed in and out."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.encoder, self.decoder, self.cells = net.model_e, net.model_d, net.rnn_model.cells

    def forward(self, x, h0, c0, h1, c1):
        f = self.encoder(x)
        h0n, c0n = self.cells[0](f, h0, c0)
        h1n, c1n = self.cells[1](h0n, h1, c1)
        out = self.net.decode(h1n, x) if hasattr(self.net, "skip") else self.decoder(h1n)  # RNNSkipGenerator
        return out, h0n, c0n, h1n, c1n


def engine_path(ckpt_dir, height, width):
    return os.path.join(ckpt_dir, f"trt_step_{height}x{width}_fp16.engine")


def build(net, path, height=576, width=432, workspace_gib=4):
    import tensorrt_bindings as trt

    step = Step(net).eval().float().cuda()
    channels = net.rnn_model.cells[0].hidden_channels
    x = torch.zeros(1, net.model_e[1].in_channels, height, width, device="cuda")  # 6, or 9 with the garment's texture
    s = torch.zeros(1, channels, height // 2, width // 2, device="cuda")
    onnx_path = path.replace(".engine", ".onnx")
    with torch.no_grad():
        torch.onnx.export(step, (x, s, s, s, s), onnx_path, input_names=INPUTS, output_names=OUTPUTS, opset_version=17,
                          do_constant_folding=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError("TensorRT could not build the engine")
    with open(path, "wb") as fh:
        fh.write(data)
    os.remove(onnx_path)
    return path


class TrtStep:
    def __init__(self, path):
        import tensorrt_bindings as trt

        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(path, "rb").read())
        if self.engine is None:
            raise RuntimeError(f"could not load the TensorRT engine {path} (built for another GPU or TensorRT?)")
        self.context = self.engine.create_execution_context()
        shape = lambda name: tuple(self.engine.get_tensor_shape(name))
        self.x = torch.zeros(shape("x"), device="cuda")
        self.state = [torch.zeros(shape(n), device="cuda") for n in INPUTS[1:]]
        self.next_state = [torch.zeros_like(t) for t in self.state]
        self.out = torch.zeros(shape("out"), device="cuda")
        # TensorRT synchronises more on the default stream; high priority: before the human parser (live_parser.py)
        self.stream = torch.cuda.Stream(priority=-5)
        for name in INPUTS + OUTPUTS:
            if self.engine.get_tensor_dtype(name) != trt.DataType.FLOAT:
                raise RuntimeError(f"unexpected data type for {name}")

    def reset(self):
        for t in self.state:
            t.zero_()

    @torch.no_grad()
    def __call__(self, x):
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)  # x is ready, and the caller has finished reading the last output
        with torch.cuda.stream(self.stream):
            self.x.copy_(x)
            x.record_stream(self.stream)
            for name, t in zip(INPUTS, [self.x] + self.state):
                self.context.set_tensor_address(name, t.data_ptr())
            for name, t in zip(OUTPUTS, [self.out] + self.next_state):
                self.context.set_tensor_address(name, t.data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
        self.state, self.next_state = self.next_state, self.state  # this frame's memory is the next frame's input
        caller.wait_stream(self.stream)
        return self.out.clone()


def use_tensorrt(viton_model, path):
    """Run an RTV InferenceModel (pix2pixHD_RNN_RGBA) on a TensorRT engine of its generator."""
    step = TrtStep(path)
    rtv_reset = viton_model.reset

    def reset():
        rtv_reset()
        step.reset()

    viton_model.forward = step
    viton_model.reset = reset
    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="checkpoint folder in rtv_ckpts")
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--width", type=int, default=432)
    args = ap.parse_args()
    rtv = os.path.dirname(os.path.abspath(__file__))
    os.chdir(rtv)
    import sys

    sys.path.insert(0, rtv)
    import VITON.viton_fullbody_seq as seq

    textured = os.path.isfile(os.path.join(rtv, "rtv_ckpts", args.name, "garment_texture.png"))  # live_texture.py
    net = seq.make_pix2pix_model(args.name, input_nc=9 if textured else 6).netG.eval()
    path = engine_path(os.path.join(rtv, "rtv_ckpts", args.name), args.height, args.width)
    print("built", build(net, path, args.height, args.width))


if __name__ == "__main__":
    main()
