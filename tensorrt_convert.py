import torch
import os
import shutil
import tempfile
import hashlib
import json
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import comfy.model_base
import comfy.model_management
import comfy.quant_ops
import comfy.ldm.moss_image.model
import comfy.ldm.modules.attention

import tensorrt as trt
import folder_paths
from tqdm import tqdm

try:
    import ml_dtypes
    import modelopt.onnx.quantization as modelopt_onnx
except ImportError:
    modelopt_onnx = None

# add output directory to tensorrt search path
if "tensorrt" in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["tensorrt"][0].append(
        os.path.join(folder_paths.get_output_directory(), "tensorrt")
    )
    folder_paths.folder_names_and_paths["tensorrt"][1].add(".engine")
else:
    folder_paths.folder_names_and_paths["tensorrt"] = (
        [os.path.join(folder_paths.get_output_directory(), "tensorrt")],
        {".engine"},
    )

ONNX_OPSET = 18

class TQDMProgressMonitor(trt.IProgressMonitor):
    def __init__(self):
        trt.IProgressMonitor.__init__(self)
        self._active_phases = {}
        self._step_result = True
        self.max_indent = 5

    def phase_start(self, phase_name, parent_phase, num_steps):
        leave = False
        try:
            if parent_phase is not None:
                nbIndents = (
                    self._active_phases.get(parent_phase, {}).get(
                        "nbIndents", self.max_indent
                    )
                    + 1
                )
                if nbIndents >= self.max_indent:
                    return
            else:
                nbIndents = 0
                leave = True
            self._active_phases[phase_name] = {
                "tq": tqdm(
                    total=num_steps, desc=phase_name, leave=leave, position=nbIndents
                ),
                "nbIndents": nbIndents,
                "parent_phase": parent_phase,
            }
        except KeyboardInterrupt:
            # The phase_start callback cannot directly cancel the build, so request the cancellation from within step_complete.
            _step_result = False

    def phase_finish(self, phase_name):
        try:
            if phase_name in self._active_phases.keys():
                self._active_phases[phase_name]["tq"].update(
                    self._active_phases[phase_name]["tq"].total
                    - self._active_phases[phase_name]["tq"].n
                )

                parent_phase = self._active_phases[phase_name].get("parent_phase", None)
                while parent_phase is not None:
                    self._active_phases[parent_phase]["tq"].refresh()
                    parent_phase = self._active_phases[parent_phase].get(
                        "parent_phase", None
                    )
                if (
                    self._active_phases[phase_name]["parent_phase"]
                    in self._active_phases.keys()
                ):
                    self._active_phases[
                        self._active_phases[phase_name]["parent_phase"]
                    ]["tq"].refresh()
                del self._active_phases[phase_name]
            pass
        except KeyboardInterrupt:
            _step_result = False

    def step_complete(self, phase_name, step):
        try:
            if phase_name in self._active_phases.keys():
                self._active_phases[phase_name]["tq"].update(
                    step - self._active_phases[phase_name]["tq"].n
                )
            return self._step_result
        except KeyboardInterrupt:
            # There is no need to propagate this exception to TensorRT. We can simply cancel the build.
            return False


# The wrappers mirror the call comfy.model_base makes: the diffusion model gets the
# model native timestep and the inputs listed in the engine, in engine order.
class UNET_EXPORT(torch.nn.Module):
    def __init__(self, unet, transformer_options, pass_y):
        super().__init__()
        self.unet = unet
        self.transformer_options = transformer_options
        self.pass_y = pass_y

    def forward(self, x, timesteps, context, y=None):
        if self.pass_y:
            return self.unet(x, timesteps, context, y, transformer_options=self.transformer_options)
        return self.unet(x, timesteps, context, transformer_options=self.transformer_options)

class SVD_UNET_EXPORT(torch.nn.Module):
    def __init__(self, unet, transformer_options, num_video_frames):
        super().__init__()
        self.unet = unet
        self.transformer_options = transformer_options
        self.num_video_frames = num_video_frames

    def forward(self, x, timesteps, context, y):
        return self.unet(x, timesteps, context, y, num_video_frames=self.num_video_frames, transformer_options=self.transformer_options)

class FLUX_EXPORT(torch.nn.Module):
    def __init__(self, unet, transformer_options, pass_guidance):
        super().__init__()
        self.unet = unet
        self.transformer_options = transformer_options
        self.pass_guidance = pass_guidance

    def forward(self, x, timestep, context, y, guidance):
        if self.pass_guidance:
            return self.unet(x, timestep, context, y=y, guidance=guidance, transformer_options=self.transformer_options)
        return self.unet(x, timestep, context, y=y, transformer_options=self.transformer_options)

class LUMINA_EXPORT(torch.nn.Module):
    def __init__(self, unet, transformer_options):
        super().__init__()
        self.unet = unet
        self.transformer_options = transformer_options

    def forward(self, x, timesteps, context):
        return self.unet(x, timesteps, context, 0, transformer_options=self.transformer_options)

class QWEN_EXPORT(torch.nn.Module):
    def __init__(self, unet, transformer_options):
        super().__init__()
        self.unet = unet
        self.transformer_options = transformer_options

    def forward(self, x, timestep, context, attention_mask):
        return self.unet(x, timestep, context, attention_mask=attention_mask, transformer_options=self.transformer_options)

class PIXART_EXPORT(torch.nn.Module):
    def __init__(self, unet, transformer_options):
        super().__init__()
        self.unet = unet
        self.transformer_options = transformer_options

    def forward(self, x, timesteps, context, c_size=None, c_ar=None):
        return self.unet(x, timesteps, context, c_size=c_size, c_ar=c_ar, transformer_options=self.transformer_options)

class FLUX3_EXPORT(torch.nn.Module):
    def __init__(self, unet, transformer_options):
        super().__init__()
        self.unet = unet
        self.transformer_options = transformer_options

    def forward(self, x, timestep, context):
        return self.unet(x, timestep, context, transformer_options=self.transformer_options)


# Describes one model family: a wrapper factory, the tensor inputs, how many conditioning
# tokens one "context" unit holds, the dynamic axes of each input and whether the batch axis is frames.
# CLIP text encoders pad to 77 tokens; every other text encoder in ComfyUI passes the true token count,
# so for those families one unit is one token. Flux 3 pads to 80 tokens and stacks 8 hidden layers.
class ModelSpec:
    def __init__(self, wrapper, inputs, axes, is_video=False, time_range=1000.0, context_len=(1, 1)):
        self.wrapper = wrapper
        self.inputs = inputs  # list of (name, shape) for a (batch, height, width, context) point
        self.context_len = context_len  # (min, base) tokens per context unit
        self.axes = axes
        self.is_video = is_video
        self.time_range = time_range  # range of the timestep input

# comfy.model_base hands these to the diffusion model as float32 whatever the weight dtype is.
FLOAT32_INPUTS = ("timesteps", "timestep", "guidance")

def _model_spec(model, unet, num_video_frames):
    mb = comfy.model_base
    cfg = model.model_config.unet_config
    lf = model.latent_format
    scale = lf.spacial_downscale_ratio
    channels = cfg.get("in_channels", lf.latent_channels)
    time_axes = {0: "batch"}
    x_axes = {0: "batch", 2: "height", 3: "width"}
    context_axes = {0: "batch", 1: "num_embeds"}

    def latent_shape(b, h, w, c):
        return (b, lf.latent_channels, h // scale, w // scale)

    def time_shape(b, h, w, c):
        return (b,)

    def context_shape(dim):
        return lambda b, h, w, c: (b, c, dim)

    if cfg.get("use_temporal_resblock", False):  # SVD
        return ModelSpec(
            lambda unet, to: SVD_UNET_EXPORT(unet, to, num_video_frames),
            [("x", lambda b, h, w, c: (b, channels, h // scale, w // scale)),
             ("timesteps", time_shape),
             ("context", context_shape(cfg["context_dim"])),
             ("y", lambda b, h, w, c: (b, cfg["adm_in_channels"]))],
            context_len=(1, 1),
            axes={"x": x_axes, "timesteps": time_axes, "context": context_axes, "y": time_axes},
            is_video=True,
        )
    unsupported = (mb.LongCatImage, mb.QwenImage21, mb.HiDream, mb.HiDreamO1, mb.HunyuanImage21,
                   mb.SenseNovaU15, mb.StableCascade_B, mb.StableCascade_C)
    if isinstance(model, unsupported):  # their forward branches on per batch state, kv caches or needs inputs this node has no rule for
        return None
    if isinstance(model, (mb.Flux3, mb.MOSSImage)):
        if cfg.get("flow_map", False):
            return None  # reads the sigma schedule from transformer_options every step
        if isinstance(model, mb.MOSSImage):
            context_dim = 4096  # text_dim, never overridden by the detection
        else:
            context_dim = unet.txt_in.weight.shape[1]
        return ModelSpec(
            FLUX3_EXPORT,
            [("x", latent_shape), ("timestep", time_shape), ("context", context_shape(context_dim))],
            axes={"x": x_axes, "timestep": time_axes, "context": context_axes},
            context_len=(80, 80) if isinstance(model, mb.Flux3) else (1, 1),  # the Flux 3 tokenizer pads the text to 80 tokens
        )
    if isinstance(model, mb.Chroma):  # subclass of Flux but takes no vector input
        return ModelSpec(
            lambda unet, to: FLUX_EXPORT(unet, to, True),
            [("x", latent_shape), ("timestep", time_shape), ("context", context_shape(cfg["context_in_dim"])), ("guidance", time_shape)],
            {"x": x_axes, "timestep": time_axes, "context": context_axes, "guidance": time_axes},
        )
    if isinstance(model, mb.Flux):
        inputs = [("x", latent_shape), ("timestep", time_shape), ("context", context_shape(cfg["context_in_dim"]))]
        axes = {"x": x_axes, "timestep": time_axes, "context": context_axes}
        if cfg.get("vec_in_dim", 0) > 0:
            inputs.append(("y", lambda b, h, w, c: (b, cfg["vec_in_dim"])))
            axes["y"] = time_axes
        if getattr(unet, "guidance_embed", True):
            inputs.append(("guidance", time_shape))
            axes["guidance"] = time_axes
        return ModelSpec(lambda unet, to: FLUX_EXPORT(unet, to, "guidance" in axes), inputs, axes=axes)
    if isinstance(model, mb.PixArt):
        inputs = [("x", lambda b, h, w, c: (b, channels, h // scale, w // scale)),
                  ("timesteps", time_shape),
                  ("context", context_shape(4096))]  # caption_channels, never overridden by the detection
        axes = {"x": x_axes, "timesteps": time_axes, "context": context_axes}
        if getattr(unet, "micro_conditioning", True):
            inputs += [("c_size", lambda b, h, w, c: (b, 2)), ("c_ar", lambda b, h, w, c: (b, 1))]
            axes["c_size"] = time_axes
            axes["c_ar"] = time_axes
        return ModelSpec(PIXART_EXPORT, inputs, axes=axes)
    if isinstance(model, mb.Lumina2):
        return ModelSpec(
            LUMINA_EXPORT,
            [("x", latent_shape), ("timesteps", time_shape), ("context", context_shape(cfg["cap_feat_dim"]))],
            {"x": x_axes, "timesteps": time_axes, "context": context_axes},
            time_range=1.0,  # the model scales the timestep by 1000 itself
        )
    if isinstance(model, mb.QwenImage):
        return ModelSpec(
            QWEN_EXPORT,
            [("x", latent_shape), ("timestep", time_shape),
             ("context", context_shape(unet.txt_norm.weight.shape[0])), ("attention_mask", lambda b, h, w, c: (b, c))],
            {"x": x_axes, "timestep": time_axes, "context": context_axes, "attention_mask": context_axes},
        )
    if isinstance(model, mb.BaseModel):  # SD1.x/SD2.x/SDXL/SD3/AuraFlow
        if isinstance(model, mb.AuraFlow):
            context_dim = cfg["cond_seq_dim"]
            context_len = (1, 1)
            y_dim = 0
        elif isinstance(model, mb.SD3):
            context_dim = cfg["context_dim"]
            if cfg.get("context_embedder_config") is not None:
                context_dim = cfg["context_embedder_config"]["params"]["in_features"]
            # SD3 uses 77 or 154 tokens depending on which text encoders are connected
            context_len = (77, 154)
            y_dim = 2048
        else:
            if "context_dim" not in cfg:  # the other BaseModel families take inputs this node has no rule for
                return None
            context_dim = cfg["context_dim"]
            context_len = (77, 77)
            y_dim = model.adm_channels or 0
        inputs = [("x", lambda b, h, w, c: (b, channels, h // scale, w // scale)),
                  ("timesteps", time_shape),
                  ("context", context_shape(context_dim))]
        axes = {"x": x_axes, "timesteps": time_axes, "context": context_axes}
        if y_dim > 0:
            inputs.append(("y", lambda b, h, w, c: (b, y_dim)))
            axes["y"] = time_axes
        return ModelSpec(lambda unet, to: UNET_EXPORT(unet, to, "y" in axes), inputs, axes=axes, context_len=context_len)
    return None


def _int(default, min, max, step=1, tooltip=None):
    options = {"default": default, "min": min, "max": max, "step": step}
    if tooltip is not None:
        options["tooltip"] = tooltip
    return ("INT", options)


CONTEXT_TOOLTIPS = {
    "min": "Lowest text length the engine accepts, in context units: 77 tokens for UNet models (SD, SDXL), single tokens for transformer models.",
    "opt": "Text length the engine is optimized for, in context units: 77 tokens for UNet models (SD, SDXL), single tokens for transformer models.",
    "max": "Highest text length the engine accepts, in context units: 77 tokens for UNet models (SD, SDXL), single tokens for transformer models.",
}

def _context_int(name):
    return _int(1, 1, 8192, tooltip=CONTEXT_TOOLTIPS[name])


ONNX_DTYPE = {torch.float16: TensorProto.FLOAT16, torch.bfloat16: TensorProto.BFLOAT16, torch.float32: TensorProto.FLOAT}


def _rms_norm_export(input, normalized_shape, weight=None, eps=None):
    # torch 2.13 traces F.rms_norm to aten._fused_rms_norm, which has no ONNX implementation
    dims = list(range(-len(normalized_shape), 0))
    if eps is None:
        eps = torch.finfo(torch.float32).eps
    dtype = input.dtype
    x = input.float() if dtype in (torch.float16, torch.bfloat16) else input
    out = (x * torch.rsqrt(x.pow(2).mean(dims, keepdim=True) + eps)).to(dtype)
    if weight is not None:
        out = out * weight
    return out


def _einsum_export(equation, *operands):
    # make the dtype promotion of mixed inputs explicit, the exporter leaves them uncast and ONNX rejects the node
    if any(not isinstance(operand, torch.Tensor) for operand in operands):
        return _torch_einsum(equation, *operands)
    dtype = operands[0].dtype
    for operand in operands[1:]:
        dtype = torch.promote_types(dtype, operand.dtype)
    return _torch_einsum(equation, *(operand.to(dtype) for operand in operands))


_torch_einsum = torch.einsum


def _moss_rope_export(self, h, w, text_len, device, transformer_options={}, ref_shapes=(), f_offset=0):
    # MOSSImage.rope without the in place slice writes: the ONNX converter miscompiles those
    rope_options = transformer_options.get("rope_options", {})
    scales = (1.0, 1.0, rope_options.get("scale_y", 1.0), rope_options.get("scale_x", 1.0))
    shift_t = rope_options.get("shift_t", 0.0)
    shift_y = rope_options.get("shift_y", 0.0)
    shift_x = rope_options.get("shift_x", 0.0)

    n_img = h * w
    idx = torch.arange(n_img, device=device, dtype=torch.float32)
    # the text column is added to zeros instead of torch.full(float(text_len)): text_len can be a symbolic size
    img = torch.stack([
        torch.zeros(n_img, device=device, dtype=torch.float32),
        torch.zeros(n_img, device=device, dtype=torch.float32) + (text_len + f_offset + shift_t),
        (torch.div(idx, w, rounding_mode="floor") - (h - 1) / 2) * float(scales[2] != 0) + shift_y,
        (torch.remainder(idx, w) - (w - 1) / 2) * float(scales[3] != 0) + shift_x,
    ], dim=-1)
    txt = torch.stack([
        torch.zeros(text_len, device=device, dtype=torch.float32),
        torch.arange(text_len, device=device, dtype=torch.float32) + f_offset,
        torch.zeros(text_len, device=device, dtype=torch.float32),
        torch.zeros(text_len, device=device, dtype=torch.float32),
    ], dim=-1)
    ids = torch.cat([img, txt], dim=0).unsqueeze(0)
    for i, (rh, rw) in enumerate(ref_shapes):
        ridx = torch.arange(rh * rw, device=device, dtype=torch.float32)
        ref = torch.stack([
            torch.full((rh * rw,), float(i + 1), device=device, dtype=torch.float32),
            torch.zeros(rh * rw, device=device, dtype=torch.float32),
            (torch.div(ridx, rw, rounding_mode="floor") - (rh - 1) / 2),
            (torch.remainder(ridx, rw) - (rw - 1) / 2),
        ], dim=-1)
        ids = torch.cat([ids, ref.unsqueeze(0)], dim=1)
    rope = comfy.ldm.flux.math.rope
    dims = self.rope_axes_dim
    pe = torch.cat([rope(ids[..., i], d, 10000 * (s or 1.0) ** (-d / (d - 2)))
                    for i, (d, s) in enumerate(zip(dims, scales))], dim=-3)
    if len(ref_shapes) > 0:
        start = n_img + text_len
        pe[:, start:] = torch.cat([rope(ids[:, start:, i], d, 10000)
                                   for i, d in enumerate(dims)], dim=-3)
    return pe.unsqueeze(1).transpose(1, 2).contiguous()


def _upcast_instance_norm(onnx_path, dtype):
    """Computes every InstanceNormalization in fp32, in place, and returns how many were changed.

    With dynamic height/width TensorRT builds the group norm chains of UNets into kernels that
    output NaN at every shape; computing them in fp32 avoids that.
    """
    model = onnx.load(onnx_path, load_external_data=False)
    graph = model.graph
    norms = [node for node in graph.node if node.op_type == "InstanceNormalization"]
    if not norms:
        return 0
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    fp32_copies = {}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def fp32(name):
        if name not in fp32_copies:
            tensor = onnx.TensorProto()
            tensor.CopyFrom(initializers[name])
            if tensor.data_location == TensorProto.EXTERNAL:
                onnx.load_external_data_for_tensor(tensor, os.path.dirname(onnx_path))
            fp32_copies[name] = numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), name + "_fp32")
            graph.initializer.append(fp32_copies[name])
        return name + "_fp32"

    nodes = []
    changed = 0
    for node in graph.node:
        if node.op_type != "InstanceNormalization":
            nodes.append(node)
            continue
        output = node.output[0]
        fp32_output = output + "_norm_fp32"
        eps = next(attr.f for attr in node.attribute if attr.name == "epsilon")
        norm = onnx.helper.make_node("InstanceNormalization", [output + "_cast_in", fp32(node.input[1]), fp32(node.input[2])], [fp32_output], name=node.name, epsilon=eps)
        nodes.append(onnx.helper.make_node("Cast", [node.input[0]], [output + "_cast_in"], to=TensorProto.FLOAT, name=node.name + "_cast_in"))
        nodes.append(norm)
        nodes.append(onnx.helper.make_node("Cast", [fp32_output], [output + "_cast_out"], to=ONNX_DTYPE[dtype], name=node.name + "_cast_out"))
        for consumer in consumers.get(output, []):
            for i, name in enumerate(consumer.input):
                if name == output:
                    consumer.input[i] = output + "_cast_out"
        for graph_output in graph.output:
            if graph_output.name == output:
                graph_output.name = output + "_cast_out"
        changed += 1
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    onnx.save(model, onnx_path)
    return changed


def _snapshot_weights(unet):
    # What the export changes on the model: parameter data (device and dtype), expanded quantized weights and cast
    # buffers. _restore_weights puts it back, the model has to be the same after the node as before.
    params = [(param, param.data) for param in unet.parameters()]
    modules = []
    for module in unet.modules():
        tensors = {name: value for name, value in module.__dict__.items() if isinstance(value, torch.Tensor)}
        modules.append((module, dict(module._parameters), dict(module._buffers), tensors))
    return params, modules


def _restore_weights(snapshot):
    params, modules = snapshot
    for module, parameters, buffers, tensors in modules:
        module._parameters.clear()
        module._parameters.update(parameters)
        module._buffers.clear()
        module._buffers.update(buffers)
        for name, value in tensors.items():
            module.__dict__[name] = value
    for param, data in params:
        param.data = data


def _weights_map(onnx_path, weights):
    """Finds the ONNX initializer that holds each weight, by content: constant folding renames some weights and
    stores others transposed or reshaped. TensorRT exposes the engine weights under the initializer names.
    `weights` are the dense tensors the ONNX was exported from.
    Returns {weight key: [initializer name or None, weight shape, initializer shape, permutation or None, digest]}.
    """
    graph = onnx.load(onnx_path, load_external_data=False).graph
    used = {name for node in graph.node for name in node.input}
    torch_dtypes = {torch_dtype for torch_dtype, onnx_dtype in ONNX_DTYPE.items()
                    if any(t.data_type == onnx_dtype and t.name in used for t in graph.initializer)}
    by_bytes = {}
    mapped = {}
    for key, tensor in weights.items():
        mapped[key] = [None, list(tensor.shape), None, None, None]
        if not tensor.is_floating_point():
            continue
        tensor = tensor.detach().cpu()
        for torch_dtype in torch_dtypes:
            for perm in [None] if tensor.ndim < 2 else [None, list(reversed(range(tensor.ndim)))]:
                flat = (tensor if perm is None else tensor.permute(*perm)).to(torch_dtype)
                by_bytes.setdefault(hashlib.sha1(flat.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest(), []).append((key, perm))
    taken = set()
    duplicated = set()
    files = {}
    try:
        for initializer in graph.initializer:
            if initializer.name not in used or initializer.data_type not in ONNX_DTYPE.values():
                continue
            if initializer.data_location == TensorProto.EXTERNAL:
                external = {e.key: e.value for e in initializer.external_data}
                location = os.path.join(os.path.dirname(onnx_path), external["location"])
                if location not in files:
                    files[location] = open(location, "rb")
                files[location].seek(int(external["offset"]))
                raw = files[location].read(int(external["length"]))
            else:
                raw = initializer.raw_data
            digest = hashlib.sha1(raw).hexdigest()
            same = by_bytes.get(digest, [])
            candidates = [c for c in same if c[0] not in taken]
            if not candidates:
                for key in {c[0] for c in same}:  # the weight is in the graph a second time, changing one copy would be wrong
                    mapped[key][0] = None
                    duplicated.add(key)
                continue
            if len({c[0] for c in candidates}) > 1:  # identical tensors: the initializer name tells them apart when it was kept
                candidates = [c for c in candidates if initializer.name in (c[0], "unet." + c[0])]
            if not candidates:
                continue
            key, perm = min(candidates, key=lambda c: c[1] is not None)  # the plain layout when both give the same bytes
            mapped[key] = [initializer.name, mapped[key][1], list(initializer.dims), perm, digest]
            taken.add(key)
    finally:
        for f in files.values():
            f.close()
    print("Mapped {} of {} weights to engine weights{}".format(
        sum(entry[0] is not None for entry in mapped.values()), len(mapped),
        ", {} of them are in the graph twice and stay fixed".format(len(duplicated)) if duplicated else ""))
    return mapped


class TRT_MODEL_CONVERSION_BASE:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.timing_cache_path = os.path.normpath(
            os.path.join(os.path.join(os.path.dirname(os.path.realpath(__file__)), "timing_cache.trt"))
        )

    RETURN_TYPES = ()
    FUNCTION = "convert"
    OUTPUT_NODE = True
    CATEGORY = "TensorRT"

    PRECISIONS = ["auto", "fp16", "bf16", "fp32"]
    DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    QUANTIZE_MODES = ["none", "int8", "fp8"]

    @classmethod
    def _common_inputs(s):
        return {
            "precision": (s.PRECISIONS, {"default": "auto", "tooltip": "Weight dtype of the exported graph. TensorRT 11 networks are strongly typed, so this is the engine precision. auto keeps the dtype the model was loaded in."}),
            "quantize": (s.QUANTIZE_MODES, {"default": "none", "tooltip": "Explicit Q/DQ quantization of the exported graph with NVIDIA Model Optimizer, on top of the weight dtype. int8 uses entropy calibration (max on failure), fp8 uses max calibration. fp8 measured clearly more accurate than int8 at a similar engine size."}),
            "calibration_samples": ("INT", {"default": 16, "min": 1, "max": 256, "tooltip": "Number of synthetic samples used to calibrate the quantization ranges: noisy latents spread over the noise schedule, each paired with its timestep, and unit normal conditioning."}),
            "tf32": ("BOOLEAN", {"default": True, "tooltip": "Allow TensorFloat-32 for the fp32 parts of the network, TensorRT has it on by default. Off computes them in strict fp32."}),
            "refittable": ("BOOLEAN", {"default": False, "tooltip": "Build the engine so that the TensorRT Loader can change its weights, which is how LoRAs are applied to it. Costs about 7% speed on Stable Diffusion 1.5. Not available for INT8 or FP8 engines."}),
        }

    @classmethod
    def INPUT_TYPES(s):
        raise NotImplementedError

    def _quantize(self, onnx_path, mode, method, calibration_data, dtype, weight_bytes, output_path):
        # onnxruntime has no bf16 kernels on the CPU EP, calibrate on the GPU whenever the graph fits in VRAM
        free = comfy.model_management.get_free_memory(comfy.model_management.get_torch_device())
        device = comfy.model_management.get_torch_device()
        eps = ["cuda:{}".format(device.index if device.index is not None else torch.cuda.current_device()), "cpu"] if weight_bytes + (weight_bytes >> 3) + (1 << 29) < free else ["cpu"]
        modelopt_onnx.quantize(
            onnx_path,
            quantize_mode=mode,
            calibration_method=method,
            calibration_data=calibration_data,
            calibration_eps=eps,
            high_precision_dtype="bf16" if dtype == torch.bfloat16 else "fp16",
            output_path=output_path,
            log_level="WARNING",
        )

    def _calibration_data(self, model, spec, shapes, samples, dtype):
        # noisy latents across the whole noise schedule, each paired with its timestep
        noise = torch.linspace(0.02, 0.99, samples).view(-1, *([1] * (len(shapes["x"]) - 1)))
        latent = torch.randn((samples,) + tuple(shapes["x"][1:])) / model.latent_format.scale_factor
        data = {}
        for name, _ in spec.inputs:
            shape = (samples,) + tuple(shapes[name][1:])
            if name == "x":
                t = (1 - noise).sqrt() * latent + noise.sqrt() * torch.randn_like(latent)
            elif name in ("timesteps", "timestep"):
                t = noise.view(samples) * spec.time_range
            elif name == "attention_mask":
                t = torch.ones(shape)
            elif name == "c_size":  # height and width of the image in pixels
                latent_hw = shapes["x"][-2:]
                t = torch.tensor([[latent_hw[0] * model.latent_format.spacial_downscale_ratio, latent_hw[1] * model.latent_format.spacial_downscale_ratio]]).expand(shape)
            elif name == "c_ar":
                latent_hw = shapes["x"][-2:]
                t = torch.full(shape, latent_hw[0] / latent_hw[1])
            elif name == "guidance":
                t = torch.rand(shape) * 4
            else:
                t = torch.randn(shape)
            t = t.to(torch.float32 if name in FLOAT32_INPUTS else dtype)
            if t.dtype == torch.bfloat16:
                data[name] = t.view(torch.uint8).numpy().view(ml_dtypes.bfloat16)
            else:
                data[name] = t.numpy()
        return data

    # Sets up the builder to use the timing cache file, and creates it if it does not already exist
    def _setup_timing_cache(self, config: trt.IBuilderConfig):
        buffer = b""
        if os.path.exists(self.timing_cache_path):
            with open(self.timing_cache_path, mode="rb") as timing_cache_file:
                buffer = timing_cache_file.read()
            print("Read {} bytes from timing cache.".format(len(buffer)))
        else:
            print("No timing cache found; Initializing a new one.")
        timing_cache: trt.ITimingCache = config.create_timing_cache(buffer)
        config.set_timing_cache(timing_cache, ignore_mismatch=True)

    # Saves the config's timing cache to file
    def _save_timing_cache(self, config: trt.IBuilderConfig):
        timing_cache: trt.ITimingCache = config.get_timing_cache()
        with open(self.timing_cache_path, "wb") as timing_cache_file:
            timing_cache_file.write(memoryview(timing_cache.serialize()))

    def _convert(
        self,
        model,
        filename_prefix,
        precision,
        quantize,
        calibration_samples,
        tf32,
        refittable,
        batch_size_min,
        batch_size_opt,
        batch_size_max,
        height_min,
        height_opt,
        height_max,
        width_min,
        width_opt,
        width_max,
        context_min,
        context_opt,
        context_max,
        num_video_frames,
        is_static: bool,
    ):
        unet = model.model.diffusion_model
        spec = _model_spec(model.model, unet, num_video_frames)
        if spec is None:
            print("ERROR: model not supported.")
            return ()
        # The engine holds the checkpoint weights. LoRAs and other patches are applied by the loader, which refits the engine.
        if model.patches or model.weight_wrapper_patches or any(k.partition(".")[0] == "diffusion_model" for k in model.object_patches):
            raise ValueError("The engine is exported from the plain checkpoint weights. Connect LoRA and model patch nodes to the output of the TensorRT Loader instead of this node.")

        # fp8/fp4 weights are cast on the fly by comfy, the exported graph needs dense weights in the compute dtype.
        # comfy casts fp8 e5m2 to fp32: bf16 has the same exponent range and is the only dense dtype that fits a 12B model.
        weight_dtype = next(unet.parameters()).dtype
        dtype = model.model.manual_cast_dtype or weight_dtype
        if weight_dtype.is_floating_point and weight_dtype.itemsize == 1:
            dtype = torch.bfloat16
        if precision != "auto":
            dtype = self.DTYPES[precision]
        refittable = refittable and quantize == "none"  # a quantized engine keeps the scales of the checkpoint weights

        comfy.model_management.unload_all_models()  # unpatches the clones of this model, the snapshot has to see the checkpoint weights
        saved_weights = _snapshot_weights(unet)  # the export must not leave the model expanded or in another dtype
        output_onnx = None
        try:
            # comfy quantized weights (QuantizedTensor) only dequantize inside their own kernels, which have no ONNX form
            quantized_tensor = getattr(comfy.quant_ops, "QuantizedTensor", ())
            for module in unet.modules():
                weight = getattr(module, "weight", None)
                if isinstance(weight, quantized_tensor):
                    module.weight = torch.nn.Parameter(weight.dequantize().to(dtype), requires_grad=False)

            device = comfy.model_management.get_torch_device()
            weight_bytes = sum(p.numel() for p in unet.parameters()) * torch.empty((), dtype=dtype).element_size()
            if weight_bytes + (4 << 30) > comfy.model_management.get_free_memory(device):  # tracing needs headroom beyond the weights
                device = torch.device("cpu")
            unet.to(device=device, dtype=dtype)
            unet.eval()
            print("Exporting {} in {} on {} ({:.1f} GiB of weights)".format(type(unet).__name__, dtype, device, weight_bytes / 2**30))

            if spec.is_video:  # the engine batch is frames * batch
                batch_size_min = num_video_frames * batch_size_min
                batch_size_opt = num_video_frames * batch_size_opt
                batch_size_max = num_video_frames * batch_size_max

            transformer_options = model.model_options['transformer_options'].copy()
            export_model = spec.wrapper(unet, transformer_options)
            export_model.eval()
            context_unit_min, context_unit = spec.context_len
            if context_unit == 1:  # the text length of these models is the token count: pick a usual range when the inputs are left at 1
                if is_static and context_opt == 1:
                    context_opt = 256
                elif not is_static and (context_min, context_opt, context_max) == (1, 1, 1):
                    context_min, context_opt, context_max = 8, 256, 512
            if is_static:
                print("The engine takes {} text tokens".format(context_opt * context_unit))
            else:
                print("The engine takes {} to {} text tokens, {} work best".format(
                    context_min * context_unit_min, context_max * context_unit, context_opt * context_unit))
            input_names = [name for name, _ in spec.inputs]

            def shapes(batch, height, width, context):
                return {name: fn(batch, height, width, context) for name, fn in spec.inputs}

            inputs_shapes_min = shapes(batch_size_min, height_min, width_min, context_min * context_unit_min)
            inputs_shapes_opt = shapes(batch_size_opt, height_opt, width_opt, context_opt * context_unit)
            inputs_shapes_max = shapes(batch_size_max, height_max, width_max, context_max * context_unit)

            # the system temp dir: the ONNX of a large model is many GB and the ComfyUI dir may be on a slow mount
            output_onnx = os.path.join(tempfile.mkdtemp(prefix="comfyui_tensorrt_"), "model.onnx")
            export_inputs = tuple(
                torch.zeros(inputs_shapes_opt[name], device=device, dtype=torch.float32 if name in FLOAT32_INPUTS else dtype)
                for name in input_names
            )
            # routes the comfy_kitchen fused ops (adaln, rope, ...) to their plain torch implementations, the fused
            # ops are custom ops that have no ONNX representation
            # the attention kernels a checkpoint selects (comfy_kitchen int8/sol) have no ONNX form, export scaled_dot_product_attention
            fused_attention = [m for m in unet.modules() if isinstance(m, comfy.ldm.modules.attention.ComfyAttention) and m.function is not None]
            attention_functions = [m.function for m in fused_attention]
            in_training = comfy.model_management.in_training
            comfy.model_management.in_training = True
            rms_norm, torch_rms_norm, einsum = torch.nn.functional.rms_norm, torch.rms_norm, torch.einsum
            torch.nn.functional.rms_norm = torch.rms_norm = _rms_norm_export
            torch.einsum = _einsum_export
            for module in fused_attention:
                module.function = None
            moss_rope = comfy.ldm.moss_image.model.MOSSImage.rope
            comfy.ldm.moss_image.model.MOSSImage.rope = _moss_rope_export
            try:
                torch.onnx.export(
                    export_model,
                    export_inputs,
                    output_onnx,
                    dynamo=True,
                    verbose=False,
                    input_names=input_names,
                    output_names=["h"],
                    opset_version=ONNX_OPSET,
                    dynamic_axes=spec.axes,
                    external_data=True,
                )
            finally:
                comfy.model_management.in_training = in_training
                torch.nn.functional.rms_norm, torch.rms_norm, torch.einsum = rms_norm, torch_rms_norm, einsum
                for module, function in zip(fused_attention, attention_functions):
                    module.function = function
                comfy.ldm.moss_image.model.MOSSImage.rope = moss_rope
            export_weights = unet.state_dict()  # dense and in the export dtype: what the engine is built from
            del export_inputs, export_model

            if not is_static and (height_min != height_max or width_min != width_max):
                changed = _upcast_instance_norm(output_onnx, dtype)
                if changed:
                    print("Computing {} group norms in fp32: TensorRT outputs NaN for them in engines with a dynamic height or width.".format(changed))

            # the map has to be read from the ONNX, the loader cannot read weights back from the engine
            weights = _weights_map(output_onnx, export_weights) if refittable else None
            del export_weights
            _restore_weights(saved_weights)  # releases the copy on the export device
            comfy.model_management.soft_empty_cache()

            if quantize != "none":
                if modelopt_onnx is None:
                    raise RuntimeError("INT8/FP8 export needs NVIDIA Model Optimizer: pip install 'nvidia-modelopt[onnx]'")
                quantized_onnx = os.path.splitext(output_onnx)[0] + ".{}.onnx".format(quantize)
                calibration_data = self._calibration_data(model.model, spec, inputs_shapes_opt, calibration_samples, dtype)
                # fp8 entropy calibration fails with "Too many bins for data range"
                method = "entropy" if quantize == "int8" else "max"
                try:
                    self._quantize(output_onnx, quantize, method, calibration_data, dtype, weight_bytes, quantized_onnx)
                except ValueError as e:
                    if method == "max":
                        raise
                    print("INT8 entropy calibration failed ({}), falling back to max calibration".format(e))
                    self._quantize(output_onnx, quantize, "max", calibration_data, dtype, weight_bytes, quantized_onnx)
                os.remove(output_onnx)
                output_onnx = quantized_onnx

            # TRT conversion starts here. Networks are strongly typed: the precision comes from the ONNX tensor types.
            logger = trt.Logger(trt.Logger.INFO)
            builder = trt.Builder(logger)

            network = builder.create_network(0)
            parser = trt.OnnxParser(network, logger)
            success = parser.parse_from_file(output_onnx)
            for idx in range(parser.num_errors):
                print(parser.get_error(idx))

            if not success:
                print("ONNX load ERROR")
                return ()

            config = builder.create_builder_config()
            if tf32:
                config.set_flag(trt.BuilderFlag.TF32)
            else:
                config.clear_flag(trt.BuilderFlag.TF32)  # TensorRT enables TF32 by default
            if refittable:
                config.set_flag(trt.BuilderFlag.REFIT)
            profile = builder.create_optimization_profile()
            self._setup_timing_cache(config)
            config.progress_monitor = TQDMProgressMonitor()

            for k in range(len(input_names)):
                profile.set_shape(
                    input_names[k],
                    inputs_shapes_min[input_names[k]],
                    inputs_shapes_opt[input_names[k]],
                    inputs_shapes_max[input_names[k]],
                )

            config.add_optimization_profile(profile)

            engine_kind = str(dtype).removeprefix("torch.") + ("-" + quantize if quantize != "none" else "")
            if is_static:
                filename_prefix = "{}_${}".format(
                    filename_prefix,
                    "-".join(
                        (
                            "stat",
                            "b",
                            str(batch_size_opt),
                            "h",
                            str(height_opt),
                            "w",
                            str(width_opt),
                            engine_kind,
                        )
                    ),
                )
            else:
                filename_prefix = "{}_${}".format(
                    filename_prefix,
                    "-".join(
                        (
                            "dyn",
                            "b",
                            str(batch_size_min),
                            str(batch_size_max),
                            str(batch_size_opt),
                            "h",
                            str(height_min),
                            str(height_max),
                            str(height_opt),
                            "w",
                            str(width_min),
                            str(width_max),
                            str(width_opt),
                            engine_kind,
                        )
                    ),
                )

            serialized_engine = builder.build_serialized_network(network, config)
            if serialized_engine is None:
                print("Engine build ERROR")
                return ()

            full_output_folder, filename, counter, subfolder, filename_prefix = (
                folder_paths.get_save_image_path(filename_prefix, self.output_dir)
            )
            output_trt_engine = os.path.join(
                full_output_folder, f"{filename}_{counter:05}_.engine"
            )

            with open(output_trt_engine, "wb") as f:
                f.write(serialized_engine)

            if refittable:
                with open(os.path.splitext(output_trt_engine)[0] + ".weights.json", "w", encoding="utf-8") as f:
                    json.dump({"weights": weights}, f)

            self._save_timing_cache(config)
        finally:
            _restore_weights(saved_weights)
            if output_onnx is not None:
                shutil.rmtree(os.path.dirname(output_onnx), ignore_errors=True)

        return ()


class DYNAMIC_TRT_MODEL_CONVERSION(TRT_MODEL_CONVERSION_BASE):
    def __init__(self):
        super(DYNAMIC_TRT_MODEL_CONVERSION, self).__init__()

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "filename_prefix": ("STRING", {"default": "tensorrt/ComfyUI_DYN"}),
                **s._common_inputs(),
                "batch_size_min": _int(1, 1, 100),
                "batch_size_opt": _int(1, 1, 100),
                "batch_size_max": _int(1, 1, 100),
                "height_min": _int(512, 256, 4096, 64),
                "height_opt": _int(512, 256, 4096, 64),
                "height_max": _int(512, 256, 4096, 64),
                "width_min": _int(512, 256, 4096, 64),
                "width_opt": _int(512, 256, 4096, 64),
                "width_max": _int(512, 256, 4096, 64),
                "context_min": _context_int("min"),
                "context_opt": _context_int("opt"),
                "context_max": _context_int("max"),
                "num_video_frames": _int(14, 0, 1000),
            },
        }

    def convert(
        self,
        model,
        filename_prefix,
        precision,
        quantize,
        calibration_samples,
        tf32,
        refittable,
        batch_size_min,
        batch_size_opt,
        batch_size_max,
        height_min,
        height_opt,
        height_max,
        width_min,
        width_opt,
        width_max,
        context_min,
        context_opt,
        context_max,
        num_video_frames,
    ):
        return super()._convert(
            model,
            filename_prefix,
            precision,
            quantize,
            calibration_samples,
            tf32,
            refittable,
            batch_size_min,
            batch_size_opt,
            batch_size_max,
            height_min,
            height_opt,
            height_max,
            width_min,
            width_opt,
            width_max,
            context_min,
            context_opt,
            context_max,
            num_video_frames,
            is_static=False,
        )


class STATIC_TRT_MODEL_CONVERSION(TRT_MODEL_CONVERSION_BASE):
    def __init__(self):
        super(STATIC_TRT_MODEL_CONVERSION, self).__init__()

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "filename_prefix": ("STRING", {"default": "tensorrt/ComfyUI_STAT"}),
                **s._common_inputs(),
                "batch_size_opt": _int(1, 1, 100),
                "height_opt": _int(512, 256, 4096, 64),
                "width_opt": _int(512, 256, 4096, 64),
                "context_opt": _context_int("opt"),
                "num_video_frames": _int(14, 0, 1000),
            },
        }

    def convert(
        self,
        model,
        filename_prefix,
        precision,
        quantize,
        calibration_samples,
        tf32,
        refittable,
        batch_size_opt,
        height_opt,
        width_opt,
        context_opt,
        num_video_frames,
    ):
        return super()._convert(
            model,
            filename_prefix,
            precision,
            quantize,
            calibration_samples,
            tf32,
            refittable,
            batch_size_opt,
            batch_size_opt,
            batch_size_opt,
            height_opt,
            height_opt,
            height_opt,
            width_opt,
            width_opt,
            width_opt,
            context_opt,
            context_opt,
            context_opt,
            num_video_frames,
            is_static=True,
        )


NODE_CLASS_MAPPINGS = {
    "DYNAMIC_TRT_MODEL_CONVERSION": DYNAMIC_TRT_MODEL_CONVERSION,
    "STATIC_TRT_MODEL_CONVERSION": STATIC_TRT_MODEL_CONVERSION,
}
