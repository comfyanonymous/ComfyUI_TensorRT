#Put this in the custom_nodes folder, put your tensorrt engine files in ComfyUI/models/tensorrt/ (you will have to create the directory)

import copy
import hashlib
import json
import os
from collections import OrderedDict

import torch

import comfy.lora
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.quant_ops
import comfy.supported_models
import folder_paths
from comfy.model_patcher import get_key_weight
from comfy.patcher_extension import CallbacksMP

if "tensorrt" in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["tensorrt"][0].append(
        os.path.join(folder_paths.models_dir, "tensorrt"))
    folder_paths.folder_names_and_paths["tensorrt"][1].add(".engine")
else:
    folder_paths.folder_names_and_paths["tensorrt"] = (
        [os.path.join(folder_paths.models_dir, "tensorrt")], {".engine"})

import tensorrt as trt

trt.init_libnvinfer_plugins(None, "")

logger = trt.Logger(trt.Logger.INFO)
runtime = trt.Runtime(logger)

# Is there a function that already exists for this?
def trt_datatype_to_torch(datatype):
    if datatype == trt.float16:
        return torch.float16
    elif datatype == trt.float32:
        return torch.float32
    elif datatype == trt.int32:
        return torch.int32
    elif datatype == trt.bfloat16:
        return torch.bfloat16

class TrTUnet(torch.nn.Module):
    # Takes the place of the diffusion model. It holds no parameters: state_dict() lists the weights inside the
    # engine as meta tensors, so that LoRA and model patch nodes find their keys. The patches are applied to the
    # checkpoint weights and the result is refitted into the engine.
    def __init__(self, engine_path, base_model=None):
        super().__init__()
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.input_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT]
        self.output_name = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT][0]
        self.dtype = trt_datatype_to_torch(self.engine.get_tensor_dtype("x"))
        self.base_model = base_model
        self.patched_uuid = None
        self.patched_keys = set()
        # weight key -> [engine weight name, weight shape, shape inside the engine, permutation, digest of the bytes]
        self.weights = {}
        weights_path = os.path.splitext(engine_path)[0] + ".weights.json"
        if os.path.isfile(weights_path):
            with open(weights_path, "r", encoding="utf-8") as f:
                self.weights = json.load(f)["weights"]
        self.meta_weights = OrderedDict((key, torch.empty(entry[1], dtype=self.dtype, device="meta"))
                                        for key, entry in self.weights.items())

    def __getattr__(self, name):
        # model code reads attributes of its diffusion model, such as patch_size or flow_map: answer as the checkpoint does
        base_model = self.__dict__.get("base_model")
        if base_model is None:
            raise AttributeError(name)
        return getattr(base_model.model.diffusion_model, name)

    def state_dict(self, *, destination=None, prefix="", keep_vars=False):
        if destination is None:
            return OrderedDict((prefix + key, tensor) for key, tensor in self.meta_weights.items())
        destination.update((prefix + key, tensor) for key, tensor in self.meta_weights.items())
        return destination

    def load_state_dict(self, sd, strict=False):
        pass

    def apply_patches(self, patcher, *args):
        # called after every model load: brings the engine to the weights of this patcher, checkpoint plus its patches
        if patcher.patches_uuid == self.patched_uuid:
            return
        patches = {key[len("diffusion_model."):]: value for key, value in patcher.patches.items() if key.startswith("diffusion_model.")}
        if patcher.hook_patches:
            raise ValueError("Hooks that change weights, such as a LoRA strength schedule, are not supported with a TensorRT engine.")
        for loaded in comfy.model_management.current_loaded_models:
            other = loaded.model
            if other is not patcher and other.model is patcher.model and other.patches_uuid != patcher.patches_uuid:
                raise ValueError("Two variants of the same TensorRT engine, for example with and without a LoRA, are loaded for one run. An engine holds one set of weights at a time.")
        keys = sorted(self.patched_keys | set(patches))
        if keys:
            if self.base_model is None:
                raise ValueError("LoRA or model patches on a TensorRT engine need the checkpoint model on the model input of the TensorRT Loader.")
            if self.base_model.model.current_weight_patches_uuid not in (None, self.base_model.patches_uuid):
                # a clone with other patches is loaded and its weights are in the checkpoint model right now
                comfy.model_management.unload_model_and_clones(self.base_model)
            refitter = trt.Refitter(self.engine, logger)  # a new one per update: it keeps the address of every weight it was given
            refittable = set(refitter.get_all_weights())
            by_name = {entry[0]: key for key, entry in self.weights.items() if entry[0] is not None}
            quantized_tensor = getattr(comfy.quant_ops, "QuantizedTensor", ())
            new_weights = []

            def supply(key):
                name, weight_shape, shape, perm, digest = self.weights[key]
                if name is None or name not in refittable:
                    raise ValueError("The weight {} cannot be changed in this engine. Build the engine again with refittable enabled.".format(key))
                weight, _, convert = get_key_weight(self.base_model.model, "diffusion_model." + key)
                if weight is None or tuple(weight.shape) != tuple(weight_shape):
                    raise ValueError("The model connected to the TensorRT Loader is not the checkpoint the engine was built from ({}).".format(key))
                weight = convert(weight) if convert is not None else weight
                if isinstance(weight, quantized_tensor):
                    weight = weight.dequantize()
                data_type = refitter.get_weights_prototype(name).dtype
                weight = weight.detach().to(device="cpu", dtype=trt_datatype_to_torch(data_type), copy=True)  # TensorRT reads host memory
                engine_weight = weight.permute(*perm) if perm is not None else weight
                if hashlib.sha1(engine_weight.reshape(shape).contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest() != digest:
                    raise ValueError("The model connected to the TensorRT Loader is not the checkpoint the engine was built from ({}).".format(key))
                if key in patches:
                    weight = comfy.lora.calculate_weight(patches[key], weight, "diffusion_model." + key)
                if perm is not None:
                    weight = weight.permute(*perm)
                weight = weight.reshape(shape).contiguous()
                new_weights.append(weight)
                if not refitter.set_named_weights(name, trt.Weights(data_type, weight.data_ptr(), weight.numel())):
                    raise RuntimeError("TensorRT rejected the new weights for {}.".format(name))

            supplied = set()
            for key in keys:
                supply(key)
                supplied.add(key)
            while True:  # weights that TensorRT fused with the changed ones, such as q, k and v, have to be supplied as well
                names = {self.weights[key][0] for key in supplied}
                missing = [name for name in refitter.get_missing_weights() if name not in names]
                if not missing:
                    break
                for name in missing:
                    if name not in by_name:
                        raise RuntimeError("TensorRT needs the weight {} to refit this engine, which is not a model weight.".format(name))
                    supply(by_name[name])
                    supplied.add(by_name[name])
            torch.cuda.synchronize()  # no inference of this engine may be pending
            if not refitter.refit_cuda_engine():
                raise RuntimeError("TensorRT failed to refit the engine.")
        self.patched_uuid = patcher.patches_uuid
        self.patched_keys = set(patches)

    def set_bindings_shape(self, inputs, split_batch):
        for k in inputs:
            shape = inputs[k].shape
            shape = [shape[0] // split_batch] + list(shape[1:])
            if not self.context.set_input_shape(k, shape):
                valid = self.engine.get_tensor_profile_shape(k, 0)
                raise ValueError("TensorRT engine input {} with shape {} is outside the shapes it was built for, {} to {}. Build the engine for this input.".format(k, tuple(shape), tuple(valid[0]), tuple(valid[2])))

    def forward(self, x, timesteps, context, y=None, control=None, transformer_options=None, **kwargs):
        if control is not None:
            raise ValueError("ControlNets are not supported with TensorRT engines.")

        available = {"x": x, "timesteps": timesteps, "timestep": timesteps, "context": context, "y": y}
        model_inputs = {}
        for name in self.input_names:
            value = available.get(name)
            if value is None:
                value = kwargs.get(name)
            if value is None and name == "attention_mask":
                value = torch.ones((context.shape[0], context.shape[1]), device=x.device, dtype=x.dtype)
            if value is None:
                raise ValueError(f"TensorRT engine input '{name}' was not provided by the model.")
            model_inputs[name] = value

        batch_size = x.shape[0]
        dims = self.engine.get_tensor_profile_shape(self.engine.get_tensor_name(0), 0)
        min_batch = dims[0][0]
        opt_batch = dims[1][0]
        max_batch = dims[2][0]

        #Split batch if our batch is bigger than the max batch size the trt engine supports
        for i in range(max_batch, min_batch - 1, -1):
            if batch_size % i == 0:
                curr_split_batch = batch_size // i
                break
        else:
            raise ValueError("A batch of {} cannot be split into the batches of {} to {} the engine was built for.".format(batch_size, min_batch, max_batch))

        self.set_bindings_shape(model_inputs, curr_split_batch)

        model_inputs_converted = {}
        for k in model_inputs:
            data_type = self.engine.get_tensor_dtype(k)
            model_inputs_converted[k] = model_inputs[k].to(dtype=trt_datatype_to_torch(data_type))

        output_binding_name = self.output_name
        out_shape = self.engine.get_tensor_shape(output_binding_name)
        out_shape = list(out_shape)

        #for dynamic profile case where the dynamic params are -1
        for idx in range(len(out_shape)):
            if out_shape[idx] == -1:
                out_shape[idx] = x.shape[idx]
            else:
                if idx == 0:
                    out_shape[idx] *= curr_split_batch

        out = torch.empty(out_shape,
                          device=x.device,
                          dtype=trt_datatype_to_torch(self.engine.get_tensor_dtype(output_binding_name)))
        model_inputs_converted[output_binding_name] = out

        stream = torch.cuda.default_stream(x.device)
        for i in range(curr_split_batch):
            for k in model_inputs_converted:
                tensor = model_inputs_converted[k]
                self.context.set_tensor_address(k, tensor[(tensor.shape[0] // curr_split_batch) * i:].data_ptr())
            if not self.context.execute_async_v3(stream_handle=stream.cuda_stream):
                raise RuntimeError("TensorRT failed to execute the engine.")
        # stream.synchronize() #don't need to sync stream since it's the default torch one
        return out


class TensorRTLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"unet_name": (folder_paths.get_filename_list("tensorrt"), ),
                             "model_type": (["sdxl_base", "sdxl_refiner", "sd1.x", "sd2.x-768v", "svd", "sd3", "auraflow", "flux_dev", "flux_schnell", "flux2", "flux3", "chroma", "lumina2", "z_image", "qwen_image", "pixart_alpha", "pixart_sigma", "moss_image"], ),
                             },
                "optional": {"model": ("MODEL", {"tooltip": "The checkpoint model the engine was built from. It gives the engine its model settings, so model_type is not needed, and it lets LoRA and model patch nodes after this loader change the engine weights."}),
                             }}
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "TensorRT"

    def load_unet(self, unet_name, model_type, model=None):
        unet_path = folder_paths.get_full_path("tensorrt", unet_name)
        if not os.path.isfile(unet_path):
            raise FileNotFoundError(f"File {unet_path} does not exist")
        if model is not None:
            # the checkpoint the engine was built from: the model keeps its settings, its weights take the patches
            if model.patches or model.weight_wrapper_patches:
                raise ValueError("Connect the checkpoint model itself to the TensorRT Loader. LoRA and model patch nodes go after it.")
            unet = TrTUnet(unet_path, base_model=model)
            trt_model = copy.copy(model.model)  # keeps what loading the checkpoint resolved: prediction type, sampling settings, formats
            trt_model.__dict__.update({name: value for name, value in vars(torch.nn.Module()).items() if name != "training"})
            trt_model._parameters = dict(model.model._parameters)
            trt_model._buffers = dict(model.model._buffers)
            for name, module in model.model._modules.items():
                if name != "diffusion_model":
                    setattr(trt_model, name, module)
        else:
            unet = TrTUnet(unet_path)
            if model_type == "sdxl_base":
                conf = comfy.supported_models.SDXL({"adm_in_channels": 2816})
                conf.unet_config["disable_unet_model_creation"] = True
                trt_model = comfy.model_base.SDXL(conf)
            elif model_type == "sdxl_refiner":
                conf = comfy.supported_models.SDXLRefiner(
                    {"adm_in_channels": 2560})
                conf.unet_config["disable_unet_model_creation"] = True
                trt_model = comfy.model_base.SDXLRefiner(conf)
            elif model_type == "sd1.x":
                conf = comfy.supported_models.SD15({})
                conf.unet_config["disable_unet_model_creation"] = True
                trt_model = comfy.model_base.BaseModel(conf)
            elif model_type == "sd2.x-768v":
                conf = comfy.supported_models.SD20({})
                conf.unet_config["disable_unet_model_creation"] = True
                trt_model = comfy.model_base.BaseModel(conf, model_type=comfy.model_base.ModelType.V_PREDICTION)
            else:
                # Flux2 and Flux3 read hidden_size when they are created, it only scales a memory estimate that is not used here
                conf = {"svd": comfy.supported_models.SVD_img2vid, "sd3": comfy.supported_models.SD3,
                        "auraflow": comfy.supported_models.AuraFlow, "flux_dev": comfy.supported_models.Flux,
                        "flux_schnell": comfy.supported_models.FluxSchnell, "flux2": comfy.supported_models.Flux2,
                        "flux3": comfy.supported_models.Flux3, "chroma": comfy.supported_models.Chroma,
                        "lumina2": comfy.supported_models.Lumina2, "z_image": comfy.supported_models.ZImage,
                        "qwen_image": comfy.supported_models.QwenImage, "pixart_alpha": comfy.supported_models.PixArtAlpha,
                        "pixart_sigma": comfy.supported_models.PixArtSigma, "moss_image": comfy.supported_models.MOSSImage}[model_type](
                            {"hidden_size": 2604} if model_type in ("flux2", "flux3") else {})
                conf.unet_config["disable_unet_model_creation"] = True
                trt_model = conf.get_model({})
        trt_model.diffusion_model = unet
        trt_model.memory_required = lambda *args, **kwargs: 0 #always pass inputs batched up as much as possible, our TRT code will handle batch splitting

        patcher = comfy.model_patcher.ModelPatcher(trt_model,
                                                   load_device=comfy.model_management.get_torch_device(),
                                                   offload_device=comfy.model_management.unet_offload_device())
        patcher.add_callback(CallbacksMP.ON_LOAD, unet.apply_patches)
        return (patcher,)

NODE_CLASS_MAPPINGS = {
    "TensorRTLoader": TensorRTLoader,
}
