# TensorRT Node for ComfyUI

This node enables the best performance on NVIDIA RTX™ Graphics Cards
 (GPUs) for Stable Diffusion by leveraging NVIDIA TensorRT.

Supports:

- Stable Diffusion 1.5
- Stable Diffusion 2.1
- Stable Diffusion 3.0
- SDXL
- SDXL Turbo
- Stable Video Diffusion
- Stable Video Diffusion-XT 
- AuraFlow
- Flux
- Flux 2 and Flux 3 (text to image only)
- Chroma
- Lumina 2 and Z-Image
- Qwen-Image
- PixArt (Alpha and Sigma)
- MOSS-Image

Requirements:

- GeForce RTX™ or NVIDIA RTX™ GPU
- TensorRT 10 or 11. The nodes build strongly typed networks: the engine precision is the dtype of the exported weights and no builder precision flags are used.
- `onnxscript`, installed with the requirements, it is needed by the PyTorch ONNX exporter.
- For INT8 and FP8 export: NVIDIA Model Optimizer (`pip install "nvidia-modelopt[onnx]"`). It is optional and only imported when a quantization is selected.
- For SDXL and SDXL Turbo, a GPU with 12 GB or more VRAM is recommended
  for best performance due to its size and computational intensity.
- For Stable Video Diffusion (SVD), a GPU with 16 GB or more VRAM is
  recommended.
- For Stable Video Diffusion-XT (SVD-XT), a GPU with 24 GB or more VRAM
  is recommended.
- For Flux more than 24GB vram is currently required.
- Models whose weights do not fit in VRAM (Flux, Z-Image on a 16 GB GPU) are exported on the CPU. The engine still has to fit in VRAM, so on a 16 GB GPU use FP8 for them.

## Installing

The recommended way to install these nodes is to use the [ComfyUI Manager](https://github.com/ltdrdata/ComfyUI-Manager)
to easily install them to your ComfyUI instance.

You can also manually install them by git cloning the repo to your ComfyUI/custom_nodes folder and installing the requirements like:

```
cd custom_nodes
git clone https://github.com/comfyanonymous/ComfyUI_TensorRT
cd ComfyUI_TensorRT
pip install -r requirements.txt
```

## Description

NVIDIA TensorRT allows you to optimize how you run an AI model for your
specific NVIDIA RTX GPU, unlocking the highest performance. To do this,
we need to generate a TensorRT engine specific to your GPU.

You have the option to build either dynamic or static TensorRT engines:

- Dynamic engines support a range of resolutions and batch sizes,
  specified by the min and max parameters. Best performance will occur
  when using the optimal (opt) resolution and batch size, so specify opt
  parameters for your most commonly used resolution and batch size.

&nbsp;

- Static engines only support a single resolution and batch size. These
  provide the same performance boost as the optimal settings for the
  dynamic engines.

Note: Most users will prefer dynamic engines, but static engines can be
useful if you use a specific resolution + batch size combination most of
the time. Static engines also require less VRAM; the wider the dynamic
range, the more VRAM will be consumed.

### Precision

| `precision` | What the engine computes in |
|---|---|
| `auto` | The dtype the model runs in inside ComfyUI. Models stored in fp8 or in a ComfyUI quantized format (int8, int4, nvfp4) are exported as bf16 after their weights are expanded. |
| `fp16`, `bf16`, `fp32` | The weights are cast to this dtype before the export. Use `bf16` or `fp32` for models that overflow in fp16. |

`tf32` allows TensorFloat-32 for the fp32 parts of the network.

`quantize` adds an explicit INT8 or FP8 quantization of the exported graph
on top of `precision`, using NVIDIA Model Optimizer with synthetic
calibration data (`calibration_samples` noisy latents spread over the noise
schedule). FP8 measured clearly more accurate than INT8 at a similar engine
size. The calibration samples are synthetic, not real images and text
embeddings, so check the result on your own prompts.

Engines with a dynamic height or width have their group norms computed in
fp32: TensorRT 11 builds them into kernels that return NaN otherwise. This
only affects UNet models (SD, SDXL), it has no effect on transformer models.

Checkpoints can select fused attention kernels (`comfy_attention.config`,
for example the int8 kernels of MOSS-Image). They have no ONNX form, so the
engine uses PyTorch `scaled_dot_product_attention` instead and its output
differs slightly from the ComfyUI run of the same checkpoint (cosine 0.997
for MOSS-Image).

### What was tested

Tested end to end on one machine (TensorRT 11.2, RTX 4060 Ti 16 GB, WSL),
comparing the engine output with PyTorch on the same inputs:

| Model | Engines built | Cosine vs PyTorch |
|---|---|---|
| Stable Diffusion 1.5 | fp16 static, fp16 dynamic (batch, context, height, width), bf16, fp32, INT8, FP8 | 0.99999 (fp16, bf16, dynamic), 1.00000 (fp32), 0.99994 (FP8), 0.99965 (INT8) |
| Z-Image | bf16 static | 0.99896 |
| MOSS-Image (int8 convrot checkpoint) | bf16 static | 0.99711 |
| Flux.1 dev | export and TensorRT parse only, the bf16 engine does not fit in 16 GB | not measured |

Only checked without weights (input shapes and the call into the model):
SDXL, SD2, SD3, AuraFlow, Flux 2 and 3, Chroma, Lumina 2, Qwen-Image, PixArt,
SVD. INT8 and FP8 were only verified on Stable Diffusion 1.5: on bf16 models
the calibration failed in this environment (onnxruntime 1.22 has no bf16
kernels on the CPU, and other kernel gaps on the GPU).

The numbers compare tensors, not images. Generate with an engine and compare
with the regular model before relying on it.

Not supported: models whose forward depends on per step state or caches
(Qwen-Image 2.1, HiDream, HiDream-O1, HunyuanImage 2.1, LongCat, SenseNova,
Stable Cascade) and Flux 3 flow-map checkpoints.

## Instructions

You can find different workflows in the [workflows](workflows) folder of this repo.
These .json files can be loaded in ComfyUI.

### Building A TensorRT Engine From a Checkpoint

1.  Add a Load Checkpoint Node
2.  Add either a Static Model TensorRT Conversion node or a Dynamic
    Model TensorRT Conversion node to ComfyUI
3.  ![](readme_images/image3.png)
4.  Connect the Load Checkpoint Model output to the TensorRT Conversion
    Node Model input.
5.  ![](readme_images/image5.png)
6.  ![](readme_images/image2.png)
7.  To help identify the converted TensorRT model, provide a meaningful
    filename prefix, add this filename after “tensorrt/”
8.  ![](readme_images/image9.png)

9.  Click on Queue Prompt to start building the TensorRT Engines
10. ![](readme_images/image7.png)

![](readme_images/image11.png)

The Model Conversion node will be highlighted while the TensorRT Engine
is being built.

Additional information about the model conversion process can be seen in
the console.

![](readme_images/image4.png)

The first time generating an engine for a checkpoint will take awhile.
Additional engines generated thereafter for the same checkpoint will be
much faster. Building an engine takes 1 to 5 minutes for Stable Diffusion
1.5 and about 4 minutes for Z-Image or MOSS-Image, plus 10 to 15 minutes for
INT8 or FP8 calibration. SVD-XT is an extensively sized model, so engine
build times may take up to an hour.

------------------------------------------------------------------------

### Accelerated Image Generation Using a TensorRT Engine

TensorRT Engines are loaded using the TensorRT Loader node.

![](readme_images/image1.png)

## Common Issues/Limitations

ComfyUI TensorRT engines are not yet compatible with ControlNets or
LoRAs. Compatibility will be enabled in a future update.

1.  Add a TensorRT Loader node
2.  Note, if a TensorRT Engine has been created during a ComfyUI
    session, it will not show up in the TensorRT Loader until the
    ComfyUI interface has been refreshed (F5 to refresh browser).
3.  ![](readme_images/image6.png)
4.  Select a TensorRT Engine from the unet_name dropdown
5.  Dynamic Engines will use a filename format of:

&nbsp;

1.  dyn-b-min-max-opt-h-min-max-opt-w-min-max-opt-dtype
2.  dyn=dynamic, b=batch size, h=height, w=width, dtype is the engine
    precision, followed by `-int8` or `-fp8` for a quantized engine

&nbsp;

6.  Static Engine will use a filename format of:

&nbsp;

1.  stat-b-opt-h-opt-w-opt-dtype
2.  stat=static, b=batch size, h=height, w=width

&nbsp;

7.  ![](readme_images/image8.png)
8.  The model_type must match the model type of the TensorRT engine.9.  ![](readme_images/image10.png)
10. The CLIP and VAE for the workflow will need to be utilized from the
    original model checkpoint, the MODEL output from the TensorRT Loader
    will be connected to the Sampler.
