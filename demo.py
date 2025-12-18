import glob, os, torch
from depth_anything_3.api import DepthAnything3
device = torch.device("cuda")
import json
from safetensors.torch import load_file
# model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
import logging
logging.basicConfig(level=logging.WARNING)


with open("da3_streaming/weights/config.json") as f:
    config = json.load(f)
model = DepthAnything3(**config)
weight = load_file("da3_streaming/weights/model.safetensors")
model.load_state_dict(weight, strict=False)

model = model.to(device=device)
example_path = "data/milk_iphone/images"
images = sorted(glob.glob(os.path.join(example_path, "*.png")))
prediction = model.inference(
    images,
    infer_gs=True,
    export_dir="./output",
    export_format="npz-glb-gs_ply-gs_video",
    # align_to_input_ext_scale=True,
)
# # prediction.processed_images : [N, H, W, 3] uint8   array
# print(prediction.processed_images.shape)
# # prediction.depth            : [N, H, W]    float32 array
# print(prediction.depth.shape)  
# # prediction.conf             : [N, H, W]    float32 array
# print(prediction.conf.shape)  
# # prediction.extrinsics       : [N, 3, 4]    float32 array # opencv w2c or colmap format
# print(prediction.extrinsics.shape)
# # prediction.intrinsics       : [N, 3, 3]    float32 array
# print(prediction.intrinsics.shape)