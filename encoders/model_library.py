import timm
import sys, os
CELLVIT = os.path.join(os.path.dirname(__file__), "CellViT")
sys.path.insert(0, CELLVIT)
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from huggingface_hub import login
import torch
from torchvision import transforms
from timm.layers import SwiGLUPacked
from PIL import Image
# import CONCH.conch.open_clip_custom as conch_buildup
import encoders.CONCH.conch.open_clip_custom as conch_buildup
import torch.nn as nn
import functools

from models.segmentation.cell_segmentation.cellvit import CellViTSAM, CellViT256
from utils.tools import unflatten_dict
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer


############### Model building functions


#######   UNI2  
def build_uni():
    # pretrained=True needed to load UNI2-h weights (and download weights for the first time)
    timm_kwargs = {
                'img_size': 224, 
                'patch_size': 14, 
                'depth': 24,
                'num_heads': 24,
                'init_values': 1e-5, 
                'embed_dim': 1536,
                'mlp_ratio': 2.66667*2,
                'num_classes': 0, 
                'no_embed_class': True,
                'mlp_layer': timm.layers.SwiGLUPacked, 
                'act_layer': torch.nn.SiLU, 
                'reg_tokens': 8, 
                'dynamic_img_size': True
            }
    model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs)
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    cfg["crop_pct"] = 1.0
    transform = create_transform(**cfg)
    
    
    print("*"*12)
    print("UNI2 successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform


#######   virchow  
def build_virchow():
    from open_clip import create_model_from_pretrained, get_tokenizer
    # need to specify MLP layer and activation function for proper init
    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    cfg["crop_pct"] = 1.0
    transforms = create_transform(**cfg)
    
    print("*"*12)
    print("Virchow2 successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transforms


#######   provgigapath  
def build_gigapath():
    from open_clip import create_model_from_pretrained, get_tokenizer
    model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),

            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    print("*"*12)
    print("ProvGigaPath successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform


#######   conch
def build_conch():
    model, preprocess = conch_buildup.create_model_from_pretrained('conch_ViT-B-16', "hf_hub:MahmoodLab/conch", hf_auth_token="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")
    tokenizer = conch_buildup.get_tokenizer()
    
    print("*"*12)
    print("CONCH successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, tokenizer, preprocess



#######   phikon  
def build_phikon():
    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    model = AutoModel.from_pretrained("owkin/phikon-v2")
    
    print("*"*12)
    print("Phikon successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, processor



#######   dinobloom  
def build_dinobloom(checkpoint_path):
    model = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitl14",
        pretrained=True,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["teacher"]

    # Remove the "backbone." prefix
    state_dict = {
        key.replace("backbone.", "", 1): value
        for key, value in state_dict.items()
        if key.startswith("backbone.")
    }
    model.pos_embed = nn.Parameter(
        torch.zeros(1, 257, 1024)
    )

    missing, unexpected = model.load_state_dict(
        state_dict,
        strict=False,
    )

    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),

        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    print("*"*12)
    print("DinoBloom-L successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform

#######   reddino  
def build_reddino():
    model = timm.create_model("hf_hub:Snarcy/RedDino-large", pretrained=True)
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    cfg["crop_pct"] = 1.0
    transform = create_transform(**cfg)
    

    print("*"*12)
    print("RedDINO-L successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform

#######   biomedclip  
def build_biomedclip():
    from open_clip import create_model_from_pretrained, get_tokenizer
    model, preprocess = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    
    print("*"*12)
    print("BiomedCLIP successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, tokenizer, preprocess

#######   keep  
def build_keep():
    model = AutoModel.from_pretrained("Astaxanthin/KEEP", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("Astaxanthin/KEEP", trust_remote_code=True)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),

        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    print("*"*12)
    print("KEEP successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, tokenizer, transform


#######   h-optimus-1  
def build_optimus():
    model = timm.create_model(
        "hf-hub:bioptimus/H-optimus-1", pretrained=True, init_values=1e-5, dynamic_img_size=False
    )
    
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.707223, 0.578729, 0.703617),
            std=(0.211883, 0.230117, 0.177517)
        ),
    ])

    print("*"*12)
    print("H-Optimus-1 successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform


#######   cellViT
class CellViTEncoder(nn.Module):
    def __init__(self, cellvit_model):
        super().__init__()
        self.model = cellvit_model

    def forward(self, images):
        outputs = self.model(images, retrieve_tokens=True)
        tokens = outputs["tokens"]
        if isinstance(tokens, (list, tuple)):     # SAM variant returns a list
            tokens = tokens[-1]

        if tokens.ndim == 4:                      # [B, C, H, W]
            tokens = tokens.mean(dim=(2, 3))
        elif tokens.ndim == 3:                    # [B, N, C]
            tokens = tokens.mean(dim=1)
        return tokens
        
def build_cellvit(checkpoint_path, input_size=None):
    """
    Handles both released variants; the backbone is read from the checkpoint.
        CellViT-SAM-H  -> vit_structure 'SAM-B/L/H',  1024 px input
        CellViT-256    -> vit_structure 'ViT256',      256 px input
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = unflatten_dict(checkpoint["config"], ".")
    backbone = str(config["model"]["backbone"])

    common = dict(
        num_nuclei_classes=config["data"]["num_nuclei_classes"],
        num_tissue_classes=config["data"]["num_tissue_classes"],
        regression_loss=config["model"].get("regression_loss", False),
    )

    if backbone.upper().startswith("SAM"):
        model = CellViTSAM(model_path=None, vit_structure=backbone, **common)
        default_size, variant = 1024, f"CellViT-{backbone}"
    else:                                        # ViT256 / HIPT
        model = CellViT256(model256_path=None, **common)
        default_size, variant = 256, "CellViT-256"

    model.load_state_dict(checkpoint["model_state_dict"])
    model = CellViTEncoder(model)

    norm = config.get("transformations", {}).get("normalize", {})
    mean = norm.get("mean", (0.5, 0.5, 0.5))
    std = norm.get("std", (0.5, 0.5, 0.5))
    size = input_size or default_size

    transform = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    print("*"*12)
    print(f"{variant} encoder successfully created (input {size}px) ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform

#######   MedGemma1.5  
def build_medgemma():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = "google/medgemma-1.5-4b-it"

    whole_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16
    )
    model = whole_model.model.vision_tower
    transform = transforms.Compose([
        transforms.Resize(
            (whole_model.config.vision_config.image_size,) * 2,
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
    print("*"*12)
    print("MedGemma1.5 successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform

def build_dinov2():
    model = timm.create_model(
        "vit_large_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0,
    )

    transform = transforms.Compose(
        [
            transforms.Resize((518, 518), interpolation=transforms.InterpolationMode.BICUBIC),

            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    print("*"*12)
    print("DINOv2 successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform

#######   SigLip2
def build_siglip():
    model = AutoModel.from_pretrained("google/siglip2-base-patch16-224")
    model = model.vision_model          # returns pooler_output, no dispatch needed

    # SigLIP preprocessing: squash resize to 224x224, mean = std = 0.5
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])

    print("*"*12)
    print("SigLIP2-B/16 successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform


#######   UniCAS
def build_unicas(checkpoint_path):
    # from huggingface_hub import hf_hub_download
    # path = hf_hub_download(repo_id="jianght/UniCAS", filename="UniCAS.pth")
    # print(path)
    # import sys
    # sys.exit()
    params = {
        'patch_size': 16, 
        'embed_dim': 1024, 
        'depth': 24, 
        'num_heads': 16, 
        'init_values': 1e-5, 
        'mlp_ratio': 2.671875 * 2, 
        'mlp_layer': functools.partial(
            timm.layers.mlp.GluMlp, gate_last=False
        ), 
        'act_layer': torch.nn.modules.activation.SiLU, 
        'no_embed_class': False, 
        'img_size': 224, 
        'num_classes': 0, 
        'in_chans': 3
    }
    model = timm.models.VisionTransformer(**params)

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)
    assert len(missing) == 0, f"UniCAS weights did not load: {len(missing)} missing keys"

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    

    print("*"*12)
    print("UniCAS successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform


#######   CytoFM  (iBOT ViT-B/16; weights from the authors' Google Drive link)
def build_cytofm(checkpoint_path, key="teacher"):
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)

    import numpy as np
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype]):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get(key, ckpt) if isinstance(ckpt, dict) else ckpt
        # iBOT wraps the ViT as 'backbone.' (and DDP adds 'module.')
        state_dict = {k.replace("module.", "", 1).replace("backbone.", "", 1): v
                    for k, v in state_dict.items()
                    if not k.split(".")[0] in ("head",) and "head." not in k[:12]}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)          # iBOT's 'masked_embed' is expected here
    assert len(missing) == 0, f"CytoFM weights did not load: {len(missing)} missing keys"

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    print("*"*12)
    print("CytoFM successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform


#######   CROWN  (DINOv2 ViT-L/16; gated weights: huggingface.co/LexieK/Crown)
def build_crown(checkpoint_path):
    # same args as the authors' vit_large(...) in the CROWN README
    model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vitl14", pretrained=False,
        patch_size=16, img_size=224, init_values=1.0,
        block_chunks=4, ffn_layer="swiglufused",
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)     # authors load strictly

    # authors' preprocessing: no mean/std normalisation
    # transform = transforms.Compose([
    #     transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    #     transforms.CenterCrop(224),
    #     transforms.ToTensor(),
    # ])

    transform = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    print("*"*12)
    print("CROWN successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform



MODEL_REGISTRY = {
    "uni": build_uni,
    "virchow": build_virchow,
    "gigapath": build_gigapath,
    "conch": build_conch,
    "keep": build_keep,
    "phikon": build_phikon,
    "dinobloom": build_dinobloom,
    "reddino": build_reddino,
    "biomedclip": build_biomedclip,
    "optimus": build_optimus,
    "cellvit": build_cellvit,
    "medgemma": build_medgemma,
    "dinov2": build_dinov2,
    "siglip2": build_siglip,
    "unicas": build_unicas,
    "cytofm": build_cytofm,
    "crown": build_crown,
}

def model_constructor(model_name, **kwargs):
    model_name = model_name.lower()

    try:
        constructor = MODEL_REGISTRY[model_name]
    except KeyError:
        raise ValueError(f"Unsupported model: {model_name}")

    return constructor(**kwargs)


# _, transform = model_constructor(model_name='uni')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, transform = model_constructor(model_name='virchow')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, transform = model_constructor(model_name='gigapath')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, _, transform = model_constructor(model_name='conch')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, transform = model_constructor(model_name='phikon')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, transform = model_constructor(
#     model_name='dinobloom', 
#     checkpoint_path="/home/roba.majzoub/research/scale/encoders/checkpoints/DinoBloom-L.pth"
#     )   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, transform = model_constructor(model_name='reddino')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, _, transform = model_constructor(model_name='biomedclip')   # successful
# print(transform)
# # print("****"*10)
# # print("\n")
# # _, _, transform = model_constructor(model_name='keep')   # successful
# # print(transform)
# print("****"*10)
# print("\n")
# _, transform = model_constructor(model_name='optimus')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# _, transform = model_constructor(model_name='cellvit', 
#                     checkpoint_path="/home/roba.majzoub/research/scale/encoders/checkpoints/CellViT-SAM-H-x40.pth"
#                     )   # successful
# print(transform)
# print("****"*10)
# print("\n")
# # _, transform = model_constructor(model_name='medgemma')   # successful
# # print(transform)
# # print("****"*10)
# # print("\n")
# _, transform = model_constructor(model_name='dinov2')   # successful
# print(transform)
# print("****"*10)
# print("\n")
# # _, transform = model_constructor(model_name='siglip2')   # successful
# # print(transform)
# # print("****"*10)
# # print("\n")

# _, transform = model_constructor(model_name='unicas', checkpoint_path="/home/roba.majzoub/research/scale/encoders/checkpoints/UniCAS/UniCAS.pth")   # successful
# print(transform)
# print("****"*10)
# print("\n")

# _, transform = model_constructor(model_name='cytofm', checkpoint_path="/home/roba.majzoub/research/scale/encoders/checkpoints/cytofm_weights.pth")   # successful
# print(transform)
# print("****"*10)
# print("\n")

# _, transform = model_constructor(model_name='crown', checkpoint_path="/home/roba.majzoub/research/scale/encoders/checkpoints/CROWN.pth")   # successful
# print(transform)
# print("****"*10)
# print("\n")