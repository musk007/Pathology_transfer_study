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
import encoders.CONCH.conch.open_clip_custom as conch_buildup
# import models.CONCH.conch.open_clip_custom as conch_buildup
import torch.nn as nn

from models.segmentation.cell_segmentation.cellvit import CellViTSAM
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
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    
    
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
    transforms = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    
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
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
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
        pretrained=False,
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

    # missing, unexpected = model.load_state_dict(
    #     state_dict,
    #     strict=False,
    # )

    # print("Missing keys:", missing)
    # print("Unexpected keys:", unexpected)

    

    transform = transforms.Compose([
        transforms.Resize(
            256,
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(224),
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
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])
    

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
        transforms.Resize(size=224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size=(224, 224)),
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

        # Deepest encoder feature map
        tokens = outputs["tokens"][-1]

        # [B, C, H, W] -> [B, C]
        if tokens.ndim == 4:
            tokens = tokens.mean(dim=(2, 3))

        # [B, N, C] -> [B, C]
        elif tokens.ndim == 3:
            tokens = tokens.mean(dim=1)

        return tokens
        
def build_cellvit(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = unflatten_dict(checkpoint["config"], ".")

    model = CellViTSAM(
        model_path=None,
        num_nuclei_classes=config["data"]["num_nuclei_classes"],
        num_tissue_classes=config["data"]["num_tissue_classes"],
        vit_structure=config["model"]["backbone"],
        regression_loss=config["model"].get("regression_loss", False),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = CellViTEncoder(model)

    mean = config.get("transformations", {}).get(
        "normalize", {}
    ).get("mean", (0.5, 0.5, 0.5))

    std = config.get("transformations", {}).get(
        "normalize", {}
    ).get("std", (0.5, 0.5, 0.5))

    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    # device = ('cuda' if torch.cuda.is_available() else 'cpu')
    # model.to(device)

    print("*"*12)
    print("CellViT encoder successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform

def build_medgemma():
    from transformers import AutoModelForImageTextToText

    model_id = "google/medgemma-1.5-4b-it"

    whole_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)
    model = whole_model.model.vision_tower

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
            transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(518),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    print("*"*12)
    print("DINOv2 successfully created ....")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M")
    print("*"*12)
    return model, transform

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
}

def model_constructor(model_name, **kwargs):
    model_name = model_name.lower()

    try:
        constructor = MODEL_REGISTRY[model_name]
    except KeyError:
        raise ValueError(f"Unsupported model: {model_name}")

    return constructor(**kwargs)


# model_constructor(model_name='uni')   # successful
# model_constructor(model_name='virchow')   # successful
# model_constructor(model_name='gigapath')   # successful
# model_constructor(model_name='conch')   # successful
# model_constructor(model_name='phikon')   # successful
# model_constructor(
#     model_name='dinobloom', 
#     checkpoint_path="/home/roba.majzoub/research/scale/models/checkpoints/DinoBloom-L.pth"
#     )   # successful
# model_constructor(model_name='reddino')   # successful
# model_constructor(model_name='biomedclip')   # successful
# model_constructor(model_name='keep')   # successful
# model_constructor(model_name='optimus')   # successful
# model_constructor(model_name='cellvit', 
#                     checkpoint_path="/home/roba.majzoub/research/scale/models/checkpoints/CellViT-SAM-H-x40.pth"
#                     )   # successful
# model_constructor(model_name='medgemma')   # successful
# model_constructor(model_name='dinov2')   # successful
# model_constructor(model_name='siglip')   # successful