import timm

from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from huggingface_hub import login
import torch
from torch import nn
from torchvision import transforms
from timm.layers import SwiGLUPacked
from PIL import Image
import CONCH.conch.open_clip_custom as conch_buildup
# from CONCH.conch.open_clip_custom import create_model_from_pretrained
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
    
    
    
    print("UNI2 successfully created ....")
    return model, transform


#######   virchow  
def build_virchow():
    from open_clip import create_model_from_pretrained, get_tokenizer
    # need to specify MLP layer and activation function for proper init
    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    transforms = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    
    
    print("Virchow2 successfully created ....")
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

    print("ProvGigaPath successfully created ....")
    return model, transform


#######   conch
def build_conch():
    model, preprocess = conch_buildup.create_model_from_pretrained('conch_ViT-B-16', "hf_hub:MahmoodLab/conch", hf_auth_token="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")
    tokenizer = conch_buildup.get_tokenizer()
    

    print("CONCH successfully created ....")
    return model, preprocess, tokenizer



#######   phikon  
def build_phikon():
    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    model = AutoModel.from_pretrained("owkin/phikon-v2")
    
    
    print("Phikon successfully created ....")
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

    print("DinoBloom-L successfully created ....")
    return model, transform

#######   reddino  
def build_reddino():
    model = timm.create_model("hf_hub:Snarcy/RedDino-large", pretrained=True)
    transform = transforms.Compose([
        transforms.Resize((518, 518)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])
    

    print("RedDINO-L successfully created ....")
    return model, transform

#######   biomedclip  
def build_biomedclip():
    from open_clip import create_model_from_pretrained, get_tokenizer
    model, preprocess = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    

    print("BiomedCLIP successfully created ....")
    return model, preprocess, tokenizer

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

    print("KEEP successfully created ....")
    return model, transform, tokenizer

#######   optimus  
def build_optimus():
    model = timm.create_model(
        "hf-hub:bioptimus/H-optimus-1", pretrained=True, init_values=1e-5, dynamic_img_size=False
    )
    total_params = sum(p.numel() for p in model.parameters())

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.707223, 0.578729, 0.703617), 
            std=(0.211883, 0.230117, 0.177517)
        ),
    ])


    print("H-Optimus-1 successfully created ....")
    print(f"Total parameters: {total_params:,}")
    return model, transform, tokenizer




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
#     checkpoint_path="/home/roba.majzoub/research/AgenticHematology/DinoBloom-L.pth"
#     )   # successful
# model_constructor(model_name='reddino')   # successful
# model_constructor(model_name='biomedclip')   # successful
# model_constructor(model_name='keep')   # successful
model, preprocess, tokenizer = model_constructor(model_name='conch')   # successful
print(tokenizer)