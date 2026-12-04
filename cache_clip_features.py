"""Stage 0: cache frozen CLIP or DINOv2 ViT-L/14 features at 518 pixels (37 x 37 patches) for VisA or MVTec.

    python cache_clip_features.py --dataset visa
    python cache_clip_features.py --dataset mvtec
    python cache_clip_features.py --dataset mvtec --embedding dino

Stores, for every image of the dataset, the patch tokens of transformer blocks 6, 12, 18 and 24, the image
embedding, the cells inside the photo, and the ground-truth mask on the patch grid and at 256 x 256.
It also writes `manifest.csv`: one line per image, in the order of VisA's `split_csv/1cls.csv` or MVTec's
`meta.json`. Every other script identifies an image by its row number in this file.

Size: 11.2 MB per image -> VisA about 121 GB, MVTec about 60 GB. Run the same command again to resume.
"""
from pathlib import Path
import argparse, csv, json, time
import numpy as np
from PIL import Image, ImageOps
import torch
import open_clip

SIZE,PATCH,GRID,WIDTH,LAYERS=518,14,37,1024,(6,12,18,24)
MEAN,STD=(0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711)
from config import feature_cache, DATA_ROOTS, DINO_MODEL

def square(im):
    w,h=im.size
    return ImageOps.expand(im,(0,0,max(w,h)-w,max(w,h)-h))
class Images(torch.utils.data.Dataset):
    def __init__(self,root,records,size=SIZE,embedding="clip"):
        self.mean, self.std = ((.485,.456,.406),(.229,.224,.225)) if embedding == "dino" else (MEAN,STD)
        self.root,self.records,self.size=Path(root),records,size
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        size,grid=self.size,self.size//PATCH
        r=self.records[i]
        with Image.open(self.root/r["image"]) as im:
            photo=square(im.convert("RGB")); content=square(Image.new("L",im.size,255))
        x=torch.from_numpy(np.asarray(photo.resize((size,size),Image.Resampling.BICUBIC)).copy()).permute(2,0,1).float()/255
        x=(x-torch.tensor(self.mean)[:,None,None])/torch.tensor(self.std)[:,None,None]
        cells=lambda a:(np.asarray(a.resize((size,size),Image.Resampling.NEAREST))>0).reshape(grid,PATCH,grid,PATCH)
        valid=cells(content).any((1,3)).ravel(); coverage=np.zeros(grid*grid,np.float16); mask=np.zeros((256,256),bool)
        if r["mask"]:
            with Image.open(self.root/r["mask"]) as im: truth=square(im.convert("L"))
            assert truth.size==photo.size, f"Mask and image sizes differ for {r['image']}"
            coverage=cells(truth).mean((1,3)).ravel().astype(np.float16)
            mask=np.asarray(truth.resize((256,256),Image.Resampling.NEAREST))>0
        return x,torch.from_numpy(valid),torch.from_numpy(coverage),torch.from_numpy(mask)

def visa_records(root):
    """Rows of VisA's split file split_csv/1cls.csv (train = healthy references, test = queries), in the file's order."""
    with (Path(root)/"split_csv/1cls.csv").open(newline="") as f:
        return [dict(row=i,**r) for i,r in enumerate(csv.DictReader(f))]
def mvtec_records(root):
    """Rows from MVTec's meta.json: train images first, then test, in the file's order."""
    meta=json.loads((Path(root)/"meta.json").read_text()); rows=[]
    for split in ("train","test"):
        for category in sorted(meta[split]):
            for m in meta[split][category]:
                rows.append(dict(row=len(rows),object=category,split=split,label="anomaly" if m["anomaly"] else "normal",
                                 image=m["img_path"],mask=m["mask_path"] if m["anomaly"] else "",type=m["specie_name"]))
    return rows
def build_model(size=SIZE):
    local=Path.home()/".cache/clip/ViT-L-14-336px.pt"
    if local.is_file():   # the OpenAI file already on the Linux workstation
        state=torch.jit.load(str(local),map_location="cpu").state_dict()
        for k in ("input_resolution","context_length","vocab_size"): state.pop(k,None)
        model=open_clip.create_model("ViT-L-14-336",force_image_size=size,force_quick_gelu=True)
        open_clip.model.resize_pos_embed(state,model); model.load_state_dict(state)
    else:                 # downloaded once by open_clip
        model=open_clip.create_model("ViT-L-14-336",pretrained="openai",force_image_size=size,force_quick_gelu=True)
    visual=model.visual.eval().requires_grad_(False).cuda()
    assert tuple(visual.image_size)==(size,size) and tuple(visual.grid_size)==(size//PATCH,size//PATCH) and visual.pool_type=="tok"
    return visual
def extract_features(visual, pixels, embedding):
    if embedding == "dino":
        output = visual(pixels, output_hidden_states=True)
        return [output.hidden_states[layer][:, 1:] for layer in LAYERS], output.pooler_output
    output = visual.forward_intermediates(pixels, indices=[layer - 1 for layer in LAYERS],
                                          intermediates_only=True, output_fmt="NLC", output_extra_tokens=True)
    pooled = visual.ln_post(output["image_intermediates_prefix"][-1][:, 0]) @ visual.proj
    return output["image_intermediates"], pooled


def write_json(path,data):
    partial=path.with_suffix(".tmp"); partial.write_text(json.dumps(data,indent=2)); partial.replace(path)

def main(*, fixed_embedding=None):
    p=argparse.ArgumentParser(description="Cache frozen patch features and masks for VisA or MVTec.")
    p.add_argument("--dataset",choices=("visa","mvtec"),required=True)
    p.add_argument("--data-root",default=None); p.add_argument("--out",default=None)
    p.add_argument("--batch",type=int,default=16); p.add_argument("--workers",type=int,default=8)
    p.add_argument("--limit",type=int,default=0,help="cache only the first n rows (quick check)")
    p.add_argument("--size", type=int, choices=(518, 252, 140), default=518)
    if fixed_embedding is None:
        p.add_argument("--embedding", choices=("clip", "dino"), default="clip")
    else:
        p.set_defaults(embedding=fixed_embedding)
    a=p.parse_args()
    size, grid = a.size, a.size // PATCH
    root=Path(a.data_root or DATA_ROOTS[a.dataset]); cache=Path(a.out or feature_cache(a.dataset, a.embedding, size))
    records=visa_records(root) if a.dataset=="visa" else mvtec_records(root)
    if a.limit: records=records[:a.limit]
    n=len(records); assert all((root/r["image"]).is_file() and (not r["mask"] or (root/r["mask"]).is_file()) for r in records), f"Images missing under {root}"
    assert torch.cuda.is_available(), "A CUDA GPU is required."
    specs={f"layer_{l:02d}":((n,grid*grid,WIDTH),"float16") for l in LAYERS}
    specs.update(image_embedding=((n,WIDTH if a.embedding == "dino" else 768),"float16"),valid=((n,grid*grid),"bool"),coverage=((n,grid*grid),"float16"),mask_256=((n,256,256),"bool"))
    cfg=dict(format_version=1,dataset=a.dataset,model="open_clip ViT-L-14-336, OpenAI weights, quick GELU",rows=n,image_size=size,patch_size=PATCH,grid=[grid,grid],layers=list(LAYERS),
             preprocessing=f"RGB; black pad right/bottom to square; PIL bicubic to {size}; CLIP normalization",
             positions=f"24 x 24 positional embedding resized to {grid} x {grid} by open_clip",dtype_forward="CUDA float32, stored as float16",
             layer_NN="patch tokens after transformer block NN, before ln_post; class token removed; not normalized",
             image_embedding="ln_post and projection of the class token after block 24, before L2 normalization",
             head="head.pt holds ln_post and proj; proj(ln_post(layer_24)) gives patch tokens in the text space",
             valid="cell overlaps the unpadded photo",coverage=f"annotated fraction of each 14-pixel cell after nearest resize of the padded mask to {size}",
             mask_256="mask padded like the image; nearest resize to 256; positive values",
             arrays={k:dict(shape=list(s),dtype=d) for k,(s,d) in specs.items()},torch_version=str(torch.__version__),open_clip_version=open_clip.__version__)
    if a.embedding == "dino":
        import transformers
        cfg.update(model=DINO_MODEL, preprocessing=f"RGB; black pad right/bottom to square; PIL bicubic to {size}; ImageNet normalization",
                   positions="DINOv2 interpolated patch positions", layer_NN="block output before final layer norm; CLS removed",
                   image_embedding="final layer-normalized CLS token", transformers_version=transformers.__version__)
        del cfg["head"], cfg["open_clip_version"]
    cache.mkdir(parents=True,exist_ok=True); config_file,state,done=cache/"config.json",cache/"progress.json",cache/"complete.json"
    if config_file.exists(): assert json.loads(config_file.read_text())==cfg, f"Cache settings differ. Use another folder than {cache}"
    if done.exists(): print("Complete cache already available:",cache); return
    need=sum(np.prod(s)*np.dtype(d).itemsize for s,d in specs.values())/2**30
    print(f"{n} images · {need:.1f} GiB · {cache}",flush=True)
    if state.exists():
        start=json.loads(state.read_text())["next_row"]; arrays={k:np.load(cache/f"{k}.npy",mmap_mode="r+") for k in specs}
        assert all(arrays[k].shape==s for k,(s,d) in specs.items())
    else:
        import shutil
        assert shutil.disk_usage(cache).free/2**30>need+5, "Not enough free disk space."
        start=0; arrays={k:np.lib.format.open_memmap(cache/f"{k}.npy",mode="w+",dtype=d,shape=s) for k,(s,d) in specs.items()}
        fields=list(records[0])
        with (cache/"manifest.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
        write_json(config_file,cfg);write_json(state,dict(next_row=0))
    if a.embedding == "dino":
        from transformers import Dinov2Model
        visual = Dinov2Model.from_pretrained(DINO_MODEL).eval().requires_grad_(False).cuda()
    else:
        visual=build_model(size)
        torch.save(dict(ln_post=visual.ln_post.state_dict(),proj=visual.proj.detach().cpu()),cache/"head.pt")
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(Images(root,records,size,a.embedding),range(start,n)),batch_size=a.batch,num_workers=a.workers,shuffle=False)
    row=start; began=time.time(); flushed=start
    with torch.inference_mode():
        for x,valid,coverage,mask in loader:
            # Full precision on purpose: under float16 about 1% of the block-18 and block-24 tokens come out wrong.
            tokens, embedding = extract_features(visual, x.cuda(non_blocking=True), a.embedding)
            end=row+len(x)
            for l,t in zip(LAYERS,tokens):
                data=t.to(torch.float16).cpu().numpy()
                assert data.shape==(len(x),grid*grid,WIDTH) and np.isfinite(data).all(), f"Invalid layer {l} at row {row}"
                arrays[f"layer_{l:02d}"][row:end]=data
            arrays["image_embedding"][row:end]=embedding.to(torch.float16).cpu().numpy()
            arrays["valid"][row:end]=valid.numpy();arrays["coverage"][row:end]=coverage.numpy();arrays["mask_256"][row:end]=mask.numpy()
            row=end
            if row-flushed>=512 or row==n:
                for v in arrays.values(): v.flush()
                write_json(state,dict(next_row=row)); flushed=row
                rate=(row-start)/(time.time()-began)
                print(f"{row}/{n} · {rate:.1f} images/s · about {(n-row)/rate/60:.0f} min left · peak GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
    write_json(done,dict(rows=n)); print("Ready:",cache)
if __name__=="__main__": main()
