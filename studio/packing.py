"""Reference-aligned FL2VA latent patchification and packed-sequence metadata.

This module deliberately stops before transformer execution. It converts VAE
latents into the exact per-modality row layouts and builds the [text|cond|audio|video]
position/tag/index metadata used by the joint H3 sequence.
"""
from __future__ import annotations

import math
import numpy as np
import torch

PATCH_T, PATCH_H, PATCH_W = 1, 2, 2
VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32
AUDIO_STEREO = 2
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
T_GROUP = 5
INTERP = 32.0


def patchify_video(latent: torch.Tensor) -> torch.Tensor:
    """[1,24,T,H,W] -> [T*(H/2)*(W/2),96], reference channel/patch order."""
    if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[1] != VIDEO_CHANNELS:
        raise ValueError(f"Expected video latent [1,24,T,H,W], got {tuple(latent.shape)}")
    _, c, ft, fh, fw = map(int, latent.shape)
    if ft % PATCH_T or fh % PATCH_H or fw % PATCH_W:
        raise ValueError("Video latent T/H/W must be divisible by patch size (1,2,2)")
    t, h, w = ft // PATCH_T, fh // PATCH_H, fw // PATCH_W
    rows = latent.reshape(1,c,t,PATCH_T,h,PATCH_H,w,PATCH_W)
    rows = rows.permute(0,2,4,6,1,3,5,7)
    return rows.reshape(t*h*w, c*PATCH_T*PATCH_H*PATCH_W).contiguous()


def unpatchify_video(rows: torch.Tensor, latent_shape: tuple[int,int,int]) -> torch.Tensor:
    """Inverse of patchify_video; latent_shape is (T,H,W)."""
    ft, fh, fw = map(int, latent_shape)
    if fh % 2 or fw % 2:
        raise ValueError("Latent H/W must be even")
    t,h,w = ft,fh//2,fw//2
    if rows.ndim != 2 or rows.shape != (t*h*w, VIDEO_CHANNELS*4):
        raise ValueError(f"Expected patch rows {(t*h*w, VIDEO_CHANNELS*4)}, got {tuple(rows.shape)}")
    packed = rows.reshape(1,t,h,w,VIDEO_CHANNELS,1,2,2)
    return packed.permute(0,4,1,5,2,6,3,7).reshape(1,VIDEO_CHANNELS,ft,fh,fw).contiguous()


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    """[channels,32,T] -> [channels*T,32], channel-major as reference."""
    if latent.ndim != 3 or latent.shape[1] != AUDIO_CHANNELS:
        raise ValueError(f"Expected audio latent [channels,32,T], got {tuple(latent.shape)}")
    return latent.permute(0,2,1).reshape(-1,AUDIO_CHANNELS).contiguous()


def unpack_audio(rows: torch.Tensor, channels: int, steps: int) -> torch.Tensor:
    if rows.shape != (channels*steps,AUDIO_CHANNELS):
        raise ValueError(f"Expected audio rows {(channels*steps,AUDIO_CHANNELS)}, got {tuple(rows.shape)}")
    return rows.reshape(channels,steps,AUDIO_CHANNELS).permute(0,2,1).contiguous()


def _axis_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0-ratio)*0.5
    right = left+ratio
    return torch.from_numpy(np.linspace(left,right,dim//patch,endpoint=False)).to(torch.float64)*INTERP


def _video_time_grid(n: int, origin: float) -> torch.Tensor:
    spans = torch.tensor([FRAME_RESCALE*FRAME_PER_TOKEN[k%T_GROUP] for k in range(n)],dtype=torch.float64)
    return origin + torch.cat((torch.zeros(1,dtype=torch.float64),spans[:-1].cumsum(0)))


def _temporal_span(n: int) -> float:
    spans=np.ones(int(n),dtype=np.float64)*FRAME_RESCALE
    for i,m in enumerate(FRAME_PER_TOKEN):
        spans[i::T_GROUP]*=m
    return float(spans.sum())


def build_packed_fl2va(
    text_len: int,
    latent_shape: tuple[int,int,int],
    audio_t: int,
    *,
    keyframe_indices: tuple[int,...] | list[int] = (),
    audio_channels: int = AUDIO_STEREO,
) -> dict:
    """Build exact compact FL2VA [text|keyframes|audio|video] metadata.

    latent_shape is the *actual VAE latent* (T,H,W), not pixel dimensions.
    Keyframe rows are supplied separately by the caller, in keyframe_indices order.
    """
    lt,lh,lw=map(int,latent_shape)
    text_len,audio_t,audio_channels=int(text_len),int(audio_t),int(audio_channels)
    if text_len<1 or audio_t<1 or audio_channels not in (1,2):
        raise ValueError("text_len/audio_t must be positive; audio_channels must be 1 or 2")
    if lt<1 or lh<2 or lw<2 or lh%2 or lw%2:
        raise ValueError("Video latent geometry requires T>0 and even H/W")
    if any(i not in (0,-1) for i in keyframe_indices):
        raise ValueError("FL2VA keyframe indices must be 0 and/or -1")
    ph,pw=lh//2,lw//2
    frame_rows=ph*pw
    video_rows=lt*frame_rows
    cond_rows=len(keyframe_indices)*frame_rows
    audio_rows=audio_t*audio_channels
    seq_len=text_len+cond_rows+audio_rows+video_rows
    text_start=0
    cond_start=text_len
    audio_start=cond_start+cond_rows
    video_start=audio_start+audio_rows

    text_pos=torch.arange(text_start,text_len,dtype=torch.long)
    cond_pos=torch.arange(cond_start,audio_start,dtype=torch.long)
    audio_pos=torch.arange(audio_start,video_start,dtype=torch.long)
    video_pos=torch.arange(video_start,seq_len,dtype=torch.long)
    img_pos=torch.cat((cond_pos,video_pos))
    update_mask=torch.cat((torch.zeros(cond_rows,dtype=torch.bool),torch.ones(video_rows,dtype=torch.bool)))

    g=torch.zeros(seq_len,3,dtype=torch.float64)
    g[:text_len,0]=torch.arange(text_len,dtype=torch.float64)
    sqrt_area=math.sqrt(lh*lw)
    hg=_axis_grid(lh,2,sqrt_area)
    wg=_axis_grid(lw,2,sqrt_area)
    hh,ww=torch.meshgrid(hg,wg,indexing="ij")
    spatial=torch.stack((hh.flatten(),ww.flatten()),dim=-1)
    time_grid=_video_time_grid(lt,float(text_len))
    temporal_span=_temporal_span(lt)
    for j,idx in enumerate(keyframe_indices):
        row0=cond_start+j*frame_rows
        g[row0:row0+frame_rows,0]=float(text_len) if idx==0 else float(text_len)+temporal_span-FRAME_RESCALE
        g[row0:row0+frame_rows,1:]=spatial
    video_grid=torch.empty(lt,frame_rows,3,dtype=torch.float64)
    video_grid[:,:,0]=time_grid[:,None]
    video_grid[:,:,1:]=spatial[None]
    g[video_start:]=video_grid.reshape(-1,3)

    audio_time=float(text_len)+torch.arange(audio_t,dtype=torch.float64)
    g[audio_start:video_start,0]=audio_time.repeat(audio_channels)
    g[audio_start:video_start,2]=torch.cat((
        torch.full((audio_t,),float(wg[0]),dtype=torch.float64),
        torch.full((audio_rows-audio_t,),float(wg[-1]),dtype=torch.float64),
    ))
    tags=torch.full((seq_len,),-1,dtype=torch.long)
    tags[text_pos]=1
    tags[cond_pos]=0
    tags[audio_pos]=2
    tags[video_pos]=0
    return {
        "seq_len":seq_len,"text_pos":text_pos,"cond_pos":cond_pos,
        "audio_pos":audio_pos,"video_pos":video_pos,"img_pos":img_pos,
        "update_mask":update_mask,"position_ids":g.unsqueeze(0),
        "token_tags":tags,"cu_seqlens":torch.tensor([0,seq_len],dtype=torch.int32),
        "text_len":text_len,"cond_rows":cond_rows,"audio_rows":audio_rows,
        "video_rows":video_rows,"audio_t":audio_t,"audio_channels":audio_channels,
        "latent_shape":(lt,lh,lw),"latent_h_patched":ph,"latent_w_patched":pw,
    }



def _load_f32_linear(reader_tensors: dict, prefix: str, in_features: int,
                     out_features: int, device: str | torch.device) -> torch.nn.Linear:
    """Load a small checkpoint F32 projection using GGUF's reversed dimensions."""
    import numpy as np
    from gguf import GGMLQuantizationType

    weight_name = prefix + ".weight"
    bias_name = prefix + ".bias"
    if weight_name not in reader_tensors or bias_name not in reader_tensors:
        raise KeyError(f"Missing {weight_name} or {bias_name}")
    wt = reader_tensors[weight_name]
    bt = reader_tensors[bias_name]
    if wt.tensor_type != GGMLQuantizationType.F32 or bt.tensor_type != GGMLQuantizationType.F32:
        raise TypeError(f"{prefix}: expected F32 weight and bias, got {wt.tensor_type}/{bt.tensor_type}")
    raw_w = np.asarray(wt.data)
    raw_b = np.asarray(bt.data)
    if raw_w.size != in_features * out_features or raw_b.size != out_features:
        raise ValueError(f"{prefix}: unexpected tensor element counts {raw_w.size}/{raw_b.size}")
    # GGUF metadata lists dimensions in reversed PyTorch order.
    weight = torch.from_numpy(raw_w.reshape(out_features, in_features).copy())
    bias = torch.from_numpy(raw_b.reshape(out_features).copy())
    layer = torch.nn.Linear(in_features, out_features, bias=True, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
    return layer.to(device=device)


def load_fl2va_input_projections(
    gguf_path: str,
    *,
    device: str | torch.device = "cuda",
) -> tuple[torch.nn.Linear, torch.nn.Linear]:
    """Load actual F32 video/audio patch projections from the FL2VA GGUF."""
    from pathlib import Path
    from gguf import GGUFReader

    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = GGUFReader(str(path), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    video = _load_f32_linear(tensors, "video_patch_proj", 96, 5376, device)
    audio = _load_f32_linear(tensors, "audio_patch_proj", 32, 5376, device)
    del tensors, reader
    return video, audio


def assemble_joint_embeddings(
    text_embeddings: torch.Tensor,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    packed: dict,
    *,
    video_projection: torch.nn.Module,
    audio_projection: torch.nn.Module,
) -> torch.Tensor:
    """Project actual modality rows and scatter into one packed H3 hidden sequence.

    text_embeddings must already be condition_proj + token-refiner output [1,L,5376].
    The caller must insert keyframe latent rows in packed['cond_pos'] order when enabled;
    this initial helper supports T2VA (cond_rows=0) only.
    """
    if packed["cond_rows"] != 0:
        raise NotImplementedError("Keyframe latent insertion is the next FL2VA extension; use T2VA here.")
    if text_embeddings.ndim!=3 or text_embeddings.shape[0]!=1 or text_embeddings.shape[-1]!=5376:
        raise ValueError("Expected refined text embeddings [1,L,5376]")
    if text_embeddings.shape[1]!=packed["text_len"]:
        raise ValueError("Text token count does not match packed metadata")
    video_rows=patchify_video(video_latent)
    audio_rows=pack_audio(audio_latent)
    if video_rows.shape[0]!=packed["video_rows"] or audio_rows.shape[0]!=packed["audio_rows"]:
        raise ValueError("Latent row counts do not match packed metadata")
    device=video_projection.weight.device
    v=video_projection(video_rows.to(device=device,dtype=video_projection.weight.dtype))
    a=audio_projection(audio_rows.to(device=audio_projection.weight.device,dtype=audio_projection.weight.dtype))
    t=text_embeddings[0].to(device=device,dtype=v.dtype)
    if v.shape[-1]!=5376 or a.shape[-1]!=5376:
        raise ValueError("Input projections must produce hidden width 5376")
    hidden=torch.empty((packed["seq_len"],5376),device=device,dtype=t.dtype)
    hidden[packed["text_pos"].to(device)]=t
    hidden[packed["audio_pos"].to(device)]=a.to(device=device,dtype=t.dtype)
    hidden[packed["video_pos"].to(device)]=v.to(dtype=t.dtype)
    return hidden.unsqueeze(0)
