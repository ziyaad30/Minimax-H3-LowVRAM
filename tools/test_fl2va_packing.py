"""CPU-only correctness test for FL2VA patchification and packed layout."""
import torch
from studio.packing import (
    patchify_video, unpatchify_video, pack_audio, unpack_audio, build_packed_fl2va
)

def main():
    torch.manual_seed(7)
    video=torch.randn(1,24,32,18,32)
    rows=patchify_video(video)
    assert rows.shape==(4608,96), rows.shape
    restored=unpatchify_video(rows,(32,18,32))
    assert torch.equal(video,restored)
    audio=torch.randn(2,32,202)
    arows=pack_audio(audio)
    assert arows.shape==(404,32), arows.shape
    assert torch.equal(audio,unpack_audio(arows,2,202))

    packed=build_packed_fl2va(17,(32,18,32),202,audio_channels=2)
    assert packed["seq_len"]==5029, packed["seq_len"]
    assert packed["text_pos"].numel()==17
    assert packed["audio_pos"].numel()==404
    assert packed["video_pos"].numel()==4608
    assert packed["cond_rows"]==0
    assert packed["position_ids"].shape==(1,5029,3)
    assert packed["token_tags"].unique().tolist()==[0,1,2]
    assert packed["cu_seqlens"].tolist()==[0,5029]
    assert torch.isfinite(packed["position_ids"]).all()
    print("FL2VA PATCH/PACK PASS | video=(4608,96) audio=(404,32) "
          "text=17 sequence=5029 | patch round-trips exact")

if __name__=="__main__":
    main()
