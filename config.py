"""Local application settings. No network services or models are loaded here."""

# auto retries a failed NVENC encode with CPU libx264. Explicit values disable
# fallback, which is useful when troubleshooting a particular encoder.
VIDEO_ENCODER = 'auto'  # 'auto', 'h264_nvenc', or 'libx264'

# auto decodes the source on an NVIDIA GPU (NVDEC) when FFmpeg can, and falls
# back to the CPU for that clip if the GPU decode fails. 'cpu' always decodes
# on the CPU. NVDEC decodes 1080p60 AV1 about 2x faster than the CPU here.
VIDEO_DECODER = 'auto'  # 'auto' or 'cpu'

# Clips rendered at the same time. Each render uses the CPU for filters and
# captions and the GPU for decode/encode, so two overlap well on a laptop.
RENDER_WORKERS = 2

# If strict editorial review selects nothing, render the best scored usable
# moments as clearly marked drafts. Set False to require strict highlights only.
ALLOW_DRAFT_CLIPS = True

# When assets/music or assets/sfx is empty, clips use the royalty-free sounds that
# sounds.py makes in assets/generated: a quiet "chill" music bed, ducked under the
# speaker, and pop/ding/whoosh/impact accents. Set False to leave clips without them.
CLIP_GENERATED_MUSIC = True
CLIP_GENERATED_SFX = True

# One uploaded video file. Through a shared link a visitor may send this much at most; on the owner's own PC only the
# room on the disk limits a file. Either way this much of the disk stays free.
SHARED_UPLOAD_LIMIT_GB = 4
UPLOAD_DISK_RESERVE_GB = 5

