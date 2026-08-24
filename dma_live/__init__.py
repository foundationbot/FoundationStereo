"""Live DMA shared-memory I/O for FoundationStereo.

Reads stereo frames from the DMA video queues (/video_meta_camN +
/video_frames_camN), publishes metric depth to the /depth_image ring
(dma_common wire type ethercat_ipc::DepthImageData, via the dma_ipc pybind),
and serves an MJPEG view of the published depth.

video_queue_reader.py is vendored byte-identical from
DMA.streams/python/dma_video/video_queue_reader.py — the canonical Python
reader, also vendored by positronic_control and dino_vision. Do not edit it
here; update the source repo and re-copy.
"""
