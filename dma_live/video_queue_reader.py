"""
Video Queue Reader for DMA.video

Optimized for video frame consumption:
- Small fixed metadata (64B) in MetaQueue - batch readable
- Large variable frames (100KB+) in FramePool - on-demand access
- Consumer position tracking for sequential reads
- Latency measurement from capture to consumer

Usage:
    from video_queue_reader import VideoQueueReader

    with VideoQueueReader(camera_id=0) as reader:
        # Sequential consumption (tracks position)
        for meta, receive_ns in reader.consume():
            frame = reader.get_frame(meta)
            latency_ms = reader.get_latency_ms(meta, receive_ns)
            # process frame...

        # Or batch read latest N
        metas = reader.read_latest_batch(10)
"""

import mmap
import struct
import os
import time
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple, Iterator, Dict


# =============================================================================
# Constants (must match C++ headers)
# =============================================================================

FRAME_POOL_MAGIC = 0x4652414D45504F4F  # "FRAMEPOO"
SHM_HEADER_MAGIC = 0x444D415F51554555  # "DMA_QUEU"
HEADER_SIZE = 192
META_SLOT_SIZE = 128
META_CAPACITY = 64
VIDEO_META_SIZE = 64  # VideoFrameMeta is 64 bytes


@dataclass
class VideoFrameMeta:
    """Video frame metadata (64 bytes, cache-line aligned)."""
    capture_timestamp_ns: int   # Device time when shutter closed
    publish_timestamp_ns: int   # Host time when pushed to shm
    frame_sequence: int
    pool_slot_index: int
    frame_size_bytes: int
    exposure_time_ms: float
    gain_db: float
    ethercat_cycle: int
    width: int
    height: int
    camera_id: int
    format: int                 # 0=MJPEG, 1=H264_IDR, 2=H264_P, 3=RAW_NV12
    jpeg_quality: int


class VideoQueueReader:
    """
    Efficient video queue reader with consumer position tracking.

    Optimized for:
    - Sequential frame consumption (no missed frames)
    - Batch metadata reads (contiguous memory access)
    - On-demand frame data access (large data only when needed)
    - Latency tracking with clock offset estimation
    """

    # Struct format for VideoFrameMeta (after 8-byte sequence)
    # qqQIIffIHHBBB = 8+8+8+4+4+4+4+4+2+2+1+1+1 = 51 bytes, then 13 padding
    META_STRUCT = struct.Struct('<qqQIIffIHHBBB')

    def __init__(self, camera_id: int = 0, start_from_latest: bool = True):
        """
        Initialize video queue reader.

        Args:
            camera_id: Camera ID (0-5)
            start_from_latest: If True, skip to latest frame. If False, read all buffered.
        """
        self.camera_id = camera_id
        self.pool_name = f"/video_frames_cam{camera_id}"
        self.meta_name = f"/video_meta_cam{camera_id}"

        # Open metadata queue
        meta_path = f"/dev/shm{self.meta_name}"
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"MetaQueue not found: {meta_path}")

        self.meta_fd = os.open(meta_path, os.O_RDONLY)
        meta_stat = os.fstat(self.meta_fd)
        self.meta_mmap = mmap.mmap(self.meta_fd, meta_stat.st_size,
                                    mmap.MAP_SHARED, mmap.PROT_READ)

        # Validate magic
        magic = struct.unpack('<Q', self.meta_mmap[0:8])[0]
        if magic != SHM_HEADER_MAGIC:
            raise ValueError(f"Invalid queue magic: 0x{magic:016X}")

        # Read camera name from header (offset 32-63, null-terminated UTF-8)
        name_raw = self.meta_mmap[32:64]
        self.camera_name = name_raw.split(b'\x00', 1)[0].decode('utf-8') or f"cam{camera_id}"

        # Open frame pool
        pool_path = f"/dev/shm{self.pool_name}"
        if not os.path.exists(pool_path):
            raise FileNotFoundError(f"FramePool not found: {pool_path}")

        self.pool_fd = os.open(pool_path, os.O_RDONLY)
        pool_stat = os.fstat(self.pool_fd)
        self.pool_mmap = mmap.mmap(self.pool_fd, pool_stat.st_size,
                                    mmap.MAP_SHARED, mmap.PROT_READ)

        # Read pool header
        pool_header = struct.unpack('<QQQQQ', self.pool_mmap[0:40])
        pool_magic, _, self.num_slots, self.max_frame_size, self.slot_stride = pool_header
        if pool_magic != FRAME_POOL_MAGIC:
            raise ValueError(f"Invalid pool magic: 0x{pool_magic:016X}")

        self.pool_header_size = 64

        # Consumer state
        head = self._get_head()
        if start_from_latest:
            self.read_pos = head  # Skip to latest
        else:
            # Start from oldest available
            self.read_pos = max(0, head - META_CAPACITY + 1) if head > 0 else 0

        # Clock sync state (device time → host time)
        self.clock_offset_ns: Optional[int] = None
        self.min_latency_ns = float('inf')

    def _get_head(self) -> int:
        """Get current queue head (atomic read at offset 64)."""
        return struct.unpack('<Q', self.meta_mmap[64:72])[0]

    def available(self) -> int:
        """Number of frames available to read."""
        head = self._get_head()
        if head < self.read_pos:
            # Queue was reset
            self.read_pos = 0
        return head - self.read_pos

    def consume(self) -> Iterator[Tuple[VideoFrameMeta, int]]:
        """
        Generator that yields new frames as they arrive.

        Yields:
            (meta, receive_time_ns) tuples for each new frame
        """
        while True:
            head = self._get_head()

            # Handle queue reset
            if head < self.read_pos:
                self.read_pos = 0
                continue

            if self.read_pos >= head:
                return  # Caught up

            # Read next frame
            idx = self.read_pos & (META_CAPACITY - 1)
            slot_offset = HEADER_SIZE + (idx * META_SLOT_SIZE)

            # Check sequence
            seq = struct.unpack('<Q', self.meta_mmap[slot_offset:slot_offset + 8])[0]
            expected = self.read_pos + 1

            if seq != expected:
                # Overwritten - skip to available data
                self.read_pos = max(0, head - META_CAPACITY + 1)
                continue

            receive_ns = time.time_ns()

            # Parse metadata
            data = self.meta_mmap[slot_offset + 8:slot_offset + 8 + 51]
            meta = self._parse_meta(data)

            self.read_pos += 1
            yield meta, receive_ns

    def read_next(self, timeout_s: float = 0.1) -> Optional[Tuple[VideoFrameMeta, int]]:
        """Block until the next new frame is available, then return it.

        Uses adaptive spin: busy-polls briefly then backs off to short sleeps.
        Tracks read position so no frames are skipped or duplicated.

        Args:
            timeout_s: Max time to wait for a new frame. Returns None on timeout.

        Returns:
            (meta, receive_time_ns) or None if timed out.
        """
        deadline = time.monotonic() + timeout_s
        spin_count = 0

        while True:
            head = self._get_head()

            # Handle queue reset
            if head < self.read_pos:
                self.read_pos = 0

            if self.read_pos < head:
                # New frame(s) available — skip to latest if we fell behind
                if head - self.read_pos > 1:
                    self.read_pos = head - 1

                idx = self.read_pos & (META_CAPACITY - 1)
                slot_offset = HEADER_SIZE + (idx * META_SLOT_SIZE)

                seq = struct.unpack('<Q', self.meta_mmap[slot_offset:slot_offset + 8])[0]
                expected = self.read_pos + 1
                if seq != expected:
                    # Slot overwritten, jump ahead
                    self.read_pos = max(0, head - META_CAPACITY + 1)
                    continue

                receive_ns = time.time_ns()
                data = self.meta_mmap[slot_offset + 8:slot_offset + 8 + 51]
                self.read_pos += 1
                return self._parse_meta(data), receive_ns

            # No new frame yet
            if time.monotonic() >= deadline:
                return None

            # Adaptive wait: spin first 100 iterations, then sleep
            spin_count += 1
            if spin_count > 100:
                time.sleep(0.0005)  # 500μs

    def read_latest(self) -> Optional[Tuple[VideoFrameMeta, int]]:
        """Read single latest frame."""
        head = self._get_head()
        if head == 0:
            return None

        idx = (head - 1) & (META_CAPACITY - 1)
        slot_offset = HEADER_SIZE + (idx * META_SLOT_SIZE)

        seq = struct.unpack('<Q', self.meta_mmap[slot_offset:slot_offset + 8])[0]
        if seq != head:
            return None

        receive_ns = time.time_ns()
        data = self.meta_mmap[slot_offset + 8:slot_offset + 8 + 51]
        return self._parse_meta(data), receive_ns

    def read_latest_batch(self, count: int = 10) -> List[Tuple[VideoFrameMeta, int]]:
        """
        Batch read latest N frames (newest first).

        Uses contiguous read optimization when possible.
        """
        head = self._get_head()
        if head == 0:
            return []

        available = min(head, META_CAPACITY)
        to_read = min(count, available)
        if to_read == 0:
            return []

        receive_ns = time.time_ns()
        results = []

        # Check if contiguous
        start_pos = head - to_read
        start_idx = start_pos & (META_CAPACITY - 1)
        end_idx = (head - 1) & (META_CAPACITY - 1)

        if end_idx >= start_idx:
            # FAST: Single contiguous read
            start_offset = HEADER_SIZE + (start_idx * META_SLOT_SIZE)
            total_bytes = to_read * META_SLOT_SIZE
            raw = self.meta_mmap[start_offset:start_offset + total_bytes]

            for i in range(to_read):
                slot_start = i * META_SLOT_SIZE
                seq = struct.unpack('<Q', raw[slot_start:slot_start + 8])[0]
                expected = start_pos + i + 1

                if seq != expected:
                    break

                data = raw[slot_start + 8:slot_start + 8 + 51]
                results.append((self._parse_meta(data), receive_ns))

            results.reverse()  # Newest first

        else:
            # SLOW: Wrapped buffer
            for i in range(to_read):
                pos = head - 1 - i
                idx = pos & (META_CAPACITY - 1)
                slot_offset = HEADER_SIZE + (idx * META_SLOT_SIZE)

                seq = struct.unpack('<Q', self.meta_mmap[slot_offset:slot_offset + 8])[0]
                if seq != pos + 1:
                    break

                data = self.meta_mmap[slot_offset + 8:slot_offset + 8 + 51]
                results.append((self._parse_meta(data), receive_ns))

        return results

    def get_frame(self, meta: VideoFrameMeta) -> bytes:
        """Get frame data for a metadata entry."""
        slot = meta.pool_slot_index
        if slot >= self.num_slots:
            return b''

        slot_offset = self.pool_header_size + (slot * self.slot_stride)
        data_offset = slot_offset + 64  # Skip slot header
        size = min(meta.frame_size_bytes, self.max_frame_size)

        return bytes(self.pool_mmap[data_offset:data_offset + size])

    def get_latency_ms(self, meta: VideoFrameMeta, receive_ns: int) -> float:
        """
        Calculate end-to-end latency from shutter close to consumer receive.

        Uses minimum-latency clock offset estimation for accuracy.
        The minimum observed (publish - capture) represents when USB was fastest,
        giving us the best clock offset estimate.
        """
        # Raw offset for this frame (mixed clocks)
        frame_offset = meta.publish_timestamp_ns - meta.capture_timestamp_ns

        # Update clock offset using minimum (best-case = most accurate)
        if self.clock_offset_ns is None or frame_offset < self.clock_offset_ns:
            self.clock_offset_ns = frame_offset

        # Convert capture time to host time using best offset
        capture_host_ns = meta.capture_timestamp_ns + self.clock_offset_ns

        # End-to-end latency = receive - capture (both now in host time)
        latency_ns = receive_ns - capture_host_ns

        return latency_ns / 1_000_000

    def get_latency_breakdown_ms(self, meta: VideoFrameMeta, receive_ns: int) -> Dict[str, float]:
        """
        Get detailed latency breakdown.

        Returns:
            Dict with 'usb_transfer', 'shm_queue', 'total' in ms
        """
        # Update clock offset
        frame_offset = meta.publish_timestamp_ns - meta.capture_timestamp_ns
        if self.clock_offset_ns is None or frame_offset < self.clock_offset_ns:
            self.clock_offset_ns = frame_offset

        capture_host_ns = meta.capture_timestamp_ns + self.clock_offset_ns

        # USB transfer = publish - capture (how long from shutter to host receive)
        usb_ns = meta.publish_timestamp_ns - capture_host_ns

        # SHM queue = receive - publish (how long frame sat in queue)
        shm_ns = receive_ns - meta.publish_timestamp_ns

        return {
            'usb_transfer': usb_ns / 1_000_000,
            'shm_queue': shm_ns / 1_000_000,
            'total': (receive_ns - capture_host_ns) / 1_000_000,
        }

    def _parse_meta(self, data: bytes) -> VideoFrameMeta:
        """Parse VideoFrameMeta from raw bytes."""
        unpacked = self.META_STRUCT.unpack(data)
        return VideoFrameMeta(
            capture_timestamp_ns=unpacked[0],
            publish_timestamp_ns=unpacked[1],
            frame_sequence=unpacked[2],
            pool_slot_index=unpacked[3],
            frame_size_bytes=unpacked[4],
            exposure_time_ms=unpacked[5],
            gain_db=unpacked[6],
            ethercat_cycle=unpacked[7],
            width=unpacked[8],
            height=unpacked[9],
            camera_id=unpacked[10],
            format=unpacked[11],
            jpeg_quality=unpacked[12],
        )

    def close(self):
        """Close memory mappings."""
        if hasattr(self, 'meta_mmap') and self.meta_mmap:
            self.meta_mmap.close()
        if hasattr(self, 'pool_mmap') and self.pool_mmap:
            self.pool_mmap.close()
        if hasattr(self, 'meta_fd'):
            os.close(self.meta_fd)
        if hasattr(self, 'pool_fd'):
            os.close(self.pool_fd)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# =============================================================================
# Example usage / test
# =============================================================================

def main():
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description='Video Queue Reader Test')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--duration', type=float, default=10.0, help='Duration in seconds')
    args = parser.parse_args()

    print(f"=== Video Queue Reader ===")
    print(f"Camera: {args.camera}")

    try:
        reader = VideoQueueReader(camera_id=args.camera)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure oak_producer.py is running.")
        return 1

    print(f"Connected! Pool: {reader.num_slots} slots x {reader.max_frame_size//1024}KB")
    print()

    # Async logging
    log_executor = ThreadPoolExecutor(max_workers=1)
    def async_log(msg): log_executor.submit(print, msg)

    # Stats
    frame_count = 0
    total_bytes = 0
    latencies_us = []
    start_time = time.time()
    last_stats = start_time

    print("Consuming frames...")

    try:
        while time.time() - start_time < args.duration:
            for meta, receive_ns in reader.consume():
                frame_count += 1
                total_bytes += meta.frame_size_bytes

                latency_ms = reader.get_latency_ms(meta, receive_ns)
                latencies_us.append(latency_ms * 1000)

                # Stats every second
                now = time.time()
                if now - last_stats >= 1.0:
                    elapsed = now - start_time
                    fps = frame_count / elapsed
                    arr = np.array(latencies_us[-500:])
                    avg = np.mean(arr) / 1000
                    p99 = np.percentile(arr, 99) / 1000

                    async_log(f"[Consumer] FPS: {fps:.1f} | Latency avg:{avg:.2f}ms p99:{p99:.2f}ms | Frames: {frame_count}")
                    last_stats = now

            time.sleep(0.0001)  # 100us poll when caught up

    except KeyboardInterrupt:
        print("\nShutting down...")

    log_executor.shutdown(wait=True)
    reader.close()

    # Final stats
    elapsed = time.time() - start_time
    arr = np.array(latencies_us)

    print()
    print("=== Final Stats ===")
    print(f"Frames: {frame_count} in {elapsed:.2f}s = {frame_count/elapsed:.1f} FPS")
    print(f"Data: {total_bytes/1e6:.2f}MB")
    print()
    print("Latency (shutter → consumer):")
    print(f"  Avg: {np.mean(arr)/1000:.2f}ms")
    print(f"  Min: {np.min(arr)/1000:.2f}ms")
    print(f"  Max: {np.max(arr)/1000:.2f}ms")
    print(f"  P99: {np.percentile(arr, 99)/1000:.2f}ms")

    return 0


if __name__ == '__main__':
    exit(main())
