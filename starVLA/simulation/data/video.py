"""LeRobot v3 的视频按数据行读取。每个加载进程独立持有有界的 RGB 缓存。"""
from bisect import bisect_right
from collections import OrderedDict
from fractions import Fraction
from operator import index

import numpy as np


class VideoView:
    """按文件内时间戳定位，退到关键帧后逐帧校验，不跨文件套用上一段偏移。"""

    def __init__(self, data, key, size, budget):
        self.size, self.fps, self.key = size, data.meta.fps, key
        frame_bytes = size*size*3
        if type(budget) is not int or budget < frame_bytes:
            raise ValueError(f"{key} 的视频缓存至少需要一帧 {frame_bytes} 字节")
        self.capacity = budget // frame_bytes
        self._cache = OrderedDict()
        self.cached = 0
        self.paths, self.starts = [], []
        cursor = 0
        seen = set()
        for i, ep in enumerate(data.meta.episodes):
            start, end = ep["dataset_from_index"], ep["dataset_to_index"]
            if start != cursor or end <= start:
                raise ValueError(f"{key} 的第 {i} 回合与数据行不连续")
            path = data.root / data.meta.get_video_file_path(i, key)
            if not self.paths or self.paths[-1] != path:
                if path in seen:
                    raise ValueError(f"{key} 的视频分片不连续")
                seen.add(path)
                self.paths.append(path)
                self.starts.append(start)
            first = ep[f"videos/{key}/from_timestamp"] * self.fps
            last = ep[f"videos/{key}/to_timestamp"] * self.fps
            # ManiSkill 官方脚本写最后一帧时刻，LeRobot 写右开区间的结束时刻。
            a, b = start-self.starts[-1], end-self.starts[-1]
            if not (abs(first-a) < .05 and min(abs(last-b), abs(last-b+1)) < .05):
                raise ValueError(f"视频与动作行错位 {key} episode={i}")
            cursor = end
        if not cursor or cursor != len(data):
            raise ValueError(f"{key} 的视频清单与数据长度不一致")
        self.starts.append(cursor)
        self.length = cursor
        self.block = min(16, self.capacity)
        if cursor <= self.capacity:
            # 小数据集一次顺序解码。大数据集仅在命中时解码对应片段。
            self.block = cursor
            for i, start in enumerate(self.starts[:-1]):
                self._load(i, start)

    def _load(self, part, start):
        import av

        first, stop = self.starts[part:part+2]
        count = min(self.block, stop-start)
        # 分配之前先逐出旧块。对外返回拷贝，避免一帧引用整个被逐出的块。
        while self.cached + count > self.capacity:
            self.cached -= len(self._cache.popitem(last=False)[1])
        path = self.paths[part]
        out = np.empty((count, self.size, self.size, 3), np.uint8)
        with av.open(str(path)) as file:
            stream = file.streams.video[0]
            stream.thread_count = 1
            unit = stream.time_base
            if ((stream.width, stream.height) != (self.size, self.size)
                    or stream.frames not in (0, stop-first) or stream.average_rate != self.fps):
                raise ValueError(f"视频尺寸、帧数或频率错误 {path}")
            offset = start-first
            if offset:
                file.seek(int(Fraction(offset, self.fps)/unit), stream=stream, backward=True)
            n = 0
            for frame in file.decode(stream):
                if frame.pts is None:
                    raise ValueError(f"缺少视频时间戳 {path}")
                pos = frame.pts * unit * self.fps
                if not n and pos < offset - Fraction(1, 20):
                    continue
                if n >= count or abs(pos-offset-n) >= Fraction(1, 20):
                    raise ValueError(f"视频帧时间戳与动作错位 {path}，期望帧 {offset+n}，实际 {pos}")
                out[n] = frame.to_ndarray(format="rgb24")
                n += 1
                if n == count and (start+count < stop or stream.frames):
                    break
            if n != count:
                raise ValueError(f"视频分片提前结束 {path}，需要 {count} 帧，只读到 {n} 帧")
        self._cache[start] = out
        self.cached += count
        return out

    def __getitem__(self, i):
        i = index(i)
        if not 0 <= i < self.length:
            raise IndexError(i)
        part = bisect_right(self.starts, i)-1
        start = i - (i-self.starts[part]) % self.block
        block = self._cache.get(start)
        if block is None:
            block = self._load(part, start)
        else:
            self._cache.move_to_end(start)
        return block[i-start].copy()

    def __len__(self):
        return self.length


def read_view(data, key, size, budget):
    return VideoView(data, key, size, budget)
