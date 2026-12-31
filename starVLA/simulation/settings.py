"""保存仿真参数的最终来源，以及实际执行环境。不会导入规划、渲染或训练依赖。"""
from importlib.metadata import PackageNotFoundError, version
import os
import sys


def mark_sources(cfg, origin, *keys):
    """来源表跟着配置副本走。候选模型加载不能修改其他候选的记录。"""
    if "config_sources" not in cfg:
        return
    prior = cfg["config_sources"]
    skip = {"config_sources", "timing_sources", "runtime_versions", "config_overrides"}
    sources = {k: prior.get(k, "derived") for k in cfg if k not in skip}
    sources.update({k: origin for k in keys if k in sources})
    sources.update({k: v for k, v in cfg.get("timing_sources", {}).items() if k in sources})
    cfg["config_sources"] = sources


def runtime_versions():
    """仅记录已安装的发行包和当前解释器，不假设装了 MPLib 或存在图形桌面。"""
    packages = {}
    for name in ("mani_skill", "sapien", "gymnasium", "torch", "numpy", "mplib", "lerobot", "av", "h5py"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=sys.version.split()[0], executable=sys.executable, packages=packages,
                mplib_loaded="mplib" in sys.modules,
                desktop=bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")),
                vulkan_icd=os.getenv("VK_DRIVER_FILES") or os.getenv("VK_ICD_FILENAMES"))
