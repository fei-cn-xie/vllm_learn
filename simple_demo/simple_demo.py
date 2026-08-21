"""Python 插件注册机制极简演示 —— 几行代码看懂 entry points。

核心概念就一句话：
    entry point = "name -> module:attr" 的映射
    .load()     = import module + getattr(module, attr)
"""

from importlib.metadata import EntryPoint

# ① 发现插件。
# 真实场景里是 importlib.metadata.entry_points(group="...")，它会读所有已安装包的元数据。
# 这里为了不安装包，直接用 EntryPoint 对象手工构造，效果完全一样。
# 每个 EntryPoint 等价于 pyproject.toml 里写的：
#   [project.entry-points."demo.platform_plugins"]
#   ascend = "my_plugins:register_ascend"
#   cuda   = "my_plugins:register_cuda"
plugins = [
    EntryPoint(name="ascend", value="my_plugins:register_ascend", group="demo.platform_plugins"),
    EntryPoint(name="cuda", value="my_plugins:register_cuda", group="demo.platform_plugins"),
]

# ② 逐个加载并调用。
for ep in plugins:
    print(f"{ep.name} -> {ep.value}")
    func = ep.load()          # ★ 动态 import my_plugins 并取出 register_xxx
    print(f"   探测结果: {func()!r}")   # 调用插件函数，返回类名或 None
