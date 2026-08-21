"""模拟第三方插件包：里面就是两个普通函数，啥都不依赖。"""


def register_ascend():
    # 真实场景：检测到 NPU 就返回平台类名，没检测到就返回 None
    return "AscendPlatform"


def register_cuda():
    # 模拟"没检测到 GPU"
    return None
