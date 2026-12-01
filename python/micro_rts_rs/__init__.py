"""Rust-native simultaneous-order RTS benchmark."""

from ._native import verify_replay
from .env import BatchedEnv, RelayEnv, parallel_env

__all__ = ["BatchedEnv", "RelayEnv", "parallel_env", "verify_replay", "NativeMicroRTS", "MicroRTSEnv"]

def __getattr__(name):
    if name=="NativeMicroRTS":
        from .competition import NativeMicroRTS
        return NativeMicroRTS
    if name=="MicroRTSEnv":
        from .competition_env import MicroRTSEnv
        return MicroRTSEnv
    raise AttributeError(name)
