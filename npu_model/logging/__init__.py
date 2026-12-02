"""Raw EventTrace recording configuration."""
__all__ = ["Logger", "LoggerConfig", "RetireType", "LaneType"]


def __getattr__(name):
    if name in __all__:
        from . import logger
        return getattr(logger, name)
    raise AttributeError(name)
