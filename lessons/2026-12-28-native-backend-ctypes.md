# Backend over a native library (TinyASR)

**What happened.** The first backend without a Python package: a Rust `.so` called through ctypes.
Its unit tests ran on gray in an image with no torch, and the service started there with one model.

**Root cause.** `discover_transcribers()` imports every `*_transcriber.py`, so anything a module does
at import time becomes a requirement of every host. The header is the only contract: ctypes checks
nothing, and without declared types it truncates 64-bit pointers to `int`.

**Actionable rule.** Load the library in the constructor, declare `restype` and `argtypes` for every
function used, and pin the library commit in the `Dockerfile`.

```python
# wrong: importing the module needs the .so, and the handle is truncated
lib = ctypes.CDLL("/usr/local/lib/libtinyasr.so")
models = lib.tinyasr_load_file(...)

# right: in the constructor, through the table of signatures
self._lib = _load_library(config.model["lib_path"])
```
