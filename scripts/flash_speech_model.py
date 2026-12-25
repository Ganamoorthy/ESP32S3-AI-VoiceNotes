"""PlatformIO pre-script: pack the ESP-SR speech model and flash it with the firmware.

ESP-SR does this itself under idf.py, but PlatformIO does not run that build step.
"""

import os
import subprocess

Import("env")  # noqa: F821 - provided by PlatformIO

MODEL_OFFSET = 0x310000
MODEL_MAX_BYTES = 4 * 1024 * 1024  # Both must match the "model" row in partitions.csv.

project_dir = env.subst("$PROJECT_DIR")  # noqa: F821
build_dir = env.subst("$BUILD_DIR")  # noqa: F821
sdkconfig = os.path.join(project_dir, "sdkconfig." + env.subst("$PIOENV"))  # noqa: F821
image = os.path.join(build_dir, "srmodels", "srmodels.bin")


def pack_model(target, source, env):
    component = os.path.join(project_dir, "managed_components", "espressif__esp-sr")
    subprocess.run(
        [env.subst("$PYTHONEXE"), os.path.join(component, "model", "movemodel.py"),
         "-d1", sdkconfig, "-d2", component, "-d3", build_dir],
        check=True, env={**os.environ, "PYTHONUTF8": "1"})
    size = os.path.getsize(image)
    if not 1024 * 1024 < size <= MODEL_MAX_BYTES:
        raise RuntimeError(f"Unexpected speech model size: {size} bytes")


model = env.Command(image, sdkconfig, pack_model)  # noqa: F821
env.Depends(os.path.join("$BUILD_DIR", "firmware.bin"), model)  # noqa: F821
env.Append(FLASH_EXTRA_IMAGES=[(hex(MODEL_OFFSET), image)])  # noqa: F821
