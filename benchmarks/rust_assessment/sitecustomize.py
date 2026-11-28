"""Opt-in startup hook, used only to exercise the existing CLI regression in Rust mode."""
import os

mode = os.environ.get("MACHUPX_ASSESSMENT_BACKEND")
if mode:
    try:
        if os.environ.get("MACHUPX_ASSESSMENT_AIRFOIL") == "cached":
            from assessment_airfoil_cache import install_cache
            install_cache()
        from runtime_patch import install_backend
        install_backend(mode)
    except BaseException as exc:
        # sitecustomize normally reports errors and continues. Terminate instead
        # so a broken prototype cannot silently fall back to Python in a test.
        import sys
        sys.stderr.write(f"MachUpX assessment startup failed: {exc}\n")
        os._exit(70)
