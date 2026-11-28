import importlib
mods = ["numpy","pandas","scipy","sklearn","pyarrow","matplotlib","networkx",
        "statsmodels","numba","llvmlite","pgmpy","tigramite","joblib","openpyxl"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"OK    {m:13} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"FAIL  {m:13} {type(e).__name__}: {str(e)[:100]}")
