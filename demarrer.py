"""Start locally from a console. Read the optional local AISStream key."""
import getpass
import os
from pathlib import Path
import sys


def load_ais_key(path):
    if os.getenv("AISSTREAM_API_KEY", "").strip() or not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == "AISSTREAM_API_KEY":
            key = value.strip().strip(chr(34) + chr(39)).strip()
            if key:
                os.environ["AISSTREAM_API_KEY"] = key
                return


def main():
    os.chdir(Path(__file__).resolve().parent)
    load_ais_key(Path(".env"))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    # Windows may preserve an existing mixed-case package directory.
    if "seaguard" not in os.listdir(".") and Path("SeaGuard/__init__.py").is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("seaguard", "SeaGuard/__init__.py")
        package = importlib.util.module_from_spec(spec)
        sys.modules["seaguard"] = package
        spec.loader.exec_module(package)
    import uvicorn
    mode = "demo"
    if "--live" in sys.argv:
        if not os.getenv("AISSTREAM_API_KEY"):
            os.environ["AISSTREAM_API_KEY"] = getpass.getpass("Cle AISStream (masquee) : ").strip()
        if os.getenv("AISSTREAM_API_KEY"):
            mode = "live"
    print(f"Ouvrir http://127.0.0.1:8000/dashboard/#{mode}", flush=True)
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
