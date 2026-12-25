"""Выполнить все этапы в чистых ядрах Python из текущего окружения."""
import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
from ipykernel.kernelspec import install

ROOT = Path(__file__).resolve().parent


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    os.chdir(ROOT)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      PYDEVD_DISABLE_FILE_VALIDATION="1")
    with TemporaryDirectory() as tmp:
        install(prefix=tmp, kernel_name="churn")
        manager = KernelSpecManager(kernel_dirs=[str(Path(tmp) / "share/jupyter/kernels")])
        for name in ("02_audit", "03_analysis", "04_validation", "05_final"):
            file = ROOT / (name + ".ipynb")
            print("Выполняю", file.name, flush=True)
            nb = nbformat.read(file, as_version=4)
            client = NotebookClient(nb, timeout=360, kernel_name="churn", record_timing=False)
            client.km = client.create_kernel_manager()
            client.km.kernel_spec_manager = manager
            client.owns_km = True
            client.execute()
            nbformat.write(nb, file)
    print("Готово", sys.version.split()[0])


if __name__ == "__main__":
    main()
