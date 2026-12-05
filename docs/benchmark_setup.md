# Benchmark resources

The installer creates `.venv-libero` and `.venv-liberoplus` and downloads the repositories under `external/`. The policy server uses its own `.venv` environment.

| Benchmark | Official repository | Revision |
|---|---|---|
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | `f3f4222e5846379e4b8ccfc281fba949309e8554` |
| LIBERO-Plus | https://github.com/sylvestf/LIBERO-plus | `33cecef43ad171c97820ca2c667815a0f0ee240d` |

For LIBERO, follow its official resource preparation instructions. For LIBERO-Plus, download `assets.zip` from the [official asset repository](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main) and extract it under `external/liberoplus/libero/libero/`. The resulting directory must be `external/liberoplus/libero/libero/assets/`, without an extra nested `assets` directory.

LIBERO-Plus also requires ImageMagick and system libraries. Its upstream Ubuntu instructions list `libexpat1`, `libfontconfig1-dev`, `libpython3-stdlib` and `libmagickwand-dev`; install them through your system administrator or package manager. The setup script installs the Python requirements, including Wand, scikit-image and usd-core.

The evaluation wrapper writes a separate `LIBERO_CONFIG_PATH` for each benchmark under `.benchmark-config/` and selects the corresponding `PYTHONPATH`. It defaults to `MUJOCO_GL=egl`; override that variable if your rendering configuration requires another backend.

LIBERO-Plus uses the same suite names as LIBERO with different task lists. Its upstream evaluation instructions specify one rollout per task. Benchmark source, datasets and assets are obtained externally. No root license was found in the selected LIBERO-Plus snapshot; consult the upstream project for applicable terms.
