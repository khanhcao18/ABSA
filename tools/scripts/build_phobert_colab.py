"""Build a self-contained PhoBERT Colab notebook from the current code and Train/Dev."""

import base64
import hashlib
import io
import json
import sys
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa.tools import source_bytes  # noqa: E402


def build_bundle():
    files = {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in sorted((ROOT / "absa").rglob("*.py"))
    }
    for relative in (
        "absa/cli/setup_transformers.py",
        "absa/cli/verify_transformer_smoke.py",
    ):
        files[relative] = source_bytes(relative)
    for relative in (
        "tools/notebooks/phobert_colab_runtime.py",
        "tools/requirements/colab_phobert.txt",
        "experiments/splits/augmented_v1/train.csv",
        "experiments/splits/augmented_v1/dev.csv",
        "experiments/splits/augmented_v1/manifest.json",
        "experiments/exp01_main/protocol.json",
        "experiments/exp01_main/sample_ids.json",
    ):
        files[relative] = (ROOT / relative).read_bytes()
    manifest = dict(
        format_version=1,
        dataset_id="augmented-v1",
        train_samples=16813,
        dev_samples=973,
        test_data_included=False,
        pretrained_weights_included=False,
        files={name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    )
    files["bundle_manifest.json"] = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return buffer.getvalue()


def markdown(source):
    return dict(cell_type="markdown", metadata={}, source=textwrap.dedent(source).strip() + "\n")


def code(source, title=None):
    source = textwrap.dedent(source).strip() + "\n"
    metadata = {}
    if title:
        source = f"# @title {title}\n" + source
        metadata["cellView"] = "form"
    return dict(
        cell_type="code", metadata=metadata, source=source, execution_count=None, outputs=[]
    )


def build_notebook(bundle):
    digest = hashlib.sha256(bundle).hexdigest()
    encoded = base64.b64encode(bundle).decode("ascii")
    blob = (
        "BUNDLE_B64 = (\n" + "\n".join(repr(line) for line in textwrap.wrap(encoded, 100)) + "\n)\n"
    )
    cells = [
        markdown("""
        # Train PhoBERT trên Google Colab GPU

        **LR 2e-5 · tối đa 20 epoch · patience 5 theo Dev pair micro F1.**
        Train **16.813** review, Dev **973** review, cùng bộ dữ liệu ghép đang dùng cho LSTM/Joint.

        1. Upload **chính file `.ipynb` này** vào [Google Colab](https://colab.research.google.com/).
        2. Chọn **Runtime → Change runtime type → GPU**, rồi kết nối.
        3. Chạy các ô từ trên xuống. Cấp quyền mount Drive và đăng nhập Hugging Face khi được hỏi.
        4. Sau smoke test, ô train đầy đủ chạy với cấu hình bên dưới. Có thể chọn **Run all**.

        Notebook đã nhúng mã nguồn và Train/Dev: **không cần clone repo, upload CSV hay dùng `.venv` của Mac**.
        Checkpoint được ghi trực tiếp vào Google Drive. Mac chỉ mở trình duyệt; tính toán chạy trên Colab.
        Nếu đang train cùng run trên Mac, dừng run đó trước khi chuyển.

        [Colab có thể giới hạn/ngắt phiên GPU](https://research.google.com/colaboratory/faq.html).
        Sau khi kết nối lại, mở notebook này và chạy lại từ đầu: nó tự tìm checkpoint đã hoàn thành một epoch.
        Notebook không có thao tác chống timeout và không chấm điểm Test.
        """),
        code(
            """
        RUN_NAME = "phobert_augmented_v1_lr2e5_es5_colab"  # @param {type:"string"}
        DRIVE_FOLDER = "ABSA_PhoBERT"  # @param {type:"string"}
        PRECISION = "fp32"  # @param ["fp32", "fp16"]
        MICRO_BATCH = 8  # @param {type:"integer"}
        ACCUMULATION = 2  # @param {type:"integer"}
        RUN_SMOKE_TEST = True  # @param {type:"boolean"}
        RESUME_FROM = ""  # @param {type:"string"}

        import re
        from pathlib import Path

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", RUN_NAME):
            raise ValueError("RUN_NAME chỉ dùng chữ, số, gạch dưới hoặc gạch nối.")
        if not DRIVE_FOLDER or Path(DRIVE_FOLDER).name != DRIVE_FOLDER or DRIVE_FOLDER in {".", ".."}:
            raise ValueError("DRIVE_FOLDER phải là tên một thư mục trong MyDrive.")
        if MICRO_BATCH < 1 or ACCUMULATION < 1 or MICRO_BATCH * ACCUMULATION != 16:
            raise ValueError("Giữ effective batch 16: ví dụ 8×2, 4×4 hoặc 2×8.")
        if PRECISION not in {"fp32", "fp16"}:
            raise ValueError("PRECISION phải là fp32 hoặc fp16.")
        RECIPE = dict(
            model_name="phobert", learning_rate=2e-5, epochs=20, patience=5,
            batch_size=MICRO_BATCH, gradient_accumulation_steps=ACCUMULATION,
            max_length=128, precision=PRECISION, seed=42,
            weight_decay=0.01, warmup_ratio=0.1, dropout=0.1, clip_norm=1,
            sentiment_loss_weight=1, gradient_checkpointing=True,
        )
        print(RECIPE)
        """,
            "1. Cấu hình (mặc định đã đúng; giảm bộ nhớ bằng 2×8)",
        ),
        code(
            "import base64, hashlib, io, json, zipfile\n"
            "import importlib.util, os, sys\n"
            f"BUNDLE_SHA256 = {digest!r}\n"
            + blob
            + textwrap.dedent("""
            BUNDLE_BYTES = base64.b64decode(BUNDLE_B64)
            if hashlib.sha256(BUNDLE_BYTES).hexdigest() != BUNDLE_SHA256:
                raise ValueError("Notebook bị thiếu/hỏng dữ liệu nhúng. Tải lại file gốc.")
            PROJECT = Path('/content') / ('ABSA_phobert_' + BUNDLE_SHA256[:12])
            PROJECT.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(BUNDLE_BYTES)) as archive:
                BUNDLE_MANIFEST = json.loads(archive.read('bundle_manifest.json'))
                for relative, expected in BUNDLE_MANIFEST['files'].items():
                    target = (PROJECT / relative).resolve()
                    if not target.is_relative_to(PROJECT.resolve()):
                        raise ValueError('Đường dẫn không hợp lệ trong bundle.')
                    payload = archive.read(relative)
                    if hashlib.sha256(payload).hexdigest() != expected:
                        raise ValueError('Hash không đúng: ' + relative)
                    if target.exists() and target.read_bytes() != payload:
                        raise ValueError('File nguồn đã bị sửa: ' + relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.write_bytes(payload)
            sys.path.insert(0, str(PROJECT))
            os.chdir(PROJECT)
            spec = importlib.util.spec_from_file_location(
                'phobert_colab_runtime', PROJECT / 'tools/notebooks/phobert_colab_runtime.py'
            )
            colab_tools = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(colab_tools)
            colab_tools.verify_bundle(PROJECT, BUNDLE_MANIFEST)
            print('Đã giải nén và xác minh source + 16.813 Train / 973 Dev. Không có dữ liệu Test.')
            """),
            "2. Khôi phục source và dữ liệu nhúng (không cần chỉnh ô này)",
        ),
        code(
            """
        from google.colab import drive
        import shutil
        import time

        drive.mount('/content/drive')
        DRIVE_BASE = Path('/content/drive/MyDrive') / DRIVE_FOLDER
        DRIVE_BASE.mkdir(parents=True, exist_ok=True)
        SESSION_ID = str(time.time_ns())
        LOGS = DRIVE_BASE / RUN_NAME / 'logs'
        LOGS.mkdir(parents=True, exist_ok=True)
        snapshot = DRIVE_BASE / 'source_snapshots' / (BUNDLE_SHA256 + '.zip')
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if snapshot.exists():
            if hashlib.sha256(snapshot.read_bytes()).hexdigest() != BUNDLE_SHA256:
                raise ValueError('Bản source trên Drive khác hash notebook.')
        else:
            temporary = snapshot.with_suffix('.tmp')
            temporary.write_bytes(BUNDLE_BYTES)
            temporary.replace(snapshot)
        del BUNDLE_B64, BUNDLE_BYTES
        PATHS = dict(
            vncorenlp=PROJECT / 'cache/vncorenlp',
            text_cache=PROJECT / 'cache/preprocessed.sqlite',
            hf_cache=PROJECT / 'cache/huggingface',
        )
        for path in (PATHS['text_cache'].parent, PATHS['hf_cache']):
            path.mkdir(parents=True, exist_ok=True)
        print('Checkpoint và log sẽ lưu tại:', DRIVE_BASE / RUN_NAME)
        print('Dung lượng trống ổ Colab (GiB):', round(shutil.disk_usage('/content').free / 2**30, 1))
        """,
            "3. Kết nối Google Drive để giữ checkpoint",
        ),
        code(
            """
        import subprocess

        # Giữ PyTorch CUDA được Colab cài sẵn; không cài lại torch.
        if not shutil.which('nvidia-smi'):
            raise RuntimeError('Chưa có GPU. Chọn Runtime → Change runtime type → GPU rồi kết nối lại.')
        subprocess.run(['nvidia-smi'], check=True)
        if not shutil.which('java'):
            subprocess.run(['apt-get', 'update', '-qq'], check=True)
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jdk-headless'], check=True)
        java = Path(shutil.which('java')).resolve()
        os.environ['JAVA_HOME'] = str(java.parent.parent)
        subprocess.run([str(java), '-version'], check=True)
        subprocess.run([
            sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check',
            '-r', str(PROJECT / 'tools/requirements/colab_phobert.txt'),
        ], check=True)

        import torch
        from importlib.metadata import version

        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch không nhận CUDA. Kết nối lại GPU runtime; không chạy fallback CPU.')
        from packaging.version import Version
        if Version(torch.__version__.split('+')[0]) < Version('2.6'):
            raise RuntimeError('Trainer cần torch >= 2.6; dùng GPU runtime Colab mới.')
        print('GPU:', torch.cuda.get_device_name(0))
        print('VRAM (GiB):', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
        versions = {name: version(name) for name in [
            'torch', 'transformers', 'numpy', 'pandas', 'scikit-learn', 'py_vncorenlp',
        ]}
        colab_tools.write_json(LOGS / (SESSION_ID + '_packages.json'), versions)
        print(versions)
        """,
            "4. Cài Java và thư viện; kiểm tra GPU CUDA",
        ),
        markdown("""
        ## Quyền tải PhoBERT

        Mở [vinai/phobert-base-v2](https://huggingface.co/vinai/phobert-base-v2), đăng nhập
        và chấp nhận điều kiện truy cập nếu nguồn yêu cầu. Tạo token có quyền đọc tại
        [Hugging Face Tokens](https://huggingface.co/settings/tokens).

        Có thể thêm token vào **Colab Secrets** (biểu tượng chìa khóa), tên `HF_TOKEN`, bật quyền
        truy cập cho notebook; hoặc nhập vào ô ẩn khi được hỏi. Token không được đưa vào command,
        file notebook hoặc Google Drive. [Tài liệu đăng nhập](https://huggingface.co/docs/huggingface_hub/en/package_reference/authentication).
        """),
        code(
            """
        from getpass import getpass
        from huggingface_hub import get_token, hf_hub_download, login
        from absa.transformer_absa.common import MODELS

        token = get_token()
        if not token:
            try:
                from google.colab import userdata
                token = userdata.get('HF_TOKEN')
            except Exception:
                token = None
        if not token:
            token = getpass('Dán HF token có quyền đọc (nội dung được ẩn): ').strip()
        if not token:
            raise ValueError('Chưa có token để tải PhoBERT.')
        login(token=token, add_to_git_credential=False)
        os.environ['HF_TOKEN'] = token
        del token
        spec = MODELS['phobert']
        hf_hub_download(
            spec['identifier'], 'config.json', revision=spec['revision'],
            cache_dir=PATHS['hf_cache'],
        )
        print('Đã truy cập được PhoBERT revision:', spec['revision'])
        """,
            "5. Đăng nhập Hugging Face (token được ẩn)",
        ),
        code(
            """
        persistent_assets = DRIVE_BASE / 'shared/vncorenlp'
        if persistent_assets.exists():
            shutil.copytree(persistent_assets, PATHS['vncorenlp'], dirs_exist_ok=True)
        colab_tools.execute([
            sys.executable, '-u', '-m', 'absa.cli.setup_transformers', '--segmenter',
            '--vncorenlp-dir', str(PATHS['vncorenlp']),
        ], PROJECT, LOGS / (SESSION_ID + '_segmenter.log'))
        shutil.copytree(PATHS['vncorenlp'], persistent_assets, dirs_exist_ok=True)

        INPUT_AUDIT = LOGS / (SESSION_ID + '_inputs.json')
        colab_tools.execute([
            sys.executable, '-u', '-m', 'absa.cli.audit_transformer_training', '--models', 'phobert',
            '--train', str(PROJECT / 'experiments/splits/augmented_v1/train.csv'),
            '--dev', str(PROJECT / 'experiments/splits/augmented_v1/dev.csv'),
            '--data-manifest', str(PROJECT / 'experiments/splits/augmented_v1/manifest.json'),
            '--max-length', '128', '--vncorenlp-dir', str(PATHS['vncorenlp']),
            '--text-cache', str(PATHS['text_cache']), '--hf-cache', str(PATHS['hf_cache']),
            '--output', str(INPUT_AUDIT),
        ], PROJECT, LOGS / (SESSION_ID + '_inputs.log'))
        audit = json.loads(INPUT_AUDIT.read_text())
        if audit['status'] != 'verified_training_inputs':
            raise RuntimeError('Kiểm tra Train/Dev chưa đạt; không bắt đầu train.')
        INPUT_SIGNATURE = dict(
            data_manifest_sha256=audit['data_manifest_sha256'],
            preprocessing_signature=audit['models']['phobert']['preprocessing_signature'],
            revision=audit['models']['phobert']['revision'],
            max_length=128,
        )
        print('Train 16.813 / Dev 973: đã kiểm tra hash, preprocessing và tokenizer. Test không được đọc.')
        """,
            "6. Chuẩn bị VnCoreNLP và kiểm tra toàn bộ Train/Dev",
        ),
        code(
            """
        if RUN_SMOKE_TEST:
            smoke = PROJECT / 'smoke_tests' / SESSION_ID
            command = colab_tools.training_command(PROJECT, smoke, RECIPE, PATHS, smoke=True)
            colab_tools.execute(command, PROJECT, LOGS / (SESSION_ID + '_smoke_train.log'))
            colab_tools.execute([
                sys.executable, '-u', '-m', 'absa.cli.verify_transformer_smoke',
                '--run', str(smoke), '--device', 'cuda',
            ], PROJECT, LOGS / (SESSION_ID + '_smoke_reload.log'))
            result = json.loads((smoke / 'reload_cuda.json').read_text())
            if result['status'] != 'passed':
                raise RuntimeError('Smoke test chưa đạt; không train đầy đủ.')
            colab_tools.write_json(LOGS / (SESSION_ID + '_smoke_verification.json'), result)
            print('Smoke đạt: 32 Train / 8 Dev, backward, optimizer update và reload checkpoint.')
        else:
            print('Đã tắt smoke theo cấu hình. Chỉ nên tắt sau khi máy/recipe này đã chạy smoke thành công.')
        """,
            "7. Smoke test trên GPU thật (mặc định bật)",
        ),
        markdown("""
        ## Train đầy đủ và tự resume

        Ô tiếp theo train toàn bộ Train/Dev; checkpoint/log lưu ở Drive, pretrained cache ở ổ Colab.
        Checkpoint được lưu **sau mỗi epoch**. Ngắt giữa epoch thì phần epoch đó được chạy lại.
        Nếu chưa có `last.pt`, lần chạy mới bắt đầu từ đầu và giữ thư mục cũ để kiểm tra.

        Khi kết nối lại: giữ cùng `RUN_NAME`, precision, batch/accumulation và notebook này, rồi chạy lại
        từ đầu. Notebook tạo attempt mới và resume từ `last.pt` của attempt trước; run đã hoàn tất được bỏ qua.
        Không đổi lịch trình/precision/batch giữa lúc resume. Muốn thí nghiệm cấu hình khác, đổi `RUN_NAME`.
        `RESUME_FROM` có thể trỏ tới thư mục `.../attempts/.../train` của chính notebook này trên Drive.

        Nếu gặp CUDA OOM ngay từ đầu, chọn `MICRO_BATCH=2`, `ACCUMULATION=8` và **RUN_NAME mới**;
        nếu chọn FP16 cũng cần tên run mới. Smoke score chỉ để kiểm tra pipeline, không phải kết quả benchmark.
        """),
        code(
            """
        PLAN = colab_tools.choose_attempt(
            DRIVE_BASE / RUN_NAME, RECIPE, BUNDLE_SHA256, INPUT_SIGNATURE, RESUME_FROM.strip(),
        )
        RUN_DIR = Path(PLAN['output'])
        print('Hành động:', PLAN['action'])
        print('Thư mục kết quả:', RUN_DIR)
        if PLAN['action'] == 'complete':
            print('Run đã hoàn tất, giữ nguyên checkpoint hiện có.')
        else:
            command = colab_tools.training_command(
                PROJECT, RUN_DIR, RECIPE, PATHS, resume=PLAN['resume'],
            )
            colab_tools.execute(command, PROJECT, LOGS / (SESSION_ID + '_full_train.log'))
            print('Đã hoàn tất train. Kết quả nằm trên Google Drive:', RUN_DIR)
        """,
            "8. Train PhoBERT — LR 2e-5, tối đa 20 epoch, patience 5",
        ),
        code(
            """
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display

        status_path = RUN_DIR / 'status.json'
        if status_path.exists():
            print(json.dumps(json.loads(status_path.read_text()), ensure_ascii=False, indent=2))
        history_path = RUN_DIR / 'history.csv'
        if history_path.exists():
            history = pd.read_csv(history_path)
            display(history)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(history.epoch, history.train_loss, label='Train loss')
            axes[0].plot(history.epoch, history.val_loss, label='Dev loss')
            axes[0].set_xlabel('Epoch')
            axes[0].legend()
            axes[1].plot(history.epoch, history.val_pair_micro_f1 * 100, label='Dev pair micro F1')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('%')
            axes[1].legend()
            fig.tight_layout()
            plt.show()
        if (RUN_DIR / 'best.json').exists():
            print('Checkpoint tốt nhất:', json.loads((RUN_DIR / 'best.json').read_text()))
        print('Mở Google Drive và tải nguyên thư mục sau về máy Mac:')
        print(RUN_DIR)
        """,
            "9. Xem kết quả và đường dẫn checkpoint trên Drive",
        ),
        markdown("""
        ## Mang kết quả về repo

        Tải **nguyên thư mục `train` của attempt cuối** về Mac và đặt tên dễ nhận biết trong
        `experiments/exp01b_sota/runs/`. Giữ `best.pt`, `last.pt`, `best.json`, `config.json`,
        `data_manifest.json`, `encoder/`, `tokenizer/`, lịch sử CSV/JSON, `dev_thresholds/`,
        `training_verification.json`, `status.json`; giữ thêm log và `recipe.json` trên Drive.

        Notebook chỉ train/kiểm tra Train/Dev. Chỉ chấm Test sau khi chốt cấu hình trên Dev.
        Khi đánh giá trên Mac, trỏ `--train-reference` và `--dev-reference` về hai CSV augmented
        giống nguyên byte; PhoBERT cần các VnCoreNLP assets có cùng hash như lúc train.
        Không chia sẻ HF token hoặc thư mục cache chứa token.

        Nếu cần dừng: dùng nút Stop của ô train. Giữ checkpoint trên Drive; không xóa attempt cũ
        để dùng lại tên. Không xóa notebook gốc nếu đang cần resume từ snapshot nguồn này.
        """),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"phobert-{index:02d}"
        cell["metadata"]["id"] = cell["id"]
    return dict(
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python", version="3.11"),
            colab=dict(name="PhoBERT_Colab.ipynb", provenance=[]),
            accelerator="GPU",
            absa_bundle_sha256=digest,
        ),
        nbformat=4,
        nbformat_minor=5,
    )


def main():
    output = ROOT / "tools/notebooks/PhoBERT_Colab.ipynb"
    bundle = build_bundle()
    notebook = build_notebook(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"Built {output}: {output.stat().st_size / 2**20:.2f} MiB, {len(notebook['cells'])} cells"
    )


if __name__ == "__main__":
    main()
