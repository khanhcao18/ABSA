"""One entry point for app, training and experiments: python -m absa --help."""

import argparse
import runpy
import sys

COMMANDS = {
    "audit-transformers": ("transformer_absa.audit", "Kiểm tra dữ liệu và checkpoint Transformer"),
    "train-svm": ("absa.cli.train_svm", "Huấn luyện SVM"),
    "train-neural": ("absa.cli.train_neural", "Huấn luyện LSTM, Attention hoặc Joint Model"),
    "train-transformer": ("absa.cli.train_transformer", "Fine-tune PhoBERT/BAmBERT"),
    "evaluate": ("absa.cli.evaluate", "Đánh giá checkpoint của ứng dụng"),
    "evaluate-neural": ("absa.cli.evaluate_trained", "Đánh giá một lần huấn luyện neural"),
    "evaluate-transformer": ("absa.cli.evaluate_transformer", "Đánh giá Transformer đã fine-tune"),
    "experiment1": ("absa.cli.run_experiment01", "Chạy Experiment 1"),
    "experiment2": ("experiments.exp02_aspect_complexity.run", "Chạy Experiment 2"),
    "compare-svm": (
        "experiments.exp02_aspect_complexity.compare_train_only_svm",
        "So sánh bằng SVM chỉ fit Train",
    ),
    "plot-training": ("absa.cli.plot_training", "Vẽ đường học từ log huấn luyện"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    description = "Các lệnh thường dùng:\n  app                      Mở giao diện Gradio\n"
    description += "\n".join(f"  {name:24} {label}" for name, (_, label) in COMMANDS.items())
    description += "\n  restore-tools            Khôi phục công cụ local từ gói lưu trữ"
    parser = argparse.ArgumentParser(
        prog="python -m absa",
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Xem tham số chi tiết: python -m absa <lệnh> --help. Các lệnh cũ vẫn dùng được.",
    )
    if not argv or argv[0] in {"--help", "-h"}:
        parser.print_help()
        return
    command, *arguments = argv
    if command == "app":
        if arguments:
            parser.error("app không nhận tham số; dùng python main.py nếu cần cách chạy cũ")
        from absa.app.main import launch_app

        launch_app()
    elif command == "restore-tools":
        from absa.paths import ROOT
        from absa.tools import restore_optional

        restore = argparse.ArgumentParser(prog="python -m absa restore-tools")
        restore.add_argument(
            "--to", default=ROOT, help="Thư mục nhận mã nguồn; mặc định là repo hiện tại"
        )
        options = restore.parse_args(arguments)
        count = restore_optional(options.to)
        print(f"Đã khôi phục {count} file; không ghi đè file khác nội dung.")
    elif command in COMMANDS:
        previous = sys.argv
        sys.argv = [f"python -m absa {command}", *arguments]
        try:
            runpy.run_module(COMMANDS[command][0], run_name="__main__")
        finally:
            sys.argv = previous
    else:
        parser.error(f"Không có lệnh {command!r}; chạy python -m absa --help")


if __name__ == "__main__":
    main()
